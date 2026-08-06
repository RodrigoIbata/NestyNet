# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors import (
    AutogradAdaptor,
    LinearProjectionTransform,
    ObservationTransformAdaptor,
    OuterFunctionAdaptor,
    SegmentedAdaptor,
)
from nestynet.adaptors.data_transforms import IdentityTransform, TransformedTargetAdaptor

torch.set_default_dtype(torch.float64)


class FixedJacobianProvider(torch.nn.Module):
    def __init__(self, J: torch.Tensor):
        super().__init__()
        self.register_buffer("_J", J.clone())

    def num_parameters(self):
        return int(self._J.shape[-1])

    def forward(self, x):
        return x.new_zeros(x.shape[0], self._J.shape[1])

    def build_cache(self, data, **_kw):
        x, y = data[:2]
        return {
            "x": x,
            "y": y,
            "f": self.forward(x),
            "O": int(self._J.shape[1]),
            "S": 1,
            "Pseg": int(self._J.shape[-1]),
            "SegmentedModel": False,
        }

    def residuals(self, cache, *_args, track_grad=False):
        r = cache["y"] - cache["f"]
        return r if track_grad else r.detach()

    def jacobian(self, cache, out_dim=None):
        _ = cache
        if out_dim is None:
            return self._J
        return self._J[:, int(out_dim), :]

    def jvp(self, cache, v, out_dim=None):
        J = self.jacobian(cache, out_dim=out_dim)
        return torch.matmul(J, v.reshape(-1))

    def vjp(self, cache, w, out_dim=None):
        J = self.jacobian(cache, out_dim=out_dim)
        if out_dim is None:
            return torch.einsum("bo,bop->op", w, J).reshape(1, -1)
        return J.t().matmul(w.reshape(-1)).unsqueeze(0)


class FixedScalarInner(torch.nn.Module):
    O = 1

    def __init__(self, P: int = 2):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.zeros(P, dtype=torch.float64))

    def num_parameters(self):
        return int(self.theta.numel())

    @property
    def base_model(self):
        return self

    def forward(self, x):
        return x[:, :1]

    def build_cache(self, data, **_kw):
        x, y = data[:2]
        return {
            "x": x,
            "y": y,
            "f": self.forward(x),
            "O": 1,
            "S": 1,
            "Pseg": self.num_parameters(),
            "SegmentedModel": False,
        }

    def residuals(self, cache, *_args, track_grad=False):
        r = cache["y"] - cache["f"]
        return r if track_grad else r.detach()

    def jacobian(self, cache, out_dim=None):
        _ = out_dim
        x0 = cache["x"][:, 0]
        J = torch.stack([torch.ones_like(x0), 1.0 + x0], dim=-1)
        return J.unsqueeze(1)

    def dense(self, cache, out_dim=None):
        J = self.jacobian(cache, out_dim=out_dim).reshape(-1, self.num_parameters())
        return J.t().matmul(J)

    def diag(self, cache, out_dim=None):
        J = self.jacobian(cache, out_dim=out_dim).reshape(-1, self.num_parameters())
        return (J * J).sum(dim=0).unsqueeze(0)

    def jvp(self, cache, v, out_dim=None):
        J = self.jacobian(cache, out_dim=out_dim).squeeze(1)
        return J.matmul(v.reshape(-1)).unsqueeze(1)

    def vjp(self, cache, w, out_dim=None):
        J = self.jacobian(cache, out_dim=out_dim).squeeze(1)
        return J.t().matmul(w.reshape(-1)).unsqueeze(0)

    def blocks(self, *_args, **_kw):
        idx = torch.arange(self.num_parameters(), dtype=torch.long)
        yield {
            "segments": None,
            "global_map": idx,
            "analytic_map": idx,
            "dimension_map": torch.full_like(idx, -1),
            "weight": 1.0,
            "owner": id(self),
        }


def test_transformed_target_diag_fallback_sums_batch_and_output_axes():
    J = torch.arange(1, 1 + 2 * 3 * 4, dtype=torch.float64).reshape(2, 3, 4) / 10.0
    provider = FixedJacobianProvider(J)
    wrapper = TransformedTargetAdaptor(provider, transform=IdentityTransform())

    x = torch.zeros(2, 1, dtype=torch.float64)
    y = torch.zeros(2, 3, dtype=torch.float64)
    cache = wrapper.build_cache((x, y))
    w = torch.tensor([[1.0, 0.5, 2.0], [0.25, 1.5, 0.75]], dtype=torch.float64)
    cache["sample_weights"] = w

    got = wrapper.analytic_Hessian_diag_from_cache(cache, out_dim=None)
    expected = (w.unsqueeze(-1) * (J * J)).sum(dim=(0, 1))

    torch.testing.assert_close(got, expected, rtol=0.0, atol=1e-12)


def test_outer_function_inner_block_row_weights_chain_multiplier_before_reduction():
    inner = FixedScalarInner()
    outer = OuterFunctionAdaptor(inner, basis_set="minimal", init_identity=False)
    with torch.no_grad():
        outer.weights.zero_()
        outer.weights[1] = 1.0  # square basis, so dg/dh = 2h

    x = torch.tensor([[1.0], [2.0], [4.0]], dtype=torch.float64)
    y = torch.zeros(3, 1, dtype=torch.float64)
    cache = outer.build_cache((x, y))
    sample_weights = torch.tensor([[1.0], [0.5], [2.0]], dtype=torch.float64)
    cache["sample_weights"] = sample_weights

    J_inner = inner.jacobian(cache)
    chain_weight = sample_weights * (2.0 * cache["outer_h"]).pow(2)
    expected_H = torch.einsum("bo,bop,boq->pq", chain_weight, J_inner, J_inner)
    expected_D = torch.einsum("bo,bop->p", chain_weight, J_inner * J_inner).unsqueeze(0)

    torch.testing.assert_close(outer.dense(cache), expected_H, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(outer.diag(cache), expected_D, rtol=0.0, atol=1e-12)


def test_outer_function_outer_block_honors_row_weights():
    inner = FixedScalarInner()
    outer = OuterFunctionAdaptor(inner, basis_set="minimal", init_identity=True)
    outer._next_cache_kind = "outer"

    x = torch.tensor([[1.0], [2.0], [4.0]], dtype=torch.float64)
    y = torch.zeros(3, 1, dtype=torch.float64)
    cache = outer.build_cache((x, y))
    sample_weights = torch.tensor([[1.0], [0.5], [2.0]], dtype=torch.float64)
    cache["sample_weights"] = sample_weights

    J_outer = -torch.stack(cache["phi_values"], dim=-1)
    expected_H = torch.einsum("bo,bop,boq->pq", sample_weights, J_outer, J_outer)
    expected_D = torch.einsum("bo,bop->p", sample_weights, J_outer * J_outer).unsqueeze(0)

    torch.testing.assert_close(outer.dense(cache), expected_H, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(outer.diag(cache), expected_D, rtol=0.0, atol=1e-12)


def test_autograd_adaptor_dense_small_parameter_path_does_not_require_jacrev(monkeypatch):
    model = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.3, -0.7]], dtype=torch.float64))

    provider = AutogradAdaptor(model)
    x = torch.tensor(
        [[1.0, 2.0], [-1.0, 0.5], [0.25, -0.75], [2.0, -1.0]],
        dtype=torch.float64,
    )
    y = torch.zeros(x.shape[0], 1, dtype=torch.float64)
    cache = provider.build_cache((x, y))

    def fail_jacrev(*_args, **_kwargs):
        raise AssertionError("jacrev should not be used when P <= R")

    monkeypatch.setattr(torch.func, "jacrev", fail_jacrev)

    got = provider.dense(cache).squeeze(0)
    expected = x.t().matmul(x)

    torch.testing.assert_close(got, expected, rtol=0.0, atol=1e-12)


def test_autograd_adaptor_dense_handles_nestynet_functorch_parameter_duals():
    torch.manual_seed(5)
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        1,
        3,
        2,
        0.1,
        torch.float64,
        device,
        seg_width=3,
    )
    provider = AutogradAdaptor(model)

    x = torch.randn(40, 3, dtype=torch.float64, device=device)
    y = torch.zeros(40, 1, dtype=torch.float64, device=device)
    cache = provider.build_cache((x, y))

    got = provider.dense(cache).squeeze(0)
    p_total = sum(p.numel() for p in model.parameters())

    assert got.shape == (p_total, p_total)
    assert torch.isfinite(got).all()
    assert torch.linalg.norm(got) > 0

    cache_small = provider.build_cache((x[:2], y[:2]))
    got_small = provider.dense(cache_small).squeeze(0)
    assert got_small.shape == (p_total, p_total)
    assert torch.isfinite(got_small).all()
    assert torch.linalg.norm(got_small) > 0


def test_linear_observation_projection_uses_full_coupled_parameter_space():
    torch.manual_seed(6)
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        2,
        1,
        2,
        0.05,
        torch.float64,
        device,
    )
    segmented = SegmentedAdaptor(
        model,
        segments=torch.arange(model.base_model.num_segments),
    )

    def projection(x):
        angle = 0.4 + 0.7 * x[:, 0]
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        return torch.stack(
            [
                torch.stack([cosine, -sine], dim=-1),
                torch.stack([sine, cosine], dim=-1),
            ],
            dim=1,
        )

    provider = ObservationTransformAdaptor(
        segmented,
        LinearProjectionTransform(projection, n_outputs=2),
    )
    x = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64).unsqueeze(1)
    y = torch.zeros(x.shape[0], 2, dtype=x.dtype)
    cache = provider.build_cache((x, y))

    assert cache["_needs_full_parameter_space"]
    assert cache["Pseg"] == provider.num_parameters()
    jacobian = provider.jacobian(cache)
    assert jacobian.shape == (x.shape[0], 2, provider.num_parameters())
    assert torch.isfinite(jacobian).all()

    dataloader = torch.utils.data.DataLoader(
        nestynet.dataloader.PhysDataset(X_data=x, y_data=y),
        batch_size=len(x),
        shuffle=False,
    )
    residuals = nestynet.optimizer.ResidualsModule(
        [provider],
        dataloader=dataloader,
        device=device,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [lambda _optimizer: residuals],
        cfg=nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve",
            max_iter=2,
            verbose=False,
            log_to_console=False,
        ),
    )
    for _ in range(2):
        loss, _ = optimizer.step()
        assert torch.isfinite(torch.as_tensor(loss))


def test_autograd_adaptor_grad_grad_matches_known_input_hessians():
    class MixedCurvatureModel(torch.nn.Module):
        def forward(self, x):
            return torch.stack(
                (
                    x[:, 0].square() + 3.0 * x[:, 0] * x[:, 1],
                    torch.sin(x[:, 1]),
                    x[:, 0] - 2.0 * x[:, 1],
                ),
                dim=-1,
            )

    provider = AutogradAdaptor(MixedCurvatureModel())
    x = torch.tensor([[0.2, -0.4], [1.1, 0.3]], dtype=torch.float64)
    y = torch.zeros(x.shape[0], 3, dtype=torch.float64)
    cache = provider.build_cache((x, y))

    expected = torch.zeros(x.shape[0], 3, 2, 2, dtype=torch.float64)
    expected[:, 0] = torch.tensor([[2.0, 3.0], [3.0, 0.0]], dtype=torch.float64)
    expected[:, 1, 1, 1] = -torch.sin(x[:, 1])

    got = provider.grad_grad(cache)
    got_slice = provider.grad_grad(cache, out_dim=1)

    assert got.shape == (2, 3, 2, 2)
    assert got_slice.shape == (2, 1, 2, 2)
    torch.testing.assert_close(got, expected, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(got_slice, expected[:, 1:2], rtol=0.0, atol=1e-12)
