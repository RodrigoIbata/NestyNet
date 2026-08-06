# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from types import SimpleNamespace

import pytest
import torch

import nestynet
from nestynet.adaptors import PDEAutogradAdaptor, PDESegmentedAdaptor, SegmentedAdaptor
from nestynet.optimizer import ResidualsModule


def _one_dimensional_model() -> torch.nn.Linear:
    model = torch.nn.Linear(1, 1, dtype=torch.float64)
    model.Nx_size = 1
    model.Nout_size = 1
    model.num_segments = 1
    return model


class _LaplacianPDE(PDESegmentedAdaptor):
    def pde_residual(self, _x, model_cache):
        return self.Kern.tr_val(model_cache)


def _laplacian_provider() -> _LaplacianPDE:
    torch.manual_seed(1937)
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 2, 0.1, torch.float64, device
    )
    kernel = SegmentedAdaptor(model, segments=torch.arange(2))

    def sampler(n, _nx, device, dtype):
        return torch.linspace(0.15, 0.85, n, device=device, dtype=dtype).unsqueeze(1)

    provider = _LaplacianPDE(
        kernel,
        n_collocation=3,
        sampler=sampler,
        dtype=torch.float64,
    )
    provider.prepare_epoch(0, device=device)
    return provider


@pytest.mark.parametrize(
    "method_name",
    (
        "normal_matvec",
        "normal_matmat",
        "jvp_multi",
        "vjp_multi",
        "jvp_multi_all",
        "vjp_multi_all",
        "normal_equations",
    ),
)
def test_generic_pde_provider_declines_value_model_fast_paths(method_name: str) -> None:
    provider = PDESegmentedAdaptor(_one_dimensional_model(), n_collocation=1)

    assert method_name in PDESegmentedAdaptor.__dict__
    assert getattr(PDESegmentedAdaptor, method_name) is not getattr(SegmentedAdaptor, method_name)
    with pytest.raises(NotImplementedError, match=method_name):
        getattr(provider, method_name)()


def test_segmented_pde_prepare_reports_replaced_collocation_rows() -> None:
    sample = 0

    def sampler(n, nx, device, dtype):
        nonlocal sample
        sample += 1
        return torch.full((n, nx), float(sample), device=device, dtype=dtype)

    provider = PDESegmentedAdaptor(
        _one_dimensional_model(),
        n_collocation=2,
        sampler=sampler,
    )

    assert provider.residual_rows_change_on_prepare is True
    assert provider.prepare_epoch(0, device=torch.device("cpu")) is True
    first_rows = provider._x.clone()
    assert provider.prepare_epoch(1, device=torch.device("cpu")) is True
    assert not torch.equal(provider._x, first_rows)


def test_autograd_pde_prepare_reports_replaced_collocation_rows() -> None:
    sample = 0

    def sampler(n, nx, device, dtype):
        nonlocal sample
        sample += 1
        return torch.full((n, nx), float(sample), device=device, dtype=dtype)

    provider = PDEAutogradAdaptor(
        _one_dimensional_model(),
        n_collocation=2,
        sampler=sampler,
    )

    assert provider.residual_rows_change_on_prepare is True
    assert provider.prepare_epoch(0, device=torch.device("cpu")) is True
    first_rows = provider._x.clone()
    assert provider.prepare_epoch(1, device=torch.device("cpu")) is True
    assert not torch.equal(provider._x, first_rows)


def test_generic_pde_jacobians_use_the_residual_operator(monkeypatch) -> None:
    provider = _laplacian_provider()
    cache = provider.build_cache()
    parameters = provider.num_parameters()

    def forbidden_value_jacobian(*_args, **_kwargs):
        raise AssertionError("the wrapped value Jacobian must not consume a PDE cache")

    monkeypatch.setattr(
        provider.base_model,
        "analytic_jacobian_from_cache",
        forbidden_value_jacobian,
    )
    jacobian = provider.jacobian(cache)
    eye = torch.eye(parameters, dtype=torch.float64)
    jvp_jacobian = torch.stack(
        [provider.jvp(cache, direction).reshape(-1) for direction in eye],
        dim=1,
    )

    assert {"dense", "diag", "jacobian"} <= PDESegmentedAdaptor.__dict__.keys()
    torch.testing.assert_close(jacobian, jvp_jacobian)
    torch.testing.assert_close(provider.dense_jacobian(cache), jacobian)
    torch.testing.assert_close(provider.dense(cache).squeeze(0), jacobian.mT @ jacobian)
    torch.testing.assert_close(provider.diag(cache).squeeze(0), jacobian.square().sum(dim=0))


def test_declined_pde_normal_equations_fall_back_to_vjp_and_dense() -> None:
    provider = _laplacian_provider()
    module = ResidualsModule([provider], dataloader=None, device=torch.device("cpu"))
    optimizer = SimpleNamespace(
        LM_strategy="direct_solve",
        local_cached_parallel_direct_enable=True,
        local_cached_parallel_direct_min_batches=2,
        local_cached_parallel_direct_workers=1,
        robust_loss="none",
        robust_scale="none",
        robust_c=1.345,
        vtiny=1e-16,
        row_weight_uniform_tol=1e-10,
        state={},
        _distributed_reduce_enabled=lambda: False,
    )

    result = module._accumulate_local_cached_parallel_direct(
        provider,
        [None, None],
        device=torch.device("cpu"),
        segments=None,
        dimension_map=None,
        weight=1.0,
        param_mask=None,
        baseline_f_total_batches=None,
        opt=optimizer,
    )

    assert result is not None
    gradient, operators, _separable, _mask = result
    assert torch.isfinite(gradient).all()
    assert operators[0][0].dense().shape == (provider.num_parameters(),) * 2
    assert optimizer.state["local_cached_parallel_direct_last_mode"] == "active"


def test_generic_pde_declines_value_model_spla_blocks() -> None:
    provider = _laplacian_provider()
    cache = provider.build_cache()

    assert provider.segment_block_normal(cache) is None
    assert provider.spla_diag_jtj(cache) is None
    hooks = provider.spla_cache_semantics(cache)["hooks"]
    assert hooks["segment_block_normal"] is False
    assert hooks["spla_diag_jtj"] is False
