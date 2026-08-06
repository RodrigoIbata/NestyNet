# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Adversarial contracts shared by the explicit and matrix-free GN paths."""

import re
from types import SimpleNamespace

import pytest
import torch

import nestynet
from nestynet.distributed.ops import DistributedJTJ
from nestynet.optimizer._protocols import JTJOperator, materialize_dense
from nestynet.optimizer.gauss_newton_ops import (
    BlockDiagJTJ,
    DampedJTJ,
    DenseJTJ,
    DiagAddedJTJ,
    ExplicitJTJ,
    HybridJTJ,
    MatFreeJTJ,
    ResidualsModule,
    ScaledJTJ,
    SchurJTJ,
    SelectJTJ,
    ShiftedJTJ,
    SliceJTJ,
    SumJTJ,
    WeightedJTJ,
    _fetch_target_sigma,
    compute_total_loss,
)

DTYPE = torch.float64
DEVICE = torch.device("cpu")


CONCRETE_JTJ_TYPES = (
    DistributedJTJ,
    ExplicitJTJ,
    MatFreeJTJ,
    HybridJTJ,
    DenseJTJ,
    SumJTJ,
    ShiftedJTJ,
    WeightedJTJ,
    DampedJTJ,
    DiagAddedJTJ,
    BlockDiagJTJ,
    SliceJTJ,
    ScaledJTJ,
    SelectJTJ,
    SchurJTJ,
)


class _MatrixFreeOperator:
    shape = (2, 2)
    has_dense = False

    def matvec(self, v):
        return v

    def matmat(self, V):
        return V

    def diag(self):
        return torch.ones(2, dtype=DTYPE)


@pytest.mark.parametrize("operator_type", CONCRETE_JTJ_TYPES)
def test_concrete_jtj_operators_do_not_inherit_protocol_stubs(operator_type):
    assert JTJOperator not in operator_type.__mro__


def test_matrix_free_operator_is_structural_without_a_dense_stub():
    operator = _MatrixFreeOperator()

    assert not hasattr(MatFreeJTJ, "dense")
    assert isinstance(operator, JTJOperator)
    assert not hasattr(operator, "dense")
    assert materialize_dense(operator) is None


@pytest.mark.parametrize(
    ("operator", "message"),
    [
        (
            type("MissingDense", (), {"shape": (2, 2), "has_dense": True})(),
            "has no dense() method",
        ),
        (
            type(
                "NoneDense",
                (),
                {"shape": (2, 2), "has_dense": True, "dense": lambda self: None},
            )(),
            "did not return a tensor",
        ),
        (
            type(
                "WrongShapeDense",
                (),
                {
                    "shape": (2, 2),
                    "has_dense": True,
                    "dense": lambda self: torch.eye(3, dtype=DTYPE),
                },
            )(),
            "returned shape (3, 3); expected (2, 2)",
        ),
    ],
)
def test_dense_materialization_rejects_broken_capability_contracts(operator, message):
    with pytest.raises(RuntimeError, match=re.escape(message)):
        materialize_dense(operator)


def test_matrix_free_wrappers_never_probe_a_missing_dense_method():
    base = _MatrixFreeOperator()
    index = torch.tensor([0], dtype=torch.long)
    diagonal = torch.ones(2, dtype=DTYPE)
    wrappers = [
        DistributedJTJ(base),
        HybridJTJ(base, None),
        SumJTJ([base]),
        ShiftedJTJ(base, offset=0, P_total=2),
        WeightedJTJ(base, weight=2.0),
        DampedJTJ(base, lam=0.1, D=diagonal),
        DiagAddedJTJ(base, diagonal),
        BlockDiagJTJ([base]),
        SliceJTJ(base, index),
        ScaledJTJ(base, diagonal),
        SelectJTJ(base, index),
        SchurJTJ(
            base,
            keep_idx=index,
            elim_idx=torch.tensor([1], dtype=torch.long),
            D_union=diagonal,
        ),
    ]

    for operator in wrappers:
        assert not operator.has_dense
        assert materialize_dense(operator) is None

    for operator in wrappers:
        if hasattr(operator, "dense") and not isinstance(operator, SelectJTJ):
            assert operator.dense() is None


def test_dense_materialization_returns_valid_tensor():
    expected = torch.tensor([[2.0, 0.5], [0.5, 3.0]], dtype=DTYPE)

    torch.testing.assert_close(materialize_dense(DenseJTJ(expected)), expected)


def _residual_fn(_parameters, model_fn, data, track_grad=False):
    x, y, *_ = data
    with torch.set_grad_enabled(track_grad):
        residual = y - model_fn(x)
    return residual if track_grad else residual.detach()


class _OutputIgnoringCurvature(torch.nn.Module):
    """Optional curvature hooks may return every output block."""

    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.zeros(2, dtype=DTYPE))

    def forward(self, x):
        return x.new_zeros(x.shape[0], 2)

    def dense(self, _cache, out_dim=None):
        del out_dim
        eye = torch.eye(2, dtype=DTYPE)
        return torch.stack((eye, 10.0 * eye))

    def diag(self, _cache, out_dim=None):
        del out_dim
        return torch.tensor([[1.0, 1.0], [10.0, 10.0]], dtype=DTYPE)


class _AutogradOnlyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=DTYPE))

    def forward(self, x):
        return torch.stack(
            (self.theta[0] * x[:, 0], 3.0 * self.theta[1] * x[:, 0]),
            dim=-1,
        )


class _JvpOnlyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.zeros(2, dtype=DTYPE))

    def forward(self, x):
        return x @ self.theta.reshape(2, 1)

    def jvp(self, cache, direction, out_dim=None):
        del out_dim
        return cache["x"] @ direction.reshape(2, 1)


class _SigmaResidualProvider(torch.nn.Module):
    """Minimal LAProvider whose residual value genuinely depends on sigma."""

    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor([0.25], dtype=DTYPE))

    def num_parameters(self):
        return 1

    def forward(self, x):
        return self.theta * x

    def build_cache(self, data, **_kwargs):
        x, y, sigma = data
        return {
            "x": x,
            "y": y,
            "y_sigma": sigma,
            "f": self(x),
            "target_sigma": torch.ones_like(y),
            "SegmentedModel": False,
            "S": 1,
            "Pseg": 1,
            "O": 1,
        }

    def residuals(self, cache, data=None, track_grad=False):
        x, y, sigma = (cache["x"], cache["y"], cache["y_sigma"]) if data is None else data
        residual = y - self(x) + sigma
        return residual if track_grad else residual.detach()

    def jvp(self, cache, direction, out_dim=None):
        del out_dim
        return -cache["x"].reshape(-1) * direction.reshape(-1)[0]

    def vjp(self, cache, cotangent, out_dim=None, **_kwargs):
        del out_dim
        return (-(cache["x"].reshape(-1) * cotangent.reshape(-1)).sum()).reshape(1, 1)

    def blocks(self, *_args, **_kwargs):
        index = torch.zeros(1, dtype=torch.long)
        yield {
            "global_map": index,
            "analytic_map": index,
            "dimension_map": torch.full_like(index, -1),
            "owner": id(self),
        }

    def pre_block(self, *_args, **_kwargs):
        return None


class _LazyParameterMapProvider(_SigmaResidualProvider):
    """Coordinate-map discovery replaces a fitting Parameter exactly once."""

    def __init__(self):
        super().__init__()
        self.map_materialized = False
        self.map_parameter_pointer = None
        self.cache_misses = 0
        self._forward_memo = None

    def forward(self, x):
        # A parameter-derived memo may legitimately rely on in-place version
        # counters when callers preserve Parameter storage.
        key = (id(self.theta), self.theta._version)
        if self._forward_memo is not None and self._forward_memo[0] == key:
            return self._forward_memo[1]
        value = self.theta * x
        self._forward_memo = key, value
        self.cache_misses += 1
        return value

    def _provider_ostp_to_tsop(self, direction):
        if not self.map_materialized:
            self.theta = torch.nn.Parameter(self.theta.detach().clone())
            self.map_materialized = True
            self.map_parameter_pointer = self.theta.data_ptr()
        return direction.clone()


def _plain_cache(model, x, y, outputs=2):
    return {
        "SegmentedModel": False,
        "S": 1,
        "Pseg": sum(parameter.numel() for parameter in model.parameters()),
        "O": outputs,
        "x": x,
        "y": y,
    }


def test_uniform_observation_metric_is_applied_once_in_every_backend():
    torch.manual_seed(4)
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 2, 0.1, DTYPE, DEVICE
    )
    provider = nestynet.adaptors.SegmentedAdaptor(model)
    x = torch.randn(5, 2, dtype=DTYPE)
    y = torch.randn(5, 1, dtype=DTYPE)
    sigma = torch.full_like(y, 0.5)
    cache = provider.build_cache((x, y, sigma), segments=torch.arange(2))
    cache = dict(cache, row_weight_scalar=4.0)

    expected = provider.dense(cache, out_dim=0).squeeze(0)
    explicit = ExplicitJTJ(cache, provider, provider.residuals_lm, 0).dense()
    matfree = MatFreeJTJ(cache, provider, provider.residuals_lm, 0)
    eye = torch.eye(expected.shape[0], dtype=DTYPE)
    applied = torch.stack([matfree.matvec(column) for column in eye], dim=1)

    assert isinstance(matfree, JTJOperator)
    assert not hasattr(matfree, "dense")
    torch.testing.assert_close(explicit, expected)
    torch.testing.assert_close(applied, expected)
    torch.testing.assert_close(matfree.diag(), expected.diagonal())


def test_provider_curvature_output_is_selected_not_summed():
    provider = _OutputIgnoringCurvature()
    x = torch.zeros(3, 1, dtype=DTYPE)
    y = torch.zeros(3, 2, dtype=DTYPE)
    cache = _plain_cache(provider, x, y)
    expected = 10.0 * torch.eye(2, dtype=DTYPE)

    explicit = ExplicitJTJ(cache, provider, _residual_fn, out_dim=1).dense()
    diagonal = MatFreeJTJ(cache, provider, _residual_fn, out_dim=1).diag()

    torch.testing.assert_close(explicit, expected)
    torch.testing.assert_close(diagonal, expected.diagonal())


def test_matfree_autograd_diagonal_respects_selected_output():
    model = _AutogradOnlyModel()
    x = torch.tensor([[1.0], [2.0]], dtype=DTYPE)
    y = torch.zeros(2, 2, dtype=DTYPE)
    cache = _plain_cache(model, x, y)

    diagonal = MatFreeJTJ(cache, model, _residual_fn, out_dim=1).diag()

    torch.testing.assert_close(diagonal, torch.tensor([0.0, 45.0], dtype=DTYPE))


def test_jvp_diagonal_applies_uniform_row_scalar():
    model = _JvpOnlyModel()
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=DTYPE)
    y = torch.zeros(2, 1, dtype=DTYPE)
    cache = dict(_plain_cache(model, x, y, outputs=1), row_weight_scalar=3.0)

    diagonal = MatFreeJTJ(cache, model, _residual_fn, out_dim=0).diag()

    torch.testing.assert_close(diagonal, 3.0 * x.square().sum(dim=0))


def test_nonseparable_multioutput_autograd_builds_one_all_output_operator():
    torch.manual_seed(2)
    network = torch.nn.Linear(2, 2, dtype=DTYPE)
    provider = nestynet.adaptors.AutogradAdaptor(network)
    x = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [0.3, -0.7]], dtype=DTYPE)
    y = torch.zeros(3, 2, dtype=DTYPE)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=3
    )
    module = ResidualsModule([provider], loader, DEVICE)
    block = next(provider.blocks())

    _, operators, separable, _ = module.accumulate(
        None,
        DEVICE,
        owner=id(provider),
        segments=None,
        dimension_map=block["dimension_map"],
        global_map=block["global_map"],
        analytic_map=block["analytic_map"],
    )

    assert not separable
    assert len(operators) == 1
    operator = operators[0][0].inner
    expected = provider.dense(provider.build_cache((x, y)), out_dim=None).squeeze(0)
    expected = expected / float(y.numel())
    eye = torch.eye(provider.num_parameters(), dtype=DTYPE)
    applied = torch.stack([operator.matvec(column) for column in eye], dim=1)
    torch.testing.assert_close(applied, expected)


def test_complex_schur_preserves_hermitian_algebra():
    torch.manual_seed(9)
    matrix = torch.randn(5, 5, dtype=torch.complex128)
    H = matrix.mH @ matrix + 2.0 * torch.eye(5, dtype=torch.complex128)
    keep = torch.tensor([0, 2, 4])
    eliminate = torch.tensor([1, 3])
    diagonal = H.diagonal().real
    damping = 0.2

    Hkk = H[keep][:, keep] + damping * torch.diag(diagonal[keep]).to(H)
    Hke = H[keep][:, eliminate]
    Hee = H[eliminate][:, eliminate] + damping * torch.diag(diagonal[eliminate]).to(H)
    Hek = H[eliminate][:, keep]
    expected = Hkk - Hke @ torch.linalg.solve(Hee, Hek)

    dense = SchurJTJ(
        DenseJTJ(H), keep, eliminate, D_union=diagonal,
        lam=damping, prefer_dense=True,
    )
    matrix_free = SchurJTJ(
        DenseJTJ(H), keep, eliminate, D_union=diagonal,
        lam=damping, prefer_dense=False, inner_tol=1e-12, inner_maxiter=200,
    )
    direction = torch.randn(keep.numel(), dtype=torch.complex128)

    torch.testing.assert_close(dense.dense(), expected)
    torch.testing.assert_close(dense.dense(), dense.dense().mH)
    torch.testing.assert_close(matrix_free.matvec(direction), expected @ direction)


def test_scaled_dense_uses_exact_diagonal_broadcast_algebra():
    torch.manual_seed(11)
    raw = torch.randn(7, 7, dtype=DTYPE)
    H = raw.mT @ raw + torch.eye(7, dtype=DTYPE)
    scale = torch.rand(7, dtype=DTYPE) + 0.25
    operator = ScaledJTJ(DenseJTJ(H), scale)
    expected = scale[:, None] * H * scale[None, :]

    torch.testing.assert_close(operator.dense(), expected)
    direction = torch.randn(7, dtype=DTYPE)
    torch.testing.assert_close(operator.dense() @ direction, operator.matvec(direction))


def test_sigma_metadata_reaches_residual_and_loss_evaluation():
    provider = _SigmaResidualProvider()
    x = torch.tensor([[1.0], [2.0]], dtype=DTYPE)
    y = torch.tensor([[0.5], [1.5]], dtype=DTYPE)
    sigma = torch.tensor([[0.2], [0.4]], dtype=DTYPE)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y, sigma), batch_size=2
    )
    module = ResidualsModule([provider], loader, DEVICE)
    expected_residual = y - provider(x) + sigma

    residual = module._fun_residuals(
        None, None, (x, y, sigma), track_grad=False
    )
    loss = compute_total_loss([module], DTYPE, DEVICE)

    torch.testing.assert_close(residual, expected_residual)
    torch.testing.assert_close(loss, expected_residual.square().mean())


def test_jvp_sanity_stabilizes_lazy_parameter_surface_before_fd():
    provider = _LazyParameterMapProvider()
    x = torch.tensor([[1.0], [2.0]], dtype=DTYPE)
    y = torch.tensor([[0.5], [1.5]], dtype=DTYPE)
    sigma = torch.zeros_like(y)
    data = (x, y, sigma)
    module = ResidualsModule([provider], [data], DEVICE)
    initial_parameter = provider.theta
    initial_value = provider.theta.detach().clone()

    module._maybe_validate_provider_jvp_fd(
        provider,
        data,
        provider.build_cache(data),
    )

    assert provider.map_materialized
    assert provider.theta is not initial_parameter
    assert provider.theta.data_ptr() == provider.map_parameter_pointer
    torch.testing.assert_close(provider.theta, initial_value)
    assert provider.cache_misses >= 4
    assert id(provider) in module._jac_sanity_done


def test_limited_prepared_batch_request_does_not_poison_full_cache():
    provider = _SigmaResidualProvider()
    x = torch.arange(6, dtype=DTYPE).reshape(6, 1)
    y = torch.zeros_like(x)
    sigma = torch.ones_like(x)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y, sigma), batch_size=2
    )
    module = ResidualsModule(
        [provider], loader, DEVICE, cache_all_batches=True
    )

    assert len(module.prepared_batches(DEVICE, max_batches=1)) == 1
    assert len(module.prepared_batches(DEVICE)) == len(loader) == 3


def test_incompatible_target_sigma_fails_loudly():
    residual = torch.zeros(2, 2, dtype=DTYPE)
    cache = {"target_sigma": torch.ones(2, 3, dtype=DTYPE)}

    with pytest.raises(ValueError, match="cannot broadcast"):
        _fetch_target_sigma(cache, residual, opt=SimpleNamespace(vtiny=1e-16))
