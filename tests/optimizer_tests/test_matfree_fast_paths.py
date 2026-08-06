# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Regression tests for the matfree fast paths:

* fused analytic jvp/vjp kernels vs the reference implementations
* fused provider-level normal operators vs jvp/vjp composition
* batched jvp_multi/vjp_multi kernels vs column loops
* DampedJTJ operator (matvec/matmat/diag/dense + HVP counter)
* matmat propagation through the operator stack (Sum/Shifted/Weighted)
* SPLA auto-enable for LM_strategy='matfree' (spla_enable=None)
* matfree HVP telemetry and SPLA-aware quality gating
"""

import pytest
import torch

import nestynet
from nestynet.distributed.ops import DistributedJTJ
from nestynet.optimizer.gauss_newton_ops import (
    BlockDiagJTJ,
    DampedJTJ,
    DenseJTJ,
    DiagAddedJTJ,
    ScaledJTJ,
    SchurJTJ,
    SelectJTJ,
    ShiftedJTJ,
    SliceJTJ,
    SumJTJ,
    WeightedJTJ,
    linop_matmat,
    matmat_via_matvec,
)

DTYPE = torch.float64
DEVICE = torch.device("cpu")


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

@pytest.fixture(params=[(1, 5, 9), (2, 3, 7), (3, 1, 4)],
                ids=["O1_Nx5", "O2_Nx3", "O3_Nx1"])
def leaf_and_cache(request):
    Nout, Nx, S = request.param
    torch.manual_seed(7)
    model = nestynet.nets.NestyNet_Model("G_Model", Nout, Nx, S, 0.1, DTYPE, DEVICE)
    leaf = getattr(model, model.model_attr_name)
    B = 33
    x = torch.randn(B, Nx, dtype=DTYPE)
    y = torch.randn(B, Nout, dtype=DTYPE)
    cache = leaf.build_cache((x, y), torch.arange(S))
    return leaf, cache, Nout, B


# --------------------------------------------------------------------------
# fused kernel parity
# --------------------------------------------------------------------------

def test_fused_jvp_parity(leaf_and_cache):
    leaf, cache, Nout, B = leaf_and_cache
    P = cache["S"] * cache["Pseg"]
    for o in range(Nout):
        v = torch.randn(P, dtype=DTYPE)
        got = leaf.analytic_jvp_from_cache(cache, v, out_dim=o)
        ref = leaf.analytic_jvp_from_cache_reference(cache, v, out_dim=o)
        assert torch.allclose(got, ref, atol=1e-13)
    v = torch.randn(Nout, P, dtype=DTYPE)
    got = leaf.analytic_jvp_from_cache(cache, v, out_dim=None)
    ref = leaf.analytic_jvp_from_cache_reference(cache, v, out_dim=None)
    assert torch.allclose(got, ref, atol=1e-13)


def test_fused_vjp_parity(leaf_and_cache):
    leaf, cache, Nout, B = leaf_and_cache
    for o in range(Nout):
        w = torch.randn(B, dtype=DTYPE)
        got = leaf.analytic_vjp_from_cache(cache, w, out_dim=o)
        ref = leaf.analytic_vjp_from_cache_reference(cache, w, out_dim=o)
        assert torch.allclose(got, ref, atol=1e-13)
    w = torch.randn(B, Nout, dtype=DTYPE)
    got = leaf.analytic_vjp_from_cache(cache, w, out_dim=None)
    ref = leaf.analytic_vjp_from_cache_reference(cache, w, out_dim=None)
    assert torch.allclose(got, ref, atol=1e-13)


def test_multi_kernels_match_column_loops(leaf_and_cache):
    leaf, cache, Nout, B = leaf_and_cache
    P = cache["S"] * cache["Pseg"]
    R = 6
    V = torch.randn(R, P, dtype=DTYPE)
    JV = leaf.analytic_jvp_multi_from_cache(cache, V, out_dim=0)
    JV_ref = torch.stack(
        [leaf.analytic_jvp_from_cache_reference(cache, V[r], out_dim=0) for r in range(R)],
        dim=1,
    )
    assert torch.allclose(JV, JV_ref, atol=1e-13)

    Wm = torch.randn(B, R, dtype=DTYPE)
    GV = leaf.analytic_vjp_multi_from_cache(cache, Wm, out_dim=0)
    GV_ref = torch.cat(
        [leaf.analytic_vjp_from_cache_reference(cache, Wm[:, r], out_dim=0) for r in range(R)],
        dim=0,
    )
    assert torch.allclose(GV, GV_ref, atol=1e-13)


def test_multi_kernels_decline_multi_output_all(leaf_and_cache):
    leaf, cache, Nout, B = leaf_and_cache
    if Nout == 1:
        pytest.skip("single-output models take the batched path for out_dim=None")
    P = cache["S"] * cache["Pseg"]
    with pytest.raises(NotImplementedError):
        leaf.analytic_jvp_multi_from_cache(cache, torch.randn(3, P, dtype=DTYPE), out_dim=None)
    with pytest.raises(NotImplementedError):
        leaf.analytic_vjp_multi_from_cache(cache, torch.randn(B, 3, dtype=DTYPE), out_dim=None)


def test_fused_normal_matvec_matches_jvp_vjp_composition(leaf_and_cache):
    leaf, cache, Nout, B = leaf_and_cache
    P = cache["S"] * cache["Pseg"]
    v = torch.randn(P, dtype=DTYPE)
    row_weight = torch.linspace(0.25, 1.75, B * Nout, dtype=DTYPE).reshape(B, Nout)

    Jv = leaf.analytic_jvp_from_cache(cache, v, out_dim=0)
    ref = leaf.analytic_vjp_from_cache(cache, row_weight[:, 0] * Jv, out_dim=0).reshape(-1)
    got = leaf.normal_matvec_from_cache(cache, v, out_dim=0, row_weight=row_weight)

    assert torch.allclose(got, ref, atol=1e-12)


def test_fused_normal_matmat_matches_jvp_vjp_composition(leaf_and_cache):
    leaf, cache, Nout, B = leaf_and_cache
    P = cache["S"] * cache["Pseg"]
    R = 5
    V = torch.randn(P, R, dtype=DTYPE)
    row_weight = torch.linspace(0.5, 1.5, B, dtype=DTYPE)

    cols = []
    for r in range(R):
        Jv = leaf.analytic_jvp_from_cache(cache, V[:, r], out_dim=0)
        cols.append(leaf.analytic_vjp_from_cache(cache, row_weight * Jv, out_dim=0).reshape(-1))
    ref = torch.stack(cols, dim=1)
    got = leaf.normal_matmat_from_cache(cache, V, out_dim=0, row_weight=row_weight)

    assert torch.allclose(got, ref, atol=1e-12)


def test_fused_normal_matmat_vector_input_matches_matvec(leaf_and_cache):
    leaf, cache, _Nout, _B = leaf_and_cache
    P = cache["S"] * cache["Pseg"]
    v = torch.randn(P, dtype=DTYPE)

    got = leaf.normal_matmat_from_cache(cache, v, out_dim=0)
    ref = leaf.normal_matvec_from_cache(cache, v, out_dim=0).reshape(-1, 1)

    assert torch.allclose(got, ref, atol=1e-12)


# --------------------------------------------------------------------------
# operator stack
# --------------------------------------------------------------------------

def _spd(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    H = torch.randn(n, n, dtype=DTYPE, generator=g)
    return H @ H.T + n * torch.eye(n, dtype=DTYPE)


def test_damped_jtj_matches_dense():
    n = 12
    H = _spd(n)
    D = torch.rand(n, dtype=DTYPE) + 0.5
    lam = 0.7
    damp = DampedJTJ(DenseJTJ(H), lam, D)
    A = H + lam * torch.diag(D)
    v = torch.randn(n, dtype=DTYPE)
    V = torch.randn(n, 4, dtype=DTYPE)
    assert torch.allclose(damp(v), A @ v)
    assert torch.allclose(damp.matvec(v), A @ v)
    assert torch.allclose(damp.matmat(V), A @ V)
    assert torch.allclose(damp.diag(), A.diagonal())
    assert torch.allclose(damp.dense(), A)


def test_damped_jtj_counts_products():
    n = 8
    damp = DampedJTJ(DenseJTJ(_spd(n)), 0.1, torch.ones(n, dtype=DTYPE))
    damp.matvec(torch.randn(n, dtype=DTYPE))
    damp(torch.randn(n, dtype=DTYPE))
    damp.matmat(torch.randn(n, 5, dtype=DTYPE))
    # n_products counts operator columns (algorithmic HVP equivalents);
    # the call counters expose batching (5 columns in a single matmat call).
    assert damp.n_products == 1 + 1 + 5
    assert damp.n_matvec_calls == 2
    assert damp.n_matmat_calls == 1
    assert damp.n_matmat_columns == 5
    assert damp.matvec_ms_total >= 0.0
    assert damp.matmat_ms_total >= 0.0


def test_operator_stack_matmat_parity():
    n, R = 12, 4
    H1 = _spd(5, seed=1)
    H2 = _spd(7, seed=2)
    s = SumJTJ([
        ShiftedJTJ(WeightedJTJ(DenseJTJ(H1), 2.5), 0, n),
        ShiftedJTJ(DenseJTJ(H2), 5, n),
    ])
    V = torch.randn(n, R, dtype=DTYPE)
    ref = matmat_via_matvec(s, V)
    assert torch.allclose(s.matmat(V), ref)
    assert torch.allclose(linop_matmat(s, V), ref)
    # vector passthrough
    v = torch.randn(n, dtype=DTYPE)
    assert torch.allclose(s.matmat(v.unsqueeze(-1)).squeeze(-1), s.matvec(v))


class _CountingDenseOp:
    def __init__(self, H):
        self.H = H
        self.shape = tuple(H.shape)
        self.has_dense = True
        self.n_matvec = 0
        self.n_matmat = 0

    def matvec(self, v):
        self.n_matvec += 1
        return self.H @ v

    def matmat(self, V):
        self.n_matmat += 1
        return self.H @ V

    def diag(self):
        return self.H.diagonal()

    def dense(self):
        return self.H


def test_scaled_jtj_matmat_preserves_inner_batching():
    n, R = 9, 5
    H = _spd(n, seed=10)
    S = torch.rand(n, dtype=DTYPE) + 0.5
    inner = _CountingDenseOp(H)
    op = ScaledJTJ(inner, S)
    V = torch.randn(n, R, dtype=DTYPE)

    got = op.matmat(V)
    ref = S[:, None] * (H @ (S[:, None] * V))

    assert torch.allclose(got, ref)
    assert inner.n_matmat == 1
    assert inner.n_matvec == 0


def test_distributed_jtj_matmat_uses_one_collective(monkeypatch):
    n, R = 7, 4
    inner = _CountingDenseOp(_spd(n, seed=11))
    op = DistributedJTJ(inner)
    V = torch.randn(n, R, dtype=DTYPE)
    calls = {"all_reduce": 0}

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def _fake_all_reduce(_tensor, op=None, group=None):
        _ = op, group
        calls["all_reduce"] += 1

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    got = op.matmat(V)

    assert torch.allclose(got, inner.H @ V)
    assert inner.n_matmat == 1
    assert inner.n_matvec == 0
    assert calls["all_reduce"] == 1


def test_structural_wrappers_preserve_matmat_batching():
    n, R = 10, 3
    H = _spd(n, seed=12)
    V = torch.randn(n, R, dtype=DTYPE)

    inner_diag = _CountingDenseOp(H)
    d = torch.rand(n, dtype=DTYPE) + 0.1
    diag_added = DiagAddedJTJ(inner_diag, d)
    assert torch.allclose(diag_added.matmat(V), (H + torch.diag(d)) @ V)
    assert inner_diag.n_matmat == 1
    assert inner_diag.n_matvec == 0

    idx = torch.tensor([0, 2, 5, 7], dtype=torch.long)
    inner_slice = _CountingDenseOp(H)
    sliced = SliceJTJ(inner_slice, idx)
    Vs = torch.randn(int(idx.numel()), R, dtype=DTYPE)
    assert torch.allclose(sliced.matmat(Vs), H[idx][:, idx] @ Vs)
    assert inner_slice.n_matmat == 1
    assert inner_slice.n_matvec == 0

    inner_select = _CountingDenseOp(H)
    selected = SelectJTJ(inner_select, idx)
    assert torch.allclose(selected.matmat(Vs), H[idx][:, idx] @ Vs)
    assert inner_select.n_matmat == 1
    assert inner_select.n_matvec == 0

    H1 = _spd(5, seed=13)
    H2 = _spd(5, seed=14)
    inner_b1 = _CountingDenseOp(H1)
    inner_b2 = _CountingDenseOp(H2)
    block = BlockDiagJTJ([inner_b1, inner_b2])
    got = block.matmat(V)
    ref = torch.block_diag(H1, H2) @ V
    assert torch.allclose(got, ref)
    assert inner_b1.n_matmat == 1
    assert inner_b2.n_matmat == 1
    assert inner_b1.n_matvec == 0
    assert inner_b2.n_matvec == 0


def test_schur_jtj_matmat_parity_with_dense_schur():
    n, R = 6, 2
    H = _spd(n, seed=15)
    keep = torch.tensor([0, 2, 4], dtype=torch.long)
    elim = torch.tensor([1, 3, 5], dtype=torch.long)
    D = torch.rand(n, dtype=DTYPE) + 0.5
    op = SchurJTJ(DenseJTJ(H), keep, elim, D_union=D, lam=0.2, prefer_dense=True)
    V = torch.randn(int(keep.numel()), R, dtype=DTYPE)

    assert op.has_dense
    assert torch.allclose(op.matmat(V), op.dense() @ V)
    assert torch.allclose(op.matmat(V), matmat_via_matvec(op, V))


def test_sum_jtj_matvec_does_not_alias_children():
    n = 6
    H = _spd(n, seed=3)
    child = DenseJTJ(H)
    s = SumJTJ([child, child])
    v = torch.randn(n, dtype=DTYPE)
    assert torch.allclose(s.matvec(v), 2.0 * (H @ v))


class _CountingAdaptor(nestynet.adaptors.SegmentedAdaptor):
    """SegmentedAdaptor that counts kernel invocations."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.n_jvp = 0
        self.n_vjp = 0
        self.n_jvp_multi = 0
        self.n_vjp_multi = 0
        self.n_normal_matvec = 0
        self.n_normal_matmat = 0

    def jvp(self, *a, **kw):
        self.n_jvp += 1
        return super().jvp(*a, **kw)

    def vjp(self, *a, **kw):
        self.n_vjp += 1
        return super().vjp(*a, **kw)

    def jvp_multi(self, *a, **kw):
        self.n_jvp_multi += 1
        return super().jvp_multi(*a, **kw)

    def vjp_multi(self, *a, **kw):
        self.n_vjp_multi += 1
        return super().vjp_multi(*a, **kw)

    def normal_matvec(self, *a, **kw):
        self.n_normal_matvec += 1
        return super().normal_matvec(*a, **kw)

    def normal_matmat(self, *a, **kw):
        self.n_normal_matmat += 1
        return super().normal_matmat(*a, **kw)


def _make_matfree_op(adaptor_cls=nestynet.adaptors.SegmentedAdaptor):
    from nestynet.optimizer.gauss_newton_ops import MatFreeJTJ

    torch.manual_seed(11)
    model = nestynet.nets.NestyNet_Model("G_Model", 1, 3, 5, 0.1, DTYPE, DEVICE)
    adaptor = adaptor_cls(model, segments=torch.arange(5))
    x = torch.randn(24, 3, dtype=DTYPE)
    y = torch.randn(24, 1, dtype=DTYPE)
    cache = adaptor.build_cache((x, y))
    op = MatFreeJTJ(cache, adaptor, residual_fn=None, out_dim=0, dtype=DTYPE,
                    dimension_map=getattr(model, "all_dimension_map", None),
                    global_map=getattr(model, "all_global_map", None))
    return op, adaptor


def test_matfree_jtj_matmat_parity():
    op, _adaptor = _make_matfree_op()
    P = op.shape[0]
    V = torch.randn(P, 4, dtype=DTYPE)
    ref = matmat_via_matvec(op, V)
    assert torch.allclose(op.matmat(V), ref, atol=1e-12)


def test_matfree_jtj_matmat_actually_uses_batched_kernels():
    # Parity alone would pass on a silent fallback to column loops; assert that
    # one matmat call really took the provider-level fused normal path.
    op, adaptor = _make_matfree_op(_CountingAdaptor)
    P = op.shape[0]
    V = torch.randn(P, 4, dtype=DTYPE)
    op.matmat(V)
    assert adaptor.n_normal_matmat == 1
    assert adaptor.n_normal_matvec == 0
    assert adaptor.n_jvp_multi == 0
    assert adaptor.n_vjp_multi == 0
    assert adaptor.n_jvp == 0
    assert adaptor.n_vjp == 0


def test_matfree_jtj_matvec_uses_fused_normal_kernel():
    op, adaptor = _make_matfree_op(_CountingAdaptor)
    P = op.shape[0]
    op.matvec(torch.randn(P, dtype=DTYPE))
    assert adaptor.n_normal_matvec == 1
    assert adaptor.n_normal_matmat == 0
    assert adaptor.n_jvp_multi == 0
    assert adaptor.n_vjp_multi == 0
    assert adaptor.n_jvp == 0
    assert adaptor.n_vjp == 0


# --------------------------------------------------------------------------
# end-to-end matfree behaviour
# --------------------------------------------------------------------------

def _make_optimizer(strategy="matfree", **cfg_kw):
    nestynet.default_setup.initialize_environment(3)
    Nx, Nout, S, B = 2, 1, 6, 256
    model = nestynet.nets.NestyNet_Model("G_Model", Nout, Nx, S, 0.1, DTYPE, DEVICE)
    x = torch.randn(B, Nx, dtype=DTYPE)
    y = (torch.sin(x[:, :1]) + 0.5 * x[:, 1:2] ** 2)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=B)

    def factory(_opt):
        seg = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(S))
        return nestynet.optimizer.ResidualsModule(providers=[seg], dataloader=dl, device=DEVICE)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy=strategy, log_file=None, log_to_console=False,
        verbose=False, iter_check=10_000, **cfg_kw,
    )
    opt = nestynet.optimizer.Predictive_LM_Optimizer(list(model.parameters()), [factory], cfg=cfg)
    return opt


def test_matfree_spla_auto_enabled_by_default():
    # Pin the spectral (Nystrom) level off: this test verifies that the
    # segment-native SPLA solver engages under the auto default.
    opt = _make_optimizer("matfree", nystrom_enable=False)
    assert opt.spla_enable is None  # tri-state default survives config plumbing
    losses = []
    for _ in range(4):
        loss, _val = opt.step()
        losses.append(float(loss))
        if opt.state.get("halt"):
            break
    # SPLA branch telemetry proves the SPLA solver actually ran
    assert opt.state.get("spla_branch") is not None
    assert (opt.state.get("pcg_info") or {}).get("solver") == "spla"
    assert losses[-1] < losses[0]


def test_matfree_default_engages_spectral_nystrom():
    # New default semantics: the spectral (Nystrom) level is part of
    # automatic SPLA, so a plain matfree run engages it first.
    opt = _make_optimizer("matfree")
    assert opt.nystrom_enable is None  # tri-state follows the SPLA decision
    for _ in range(4):
        opt.step()
        if opt.state.get("halt"):
            break
    assert str(opt.state.get("spla_route_label", "")).startswith("nystrom_"), (
        opt.state.get("spla_route_label"), opt.state.get("nystrom_fallback_reason"))


def test_matfree_spla_explicit_false_respected():
    opt = _make_optimizer("matfree", spla_enable=False)
    for _ in range(3):
        opt.step()
        if opt.state.get("halt"):
            break
    assert (opt.state.get("pcg_info") or {}).get("solver") == "pcg"


def test_matfree_hvp_telemetry_present():
    opt = _make_optimizer("matfree", spla_enable=False)
    for _ in range(3):
        opt.step()
        if opt.state.get("halt"):
            break
    count = opt.state.get("lm_matfree_hvp_count_last")
    its = opt.state.get("lm_matfree_pcg_iterations_last")
    overhead = opt.state.get("lm_matfree_hvp_overhead_last")
    assert isinstance(count, int) and count > 0
    assert isinstance(its, int) and its >= 0
    assert overhead == count - its
    # residual reuse: post-PCG diagnostics should not add unconditional
    # products on top of the PCG iterations (a handful from preconditioner
    # setup / symmetry probes on probe iterations is fine)
    assert overhead <= 2 * int(getattr(opt, "linalg_symmetry_probes", 2)) + 3


def test_spla_exact_relres_preferred_over_solver_stats():
    opt = _make_optimizer("matfree")  # SPLA auto-on
    for _ in range(4):
        opt.step()
        if opt.state.get("halt"):
            break
    if (opt.state.get("pcg_info") or {}).get("solver") != "spla":
        pytest.skip("SPLA did not handle the final solve on this run")
    exact = opt.state.get("spla_final_relres_exact")
    if exact is None:
        # plain preconditioned-PCG branch: recurrence residual is already the
        # original-system residual, nothing to stash
        return
    # the reported relres must be the exact original-system value SPLA
    # validated, not the (possibly projected) solver stats
    assert float(opt.state.get("pcg_relres")) == pytest.approx(float(exact), rel=1e-12)


def test_matfree_quality_gate_uses_spla_rtol():
    opt = _make_optimizer("matfree", nystrom_enable=False)  # segment-native SPLA auto-on
    for _ in range(4):
        opt.step()
        if opt.state.get("halt"):
            break
    if (opt.state.get("pcg_info") or {}).get("solver") == "spla":
        gate = opt.state.get("lm_strategy_rtol_gate_last")
        assert gate is not None
        # gate must be SPLA's own (looser) target, not the 1e-6-floored schedule
        assert float(gate) == pytest.approx(float(opt.state.get("pcg_rtol_alg")), rel=1e-12)


def test_explicit_strategy_unaffected_by_spla_auto():
    opt = _make_optimizer("explicit")
    losses = []
    for _ in range(3):
        loss, _val = opt.step()
        losses.append(float(loss))
        if opt.state.get("halt"):
            break
    assert (opt.state.get("pcg_info") or {}).get("solver") == "pcg"
    assert losses[-1] < losses[0]
