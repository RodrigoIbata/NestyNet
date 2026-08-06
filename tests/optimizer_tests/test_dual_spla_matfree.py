# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
SPLA / matfree support for DualSegmentedAdaptor stacks, including P_Model and
T_Model outer stages.

Covers: (i) the (B,) jvp out_dim shape contract for mixture models; (ii) the
composite chain-rule jvp/vjp/normal products against the dense Jacobian and
finite differences; (iii) the dual spla_hinge_columns / spla_diag_jtj provider
hooks; (iv) end-to-end matfree fits with automatic SPLA (spectral level) that
must certify and decrease, compared against direct_solve and plain-PCG lanes;
(v) the forced spla_u_source="spla" route (no hinge-column crash); (vi) the
stage-1 linear-refinement skip for softmax PDF mixtures.
"""

import pytest
import torch
import torch.nn.utils as nnutils

import nestynet
from nestynet.default_setup import initialize_environment

torch.set_default_dtype(torch.float64)

DEVICE = torch.device("cpu")
DTYPE = torch.float64
B = 256
NX = 2
NMID = 3
SEGS = 6


def _data(seed=0, n=2 * B):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, NX, generator=g, dtype=DTYPE)
    y = torch.exp(-0.5 * (x ** 2).sum(1, keepdim=True)) / (2 * torch.pi)
    return x, y


def _build_dual(outer_name, x=None, y=None, seed=42):
    """G_Model inner stage -> `outer_name` outer stage; PDF mixtures get a
    canonical init on (h, y) so the composed Jacobian is alive at start."""
    initialize_environment(seed=seed)
    m1 = nestynet.nets.NestyNet_Model("G_Model", NMID, NX, SEGS, 0.1, DTYPE, DEVICE, seg_width=1)
    mo = nestynet.nets.NestyNet_Model(outer_name, 1, NMID, SEGS, 0.1, DTYPE, DEVICE)
    a1 = nestynet.adaptors.SegmentedAdaptor(m1, segments=torch.arange(SEGS))
    ao = nestynet.adaptors.SegmentedAdaptor(mo, segments=torch.arange(SEGS))
    dual = nestynet.adaptors.DualSegmentedAdaptor(a1, ao)
    if outer_name in ("P_Model", "T_Model") and x is not None:
        with torch.no_grad():
            h = dual._stage0(x)
        getattr(mo, mo.model_attr_name).canonical_init_pdf_greedy(h, y)
    return dual


def _fit(dual, x, y, strategy, n_epochs=15, **cfg_kw):
    ds = torch.utils.data.TensorDataset(x, y)
    loader = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=False, drop_last=True)

    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(providers=[dual], dataloader=loader, device=DEVICE)

    cfg = nestynet.optimizer.LMConfig(LM_strategy=strategy, iter_info=0, chisq_tol=1e-14, **cfg_kw)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(list(dual.parameters()), [factory], cfg=cfg)
    first = None
    loss = None
    for _ in range(n_epochs):
        loss, _val = opt.step()
        if first is None:
            first = float(loss)
        if opt.state.get("halt"):
            break
    return first, float(loss), opt.state


# --------------------------------------------------------------------------
# (i) leaf shape contract
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["P_Model", "T_Model", "G_Model"])
def test_leaf_jvp_out_dim_returns_flat_batch(name):
    initialize_environment(seed=1)
    mo = nestynet.nets.NestyNet_Model(name, 1, NMID, SEGS, 0.1, DTYPE, DEVICE)
    ao = nestynet.adaptors.SegmentedAdaptor(mo, segments=torch.arange(SEGS))
    h = torch.randn(B, NMID, dtype=DTYPE)
    y = torch.rand(B, 1, dtype=DTYPE) + 0.1
    cache = ao.build_cache((h, y), segments=torch.arange(SEGS))
    v = torch.randn(ao.num_parameters(), dtype=DTYPE)
    jv = ao.jvp(cache, v, out_dim=0)
    assert jv.shape == (B,), f"{name}: jvp(out_dim=0) must be (B,), got {tuple(jv.shape)}"


# --------------------------------------------------------------------------
# (ii) composite chain rule against dense J and finite differences
# --------------------------------------------------------------------------

@pytest.mark.parametrize("outer", ["G_Model", "P_Model", "T_Model"])
def test_dual_jvp_vjp_match_dense_jacobian_and_fd(outer):
    x, y = _data(seed=3, n=B)
    dual = _build_dual(outer, x, y)
    cache = dual.build_cache((x, y))
    P = dual.num_parameters()
    J = dual.jacobian(cache)  # (B, O, P)
    assert float(J.norm()) > 1e-6, f"{outer}: composed Jacobian is dead at init"

    torch.manual_seed(7)
    v = torch.randn(P, dtype=DTYPE)
    jv = dual.jvp(cache, v)
    assert jv.shape == (B, 1)
    truth = torch.einsum("bop,p->bo", J, v)
    rel = float((jv - truth).norm() / truth.norm())
    assert rel < 1e-10, f"{outer}: jvp vs dense J rel err {rel:.3e}"

    # FD through the real parameter write-back (OSTP -> TSOP map included)
    eps = 1e-6
    params = list(dual.parameters())
    th0 = nnutils.parameters_to_vector(params).detach().clone()
    dv = dual._provider_ostp_to_tsop(v)
    nnutils.vector_to_parameters(th0 + eps * dv, params)
    rp = dual.residuals(dual.build_cache((x, y)), (x, y)).reshape(-1)
    nnutils.vector_to_parameters(th0 - eps * dv, params)
    rm = dual.residuals(dual.build_cache((x, y)), (x, y)).reshape(-1)
    nnutils.vector_to_parameters(th0, params)
    fd = (rp - rm) / (2 * eps)
    rel_fd = float((fd - jv.reshape(-1)).norm() / max(float(fd.norm()), 1e-30))
    assert rel_fd < 1e-5, f"{outer}: jvp vs FD rel err {rel_fd:.3e}"

    u = torch.randn(B, 1, dtype=DTYPE)
    vj = dual.vjp(cache, u).reshape(-1)
    truth_vj = torch.einsum("bop,bo->p", J, u)
    rel_vj = float((vj - truth_vj).norm() / truth_vj.norm())
    assert rel_vj < 1e-10, f"{outer}: vjp vs dense J rel err {rel_vj:.3e}"


def test_dual_normal_matvec_matches_dense():
    x, y = _data(seed=5, n=B)
    dual = _build_dual("P_Model", x, y)
    cache = dual.build_cache((x, y))
    P = dual.num_parameters()
    J = dual.jacobian(cache).reshape(B, P)
    torch.manual_seed(11)
    v = torch.randn(P, dtype=DTYPE)
    got = dual.normal_matvec(cache, v, out_dim=0)
    want = J.T @ (J @ v)
    rel = float((got - want).norm() / want.norm())
    assert rel < 1e-10, f"normal_matvec vs dense JtJ rel err {rel:.3e}"


# --------------------------------------------------------------------------
# (iii) provider hooks: hinge columns + diagonal
# --------------------------------------------------------------------------

@pytest.mark.parametrize("outer", ["G_Model", "P_Model"])
def test_dual_spla_hinge_columns_orthonormal(outer):
    x, y = _data(seed=9, n=B)
    dual = _build_dual(outer, x, y)
    cache = dual.build_cache((x, y))
    r = 5
    out = dual.spla_hinge_columns(cache, r)
    assert out is not None
    U, info = out
    P = dual.num_parameters()
    assert U.shape == (P, r)
    orth = float((U.T @ U - torch.eye(r, dtype=U.dtype)).norm())
    assert orth < 1e-10
    assert info["mode"] == "curv"
    # gate modes have no single-stage analogue for a composed chain; they must
    # still return a usable curvature basis instead of crashing
    out_gate = dual.spla_hinge_columns(cache, r, mode="gate")
    assert out_gate is not None and out_gate[0].shape == (P, r)


def test_dual_spla_diag_jtj_matches_dense():
    x, y = _data(seed=13, n=B)
    dual = _build_dual("P_Model", x, y)
    cache = dual.build_cache((x, y))
    d = dual.spla_diag_jtj(cache)
    P = dual.num_parameters()
    J = dual.jacobian(cache).reshape(B, P)
    want = (J * J).sum(0) / float(B)  # (1/R)·diag(JtJ), R = B·O with O=1
    rel = float((d - want).norm() / want.norm())
    assert rel < 1e-12


# --------------------------------------------------------------------------
# (iv) end-to-end matfree + automatic SPLA vs direct and plain PCG
# --------------------------------------------------------------------------

@pytest.mark.parametrize("outer", ["P_Model", "T_Model"])
def test_dual_matfree_auto_spla_certifies_and_decreases(outer):
    x, y = _data(seed=17)
    dual = _build_dual(outer, x, y)
    first, last, st = _fit(dual, x, y, "matfree", n_epochs=15)
    required_factor = 1.0 if outer == "P_Model" else 0.05
    assert last < required_factor * first, (
        f"matfree auto-SPLA failed its {outer} decrease contract: "
        f"{first:.3e} -> {last:.3e}"
    )
    assert st.get("spla_solve_status") == "final_residual_certified"
    assert st.get("spla_step_status") == "nonlinear_decrease_accepted"


def test_dual_matfree_matches_direct_and_beats_nothing():
    """Peter's first-experiment protocol at small P: compare the automatic-SPLA
    matfree lane against dense direct_solve and the plain-PCG (Jacobi) lane on
    the same G->P_Model dual and the same init."""
    x, y = _data(seed=21)
    lanes = {}
    for tag, strategy, kw in (
        ("direct", "direct_solve", dict(spla_enable=False)),
        ("auto_spla", "matfree", {}),
        ("plain_pcg", "matfree", dict(spla_enable=False, nystrom_enable=False)),
    ):
        dual = _build_dual("P_Model", x, y, seed=42)  # same seed -> same init
        first, last, st = lanes[tag] = (*_fit(dual, x, y, strategy, n_epochs=12), )
    d_first, d_last, _ = lanes["direct"]
    s_first, s_last, s_st = lanes["auto_spla"]
    p_first, p_last, _ = lanes["plain_pcg"]
    assert abs(s_first - d_first) < 1e-12 * max(1.0, abs(d_first)), "lanes did not share the init"
    assert d_last < 0.05 * d_first
    assert s_last < 0.05 * s_first
    assert p_last < 0.5 * p_first  # plain PCG converges more slowly; only sanity-gate it
    # the certified SPLA lane must be in the same quality ballpark as dense direct
    assert s_last < 20.0 * max(d_last, 1e-12)
    assert s_st.get("spla_solve_status") == "final_residual_certified"


def test_dual_forced_spla_u_source_runs_without_hinge_crash():
    x, y = _data(seed=25)
    dual = _build_dual("P_Model", x, y)
    first, last, st = _fit(
        dual, x, y, "matfree", n_epochs=8,
        nystrom_enable=False, spla_u_source="spla",
    )
    assert last < 0.5 * first
    assert st.get("spla_solve_status") == "final_residual_certified"


@pytest.mark.parametrize("name", ["P_Model", "T_Model"])
def test_single_stage_pdf_matfree_smoke(name):
    """Single-stage P/T models through matfree + automatic SPLA (the spectral
    level is model-agnostic and must engage without softplus hinge geometry)."""
    initialize_environment(seed=42)
    x, y = _data(seed=29)
    mo = nestynet.nets.NestyNet_Model(name, 1, NX, SEGS, 0.1, DTYPE, DEVICE)
    ao = nestynet.adaptors.SegmentedAdaptor(mo, segments=torch.arange(SEGS))
    ds = torch.utils.data.TensorDataset(x, y)
    loader = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=False, drop_last=True)

    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(providers=[ao], dataloader=loader, device=DEVICE)

    cfg = nestynet.optimizer.LMConfig(LM_strategy="matfree", iter_info=0, chisq_tol=1e-14)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(list(ao.parameters()), [factory], cfg=cfg)
    first = None
    for _ in range(12):
        loss, _val = opt.step()
        if first is None:
            first = float(loss)
        if opt.state.get("halt"):
            break
    assert float(loss) < 0.05 * first
    assert opt.state.get("spla_solve_status") == "final_residual_certified"


# --------------------------------------------------------------------------
# (v) stage-1 linear refinement dispatch
# --------------------------------------------------------------------------

def test_dual_linear_refinement_skips_pdf_mixture_stage1():
    x, y = _data(seed=33, n=B)
    dual = _build_dual("P_Model", x, y)
    ds = torch.utils.data.TensorDataset(x, y)
    loader = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=False, drop_last=True)
    rm = nestynet.optimizer.ResidualsModule(providers=[dual], dataloader=loader, device=DEVICE)
    idx, vals = dual.linear_refinement([rm], device=DEVICE, lam_LM=1e-3)
    assert idx is None and vals is None, "softmax-mixture stage-1 must skip the linear 'a' solve"


def test_dual_linear_refinement_indices_use_na_layout():
    x, y = _data(seed=37, n=B)
    dual = _build_dual("G_Model", x, y)
    perm = dual._linear_refinement_stage1_a_indices(DEVICE)
    base1 = dual._stage1.base_model
    na = int(getattr(base1, "Na", base1.seg_width))
    expected = base1.Nout_size * na * base1.num_segments
    assert perm is not None and int(perm.numel()) == expected
    # all indices must live inside the stage-1 parameter range
    assert int(perm.min()) >= dual.P0
    assert int(perm.max()) < dual.P0 + dual.P1
