# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Regression tests for the direct_solve hot-path optimizations.

Each test pins a vectorized/cached fast path against a straightforward
reference implementation so future refactors cannot silently change results.
"""

import pytest
import torch

import nestynet
from nestynet.optimizer.gauss_newton_ops import (
    _LOSS_ONLY_CACHE_KW_SUPPORT,
    _build_cache_loss_only,
)
from nestynet.utils.fast_syrk import syrk_gram


# ---------------------------------------------------------------------------
# syrk-based Gram product
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("shape", [(64, 17), (17, 64), (1, 5), (200, 200)])
def test_syrk_gram_matches_matmul(dtype, shape):
    torch.manual_seed(0)
    J = torch.randn(*shape, dtype=dtype)
    H = syrk_gram(J)
    if H is None:  # platform without an accessible BLAS syrk: fallback path is used
        pytest.skip("BLAS syrk unavailable on this platform")
    ref = J.transpose(0, 1) @ J
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.allclose(H, ref, rtol=tol, atol=tol * float(ref.abs().max()))
    # exact symmetry by construction
    assert torch.equal(H, H.transpose(0, 1))


def test_syrk_gram_rejects_unsupported_inputs():
    assert syrk_gram(torch.randn(4, 4, dtype=torch.complex128)) is None
    assert syrk_gram(torch.randn(4, 4, 4)) is None


# ---------------------------------------------------------------------------
# vectorized + cached OSTP index maps
# ---------------------------------------------------------------------------
def _reference_block_indices(bm, segments):
    """Nested-loop reference for the 6-tuple block_indices_for_segments.

    The single map is OSTP enumeration over the requested segments with TSOP
    index values.  The retired 7-tuple carried a duplicate global_map slot
    whose position-chunk extraction from all_global_map only agreed with the
    analytic map for requests aligned to the build partition (it diverged for
    segment subsets with Nout > 1).
    """
    idx_lists = {k: [] for k in "abcK"}
    for s in segments:
        idx_lists["a"].extend(range(s * bm.a_size, (s + 1) * bm.a_size))
        idx_lists["b"].extend(range(s * bm.b_size, (s + 1) * bm.b_size))
        idx_lists["c"].extend(range(s * bm.c_size, (s + 1) * bm.c_size))
        idx_lists["K"].extend(range(s * bm.K_size, (s + 1) * bm.K_size))
    fit = {k: (torch.tensor(v) if v else None) for k, v in idx_lists.items()}

    Nout, Psm = bm.Nout_size, bm.Psm
    Ns_local, Ns_global = len(segments), bm.num_segments
    Na, Nb, Nc, NK = bm.Na, bm.Nb, bm.Nc, bm.NK
    N = Ns_local * Nout * Psm
    am = torch.empty(N, dtype=torch.long)
    dm = torch.empty(N, dtype=torch.long)
    for d in range(Nout):
        for sl, sg in enumerate(segments):
            base_i = (d * Ns_local + sl) * Psm
            off = 0
            for n_t, base_k in (
                (Na, 0),
                (Nb, Ns_global * Nout * Na),
                (Nc, Ns_global * Nout * (Na + Nb)),
                (NK, Ns_global * Nout * (Na + Nb + Nc)),
            ):
                for j in range(n_t):
                    am[base_i + off + j] = base_k + sg * (Nout * n_t) + d * n_t + j
                    dm[base_i + off + j] = d
                off += n_t
    return fit["a"], fit["b"], fit["c"], fit["K"], am, dm


@pytest.mark.parametrize("model_name,Nout,Nx,S", [
    ("G_Model", 1, 5, 7),
    ("G_Model", 3, 2, 5),
    ("P_Model", 1, 3, 4),
])
def test_block_indices_match_reference(model_name, Nout, Nx, S, device):
    wrap = nestynet.nets.NestyNet_Model(
        model_name, Nout, Nx, S, 0.1, torch.float64, device
    )
    bm = wrap.base_model
    bm.build_global_map_for_all_segments(list(range(S)), S)

    for segs in ([0], [2, 0, 1], list(range(S)), [S - 1, 0]):
        got = bm.block_indices_for_segments(0, 0, segs)
        ref = _reference_block_indices(bm, segs)
        for t_got, t_ref in zip(got, ref):
            if t_ref is None:
                assert t_got is None
            else:
                assert torch.equal(t_got.cpu(), t_ref)

    # cached second call must return equal (but independent) tensors
    first = bm.block_indices_for_segments(0, 0, [2, 0, 1])
    second = bm.block_indices_for_segments(0, 0, [2, 0, 1])
    for t1, t2 in zip(first, second):
        if t1 is not None:
            assert torch.equal(t1, t2)
            assert t1 is not t2  # callers may mutate their copy safely


def test_build_global_map_blocked_layout(device):
    wrap = nestynet.nets.NestyNet_Model("G_Model", 2, 3, 6, 0.1, torch.float64, device)
    bm = wrap.base_model
    maps = {}
    for blk in (6, 2, 1):
        bm.build_global_map_for_all_segments(list(range(6)), blk)
        maps[blk] = (bm.all_global_map.clone(), bm.all_dimension_map.clone())
        # every parameter appears exactly once
        assert torch.equal(
            torch.sort(bm.all_global_map).values,
            torch.arange(bm.all_global_map.numel(), device=bm.all_global_map.device),
        )
    # whole-model block: per-(d,s) tiles in O-major order
    gm6, _ = maps[6]
    # rebuilding with the same key must reproduce the cached result
    bm.build_global_map_for_all_segments(list(range(6)), 6)
    assert torch.equal(bm.all_global_map, gm6)


# ---------------------------------------------------------------------------
# fused parameter scatter
# ---------------------------------------------------------------------------
def test_update_model_parameters_roundtrip(device):
    wrap = nestynet.nets.NestyNet_Model("G_Model", 2, 3, 5, 0.1, torch.float64, device)
    bm = wrap.base_model
    pieces = [
        *bm.a_pieces_fixed, *bm.b_pieces_fixed, *bm.c_pieces_fixed, *bm.K_pieces_fixed,
    ]
    total = sum(t.numel() for t in pieces)
    torch.manual_seed(1)
    p = torch.randn(total, dtype=torch.float64, device=device)
    bm.update_model_parameters(p)
    flat_after = torch.cat([t.reshape(-1) for t in pieces])
    assert torch.equal(flat_after, p)

    # non-contiguous vectors must also work (fallback path)
    p2 = torch.randn(2 * total, dtype=torch.float64, device=device)[::2]
    assert not p2.is_contiguous()
    bm.update_model_parameters(p2)
    flat_after2 = torch.cat([t.reshape(-1) for t in pieces])
    assert torch.equal(flat_after2, p2)


# ---------------------------------------------------------------------------
# loss-only cache builds (need_derivatives=False)
# ---------------------------------------------------------------------------
def test_loss_only_cache_matches_full_cache(device):
    wrap = nestynet.nets.NestyNet_Model("G_Model", 2, 3, 5, 0.1, torch.float64, device)
    bm = wrap.base_model
    torch.manual_seed(3)
    x = torch.randn(64, 3, dtype=torch.float64, device=device)
    y = torch.randn(64, 2, dtype=torch.float64, device=device)
    segs = torch.arange(5)

    full = bm.build_cache((x, y, None), segs)
    lite = bm.build_cache((x, y, None), segs, need_derivatives=False)

    assert "sigma" in full and "sigma" not in lite
    assert torch.equal(full["f"], lite["f"])
    assert torch.equal(full["soft"], lite["soft"])
    for k in ("a", "b", "K"):
        assert torch.equal(full[k], lite[k])


def test_loss_only_cache_through_adaptor(device):
    wrap = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 4, 0.1, torch.float64, device)
    adaptor = nestynet.adaptors.SegmentedAdaptor(wrap, segments=torch.arange(4))
    torch.manual_seed(4)
    x = torch.randn(32, 2, dtype=torch.float64, device=device)
    y = torch.randn(32, 1, dtype=torch.float64, device=device)

    full = adaptor.build_cache((x, y, None))
    lite = adaptor.build_cache((x, y, None), need_derivatives=False)
    assert "sigma" in full and "sigma" not in lite

    r_full = adaptor.residuals(full, (x, y))
    r_lite = adaptor.residuals(lite, (x, y))
    assert torch.equal(r_full, r_lite)


def test_loss_only_cache_runtime_fallback_is_instance_scoped(device):
    class KwOnlyProvider:
        def __init__(self, *, reject_loss_only):
            self.reject_loss_only = reject_loss_only
            self.need_derivatives_seen = []

        def build_cache(self, data, **kw):
            need_derivatives = bool(kw.get("need_derivatives", True))
            self.need_derivatives_seen.append(need_derivatives)
            if self.reject_loss_only and not need_derivatives:
                raise KeyError("sigma")
            return {"data": data, "need_derivatives": need_derivatives}

    _LOSS_ONLY_CACHE_KW_SUPPORT.pop(KwOnlyProvider, None)
    rejecting_provider = KwOnlyProvider(reject_loss_only=True)
    data = (
        torch.randn(4, 1, dtype=torch.float64, device=device),
        torch.randn(4, 1, dtype=torch.float64, device=device),
        None,
    )

    cache = _build_cache_loss_only(rejecting_provider, data)
    assert cache["need_derivatives"] is True
    assert rejecting_provider.need_derivatives_seen == [False, True]
    assert _LOSS_ONLY_CACHE_KW_SUPPORT[KwOnlyProvider] is True

    cache = _build_cache_loss_only(rejecting_provider, data)
    assert cache["need_derivatives"] is True
    assert rejecting_provider.need_derivatives_seen == [False, True, True]

    accepting_provider = KwOnlyProvider(reject_loss_only=False)
    cache = _build_cache_loss_only(accepting_provider, data)
    assert cache["need_derivatives"] is False
    assert accepting_provider.need_derivatives_seen == [False]


# ---------------------------------------------------------------------------
# memoized parameter stacks + version-counter fingerprints
# ---------------------------------------------------------------------------
def test_stacked_parameters_memo_invalidates_on_mutation(device):
    wrap = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 4, 0.1, torch.float64, device)
    bm = wrap.base_model

    s1 = bm._stacked_parameters()
    s2 = bm._stacked_parameters()
    assert s1[0] is s2[0]  # cache hit returns the same tensors

    torch.manual_seed(5)
    x = torch.randn(16, 2, dtype=torch.float64, device=device)
    with torch.no_grad():
        f_before = wrap(x).clone()

    # in-place mutation of an optimizer-owned parameter must invalidate
    with torch.no_grad():
        next(bm.parameters()).add_(0.5)
    s3 = bm._stacked_parameters()
    assert s3[0] is not s1[0]

    # update_model_parameters must also invalidate, and no-grad forward must
    # track the change (it reads through the memo)
    pieces = [
        *bm.a_pieces_fixed, *bm.b_pieces_fixed, *bm.c_pieces_fixed, *bm.K_pieces_fixed,
    ]
    p = torch.cat([t.reshape(-1) for t in pieces]) + 0.25
    bm.update_model_parameters(p)
    with torch.no_grad():
        f_after = wrap(x)
    assert not torch.equal(f_before, f_after)

    # no-grad (memoized) and grad-enabled (legacy) forwards agree
    f_grad = wrap(x)
    with torch.no_grad():
        f_nograd = wrap(x)
    assert torch.equal(f_grad.detach(), f_nograd)


def test_stacked_parameters_memo_sees_vector_to_parameters(device):
    """`vector_to_parameters` swaps `param.data` WITHOUT bumping the in-place
    version counter; the fingerprint must catch it via the storage pointer
    (this is exactly how the FD/JVP sanity check perturbs parameters)."""
    wrap = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 3, 0.1, torch.float64, device)
    bm = wrap.base_model
    torch.manual_seed(6)
    x = torch.randn(8, 2, dtype=torch.float64, device=device)
    with torch.no_grad():
        f0 = wrap(x).clone()  # populates the memo

    params = list(bm.parameters())
    theta0 = torch.nn.utils.parameters_to_vector(params).detach()
    torch.nn.utils.vector_to_parameters(theta0 + 0.1, params)
    with torch.no_grad():
        f1 = wrap(x)
    assert not torch.equal(f0, f1)

    torch.nn.utils.vector_to_parameters(theta0, params)
    with torch.no_grad():
        f2 = wrap(x)
    assert torch.allclose(f0, f2)


def test_param_pack_apply_bumps_version(device):
    wrap = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 3, 0.1, torch.float64, device)
    bm = wrap.base_model
    from nestynet.optimizer.param_packs import ParamPack

    params = list(bm.parameters())
    pack = ParamPack(
        model=bm,
        params_tsop=params,
        shapes=[p.shape for p in params],
        ostp_to_tsop=torch.arange(sum(p.numel() for p in params)),
    )
    versions = [p._version for p in params]
    vec = torch.cat([p.reshape(-1) for p in params]) + 1.0
    pack.apply_tsop_(vec)
    assert all(p._version > v for p, v in zip(params, versions))
    assert torch.equal(torch.cat([p.reshape(-1) for p in params]), vec)


# ---------------------------------------------------------------------------
# damped direct Cholesky solve
# ---------------------------------------------------------------------------
def test_dense_damped_cholesky_solve_solves_damped_system():
    torch.manual_seed(2)
    n = 64
    J = torch.randn(200, n, dtype=torch.float64)
    JTJ = J.T @ J
    g = torch.randn(n, dtype=torch.float64)
    D = torch.diagonal(JTJ).clone()
    lam = 0.37

    class _Host:
        lambda_scheme = "marquardt"
        use_rho_with_marquardt = False

    from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin

    host = _Host()
    h, its, pred = LinearAlgebraMixin._dense_damped_cholesky_solve(host, JTJ, g, lam, D_lm=D)
    A = JTJ + lam * torch.diag(D)
    res = A @ h + g
    assert float(res.norm() / g.norm()) < 1e-10
