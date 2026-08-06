# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Tests for the adaptive shifted-Nystrom matfree preconditioner route.

Checks: (i) low-rank-plus-damping systems solve in O(1) PCG iterations with
a certified fresh residual; (ii) the sketch is cached per linearization and
reused across lambda changes with zero additional matvecs; (iii) the route
falls through cleanly when it cannot certify; (iv) an end-to-end matfree fit
with nystrom_enable=True matches the direct-solve fit.
"""

import logging

import torch

import nestynet
from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin
from nestynet.optimizer.predictive_lm.nystrom import NystromMixin
from nestynet.optimizer.predictive_lm.spla import SPLAMixin

torch.set_default_dtype(torch.float64)


class _Host(NystromMixin, SPLAMixin, LinearAlgebraMixin):
    def __init__(self, n, direct=True):
        self.state = {}
        self.logger = logging.getLogger("test_nystrom")
        self.tiny = 1e-300
        self.vtiny = 1e-30
        self.total_parameters = n
        self.use_cpp_pcg = False
        self.spla_recycle_enable = False
        self.spla_enable = False
        self.nystrom_enable = True
        self.nystrom_rank_init = 64
        self.nystrom_rank_max = 256
        self.nystrom_tail_factor = 1.0
        self.nystrom_direct_enable = bool(direct)
        self.nystrom_direct_tail_factor = 0.05
        self.nystrom_refine_max = 8
        self.nystrom_refresh_block = 16


def _low_rank_system(n=400, r=40, lam=1e-6, seed=5):
    torch.manual_seed(seed)
    G = torch.randn(n, r)
    scales = torch.logspace(0, -3, r)
    A0 = (G * scales) @ (G * scales).T
    D = A0.diagonal().clamp(min=1e-8)
    b = torch.randn(n)
    counter = {"mv": 0}

    def matvec(v):
        counter["mv"] += 1 if v.dim() == 1 else v.shape[1]
        return A0 @ v + lam * D * v

    return A0, D, b, lam, matvec, counter


def test_nystrom_solves_low_rank_system_in_few_iterations():
    n = 400
    A0, D, b, lam, matvec, counter = _low_rank_system(n=n, lam=1e-6)
    host = _Host(n)
    host.state["lam"] = lam
    host.state["lambda_eff"] = lam
    host.state["_diag_Dlm"] = D.clone()

    # NOTE: with lam=1e-6 the damped system has kappa ~ 1e9, so the float64
    # attainable relative residual is ~eps*kappa ~ 2e-9; request a tolerance
    # above that floor.
    out = host._nystrom_try_solve(
        b, matvec=matvec, n=n, x0=None, rtol=1e-8, atol=0.0,
        minit=0, maxit=2000, track=True, verbose=False,
    )
    assert out is not None, host.state.get("nystrom_fallback_reason")
    x, (its, _res) = out
    fresh = float(torch.linalg.norm(b - (A0 @ x + lam * D * x)) / torch.linalg.norm(b))
    assert fresh <= 1e-7, fresh
    assert int(its) <= 25, int(its)
    # rank grew past the effective rank (40) but stayed modest
    assert 40 <= int(host.state["nystrom_rank"]) <= 128, host.state["nystrom_rank"]
    assert host.state["nystrom_fallback_reason"] is None


def test_nystrom_sketch_amortizes_across_lambda_changes():
    n = 300
    A0, D, b, lam, _mv, _c = _low_rank_system(n=n, r=30, lam=1e-4, seed=6)
    host = _Host(n)
    host.state["_diag_Dlm"] = D.clone()
    counter = {"mv": 0}

    def make_matvec(lam_val):
        def matvec(v):
            counter["mv"] += 1 if v.dim() == 1 else v.shape[1]
            return A0 @ v + lam_val * D * v
        return matvec

    host.state["lam"] = 1e-4
    host.state["lambda_eff"] = 1e-4
    out1 = host._nystrom_try_solve(
        b, matvec=make_matvec(1e-4), n=n, x0=None, rtol=1e-9, atol=0.0,
        minit=0, maxit=2000, track=True, verbose=False,
    )
    assert out1 is not None
    setup_after_first = int(host.state["nystrom_setup_matvecs_global"])
    assert setup_after_first > 0

    # Rejected-step scenario: lambda rises within the same linearization
    # (same generation token) -- the sketch must be reused verbatim.
    host.state["lam"] = 1e-2
    host.state["lambda_eff"] = 1e-2
    out2 = host._nystrom_try_solve(
        b, matvec=make_matvec(1e-2), n=n, x0=None, rtol=1e-9, atol=0.0,
        minit=0, maxit=2000, track=True, verbose=False,
    )
    assert out2 is not None
    assert int(host.state["nystrom_setup_matvecs_global"]) == setup_after_first
    x, _ = out2
    fresh = float(torch.linalg.norm(b - (A0 @ x + 1e-2 * D * x)) / torch.linalg.norm(b))
    assert fresh <= 1e-8, fresh


def test_nystrom_falls_through_when_certificate_fails():
    n = 300
    A0, D, b, lam, matvec, _c = _low_rank_system(n=n, r=30, lam=1e-6, seed=7)
    host = _Host(n, direct=False)  # force the PCG tier
    host.state["lam"] = lam
    host.state["lambda_eff"] = lam
    host.state["_diag_Dlm"] = D.clone()
    out = host._nystrom_try_solve(
        b, matvec=matvec, n=n, x0=None, rtol=1e-9, atol=0.0,
        minit=0, maxit=1, track=True, verbose=False,  # starved: cannot converge
    )
    assert out is None
    assert host.state["nystrom_fallback_reason"] == "certificate_failed"


def _matvec_counting(A0, D, lam_val, counter):
    def matvec(v):
        counter["mv"] += 1 if v.dim() == 1 else v.shape[1]
        return A0 @ v + lam_val * D * v
    return matvec


def test_nystrom_direct_tier_or_certified_pcg_fallback_solves():
    n, r, lam = 400, 40, 1e-6
    torch.manual_seed(5)
    G = torch.randn(n, r)
    A0 = (G * torch.logspace(0, -3, r)) @ (G * torch.logspace(0, -3, r)).T
    D = A0.diagonal().clamp(min=1e-8)
    b = torch.randn(n)
    counter = {"mv": 0}
    host = _Host(n)
    host.state.update({"lam": lam, "lambda_eff": lam, "_diag_Dlm": D.clone()})
    out = host._nystrom_try_solve(
        b, matvec=_matvec_counting(A0, D, lam, counter), n=n, x0=None,
        rtol=1e-8, atol=0.0, minit=0, maxit=2000, track=True, verbose=False,
    )
    assert out is not None, host.state.get("nystrom_fallback_reason")
    assert host.state["nystrom_mode"] in {"direct", "pcg"}
    if host.state["nystrom_mode"] == "direct":
        # Direct tier uses refinement matvecs plus the final certificate.
        assert int(host.state["nystrom_refines"]) <= 3
    x, _ = out
    fresh = float(torch.linalg.norm(b - (A0 @ x + lam * D * x)) / torch.linalg.norm(b))
    assert fresh <= 1e-7, fresh


def test_nystrom_stale_sketch_reused_across_linearizations():
    n, r, lam = 350, 30, 1e-5
    torch.manual_seed(8)
    G = torch.randn(n, r)
    A0 = (G * torch.logspace(0, -2, r)) @ (G * torch.logspace(0, -2, r)).T
    D = A0.diagonal().clamp(min=1e-8)
    b = torch.randn(n)
    counter = {"mv": 0}
    host = _Host(n)
    host.state.update({"lam": lam, "lambda_eff": lam, "_diag_Dlm": D.clone(),
                       "naccept": 0})
    out1 = host._nystrom_try_solve(
        b, matvec=_matvec_counting(A0, D, lam, counter), n=n, x0=None,
        rtol=1e-8, atol=0.0, minit=0, maxit=2000, track=True, verbose=False,
    )
    assert out1 is not None
    setup1 = int(host.state["nystrom_setup_matvecs_global"])

    # Accepted step: theta moves slightly (small operator perturbation), the
    # soft token changes, and the stale sketch must still certify with NO
    # new sketch products.  The perturbation must satisfy delta << lambda:
    # the complement of the stale factor amplifies operator changes by
    # 1/lambda, so stale reuse is only physical for slowly-varying steps.
    torch.manual_seed(9)
    dG = 1e-8 * torch.randn(n, r)
    A0b = A0 + dG @ G.T + G @ dG.T
    host.state["naccept"] = 1
    out2 = host._nystrom_try_solve(
        b, matvec=_matvec_counting(A0b, D, lam, counter), n=n, x0=None,
        rtol=1e-8, atol=0.0, minit=0, maxit=2000, track=True, verbose=False,
    )
    assert out2 is not None
    assert host.state["nystrom_mode"] == "direct"
    assert bool(host.state["nystrom_stale_used"]) is True
    assert int(host.state["nystrom_setup_matvecs_global"]) == setup1
    x, _ = out2
    fresh = float(torch.linalg.norm(b - (A0b @ x + lam * D * x)) / torch.linalg.norm(b))
    assert fresh <= 1e-7, fresh


def test_nystrom_refresh_on_large_linearization_change():
    n, r, lam = 350, 30, 1e-5
    torch.manual_seed(10)
    G = torch.randn(n, r)
    A0 = (G * torch.logspace(0, -2, r)) @ (G * torch.logspace(0, -2, r)).T
    D = A0.diagonal().clamp(min=1e-8)
    b = torch.randn(n)
    counter = {"mv": 0}
    host = _Host(n)
    host.state.update({"lam": lam, "lambda_eff": lam, "_diag_Dlm": D.clone(),
                       "naccept": 0})
    out1 = host._nystrom_try_solve(
        b, matvec=_matvec_counting(A0, D, lam, counter), n=n, x0=None,
        rtol=1e-8, atol=0.0, minit=0, maxit=2000, track=True, verbose=False,
    )
    assert out1 is not None
    setup1 = int(host.state["nystrom_setup_matvecs_global"])

    # Radical operator change: the stale factor cannot certify, the route
    # must refresh (new sketch products) and still return a certified step.
    torch.manual_seed(11)
    G2 = torch.randn(n, r)
    A0b = (G2 * torch.logspace(0, -2, r)) @ (G2 * torch.logspace(0, -2, r)).T
    D2 = A0b.diagonal().clamp(min=1e-8)
    host.state["naccept"] = 1
    host.state["_diag_Dlm"] = D2.clone()
    out2 = host._nystrom_try_solve(
        b, matvec=_matvec_counting(A0b, D2, lam, counter), n=n, x0=None,
        rtol=1e-8, atol=0.0, minit=0, maxit=2000, track=True, verbose=False,
    )
    assert out2 is not None
    assert int(host.state["nystrom_setup_matvecs_global"]) > setup1
    x, _ = out2
    fresh = float(torch.linalg.norm(b - (A0b @ x + lam * D2 * x)) / torch.linalg.norm(b))
    assert fresh <= 1e-7, fresh


def test_end_to_end_matfree_fit_with_nystrom_matches_direct():
    from nestynet.default_setup import initialize_environment

    def fit(strategy, nystrom):
        initialize_environment(9)
        model = nestynet.nets.NestyNet_Model(
            model_base_name="G_Model", Nout_size=1, Nx_size=2,
            num_segments=12, model_scale=0.3, dtype=torch.float64,
            device=torch.device("cpu"),
        )
        xt = torch.randn(500, 2)
        yt = (torch.sin(2 * xt[:, 0]) * xt[:, 1]).reshape(-1, 1)
        dl = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(xt, yt), batch_size=500
        )

        def fac(_o):
            ad = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(12))
            return nestynet.optimizer.ResidualsModule(
                providers=[ad], dataloader=dl, device=torch.device("cpu")
            )

        cfg = nestynet.optimizer.LMConfig(
            LM_strategy=strategy, max_iter=30, iter_info=10**9,
            nystrom_enable=nystrom,
        )
        opt = nestynet.optimizer.Predictive_LM_Optimizer(model.parameters(), [fac], cfg=cfg)
        loss = None
        for _ in range(30):
            loss = opt.step()
            if isinstance(loss, tuple):
                loss = loss[0]
            if opt.state.get("halt"):
                break
        return float(loss), opt.state

    loss_direct, _ = fit("direct_solve", False)
    loss_ny, st = fit("matfree", True)
    assert str(st.get("spla_route_label", "")).startswith("nystrom_"), st.get("spla_route_label")
    assert st.get("nystrom_fallback_reason") is None
    # same ballpark as the exact direct solve
    assert loss_ny <= 50.0 * max(loss_direct, 1e-12), (loss_direct, loss_ny)
