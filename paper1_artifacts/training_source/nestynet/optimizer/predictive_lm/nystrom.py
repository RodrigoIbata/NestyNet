# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Adaptive shifted-Nystrom solver/preconditioner for the matfree LM solve.

The damped Gauss-Newton system A = A0 + lam*D has an A0 whose numerically
meaningful spectrum is low-rank on fitted segmented models.  In the
D-whitened metric (A_w = A0_w + lam*I with A0_w = D^{-1/2} A0 D^{-1/2}),
a rank-k randomized Nystrom approximation A0_w ~= U diag(lam_hat) U^T with
tail lam_hat[k] <= lam yields the balanced damping-base preconditioner

    M^{-1} = U [ (Lam+lam)^{-1} - lam^{-1} ] U^T + lam^{-1} I,

whose exact-subspace preconditioned spectrum is 1 on the sketched modes and
1 + lam_tail / lam on the unresolved tail.  The usual tail condition therefore
gives kappa <= 2, up to sketching error (Frangella, Tropp & Udell,
"Randomized Nystrom Preconditioning").

Beyond preconditioning PCG, this module exploits two structural facts of
the segmented matfree regime:

* the analytic jvp/vjp kernels batch over directions at almost the cost of
  one (the forward cache is shared), so the sketch Y = A0_w @ Omega is one
  matmat call, not k matvecs;
* when the sketch tail is far below lam, M^{-1} *is* the inverse to
  relative accuracy tail/lam, so the solve reduces to a direct apply plus
  a certified iterative-refinement loop (0-3 matvecs), with PCG demoted to
  a fall-back;
* consecutive LM linearizations differ slightly, so the previous factor is
  reused optimistically ("stale") with its own whitening -- the fresh
  full-operator residual certificate decides, and a failed refinement
  triggers a subspace-iteration refresh seeded with the previous basis.

Every returned step has passed the standard fresh-residual certificate;
on any failure the route returns None and the caller falls through to the
existing SPLA/base path.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import torch
from torch import Tensor


class NystromMixin:
    """Adaptive-rank shifted-Nystrom solve route for matfree PCG systems."""

    # ------------------------------------------------------------------ #
    # cache handling: hard tokens invalidate, soft tokens mark staleness
    # ------------------------------------------------------------------ #

    def _nystrom_tokens(self, n: int, device, dtype) -> tuple[str, str]:
        """(hard, soft) generation tokens.

        hard: structural identity (size, active map, solve scaling) --
        a mismatch discards the sketch.  soft: linearization identity
        (accepted-step counter, damping diagonal) -- a mismatch marks the
        sketch stale but still usable optimistically.
        """
        import hashlib

        amap = self._spla_current_solve_amap(int(n), device)
        state = getattr(self, "state", None) or {}
        rdtype = dtype
        if rdtype is not None and getattr(rdtype, "is_complex", False):
            rdtype = torch.float64 if rdtype == torch.complex128 else torch.float32
        try:
            damping = self._spla_local_damping_diag(
                n=int(n), device=device, dtype=rdtype, fail_closed=False
            )
        except Exception:
            damping = None
        hard = (
            int(n),
            int(getattr(self, "total_parameters", int(n)) or int(n)),
            self._spla_tensor_digest(amap, exact=True),
            self._spla_tensor_digest(getattr(self, "_last_S_diag", None), exact=True),
        )
        soft = (
            int(state.get("naccept", 0) or 0),
            self._spla_tensor_digest(damping, exact=True),
        )
        hd = hashlib.blake2b(repr(hard).encode("utf-8"), digest_size=12).hexdigest()
        sd = hashlib.blake2b(repr(soft).encode("utf-8"), digest_size=12).hexdigest()
        return hd, sd

    def _nystrom_cache(self) -> Optional[dict]:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return None
        cache = state.get("_nystrom_cache", None)
        return cache if isinstance(cache, dict) else None

    # ------------------------------------------------------------------ #
    # stabilized Nystrom factorization (lambda-independent)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _nystrom_factor(Om: Tensor, Y: Tensor) -> tuple[Tensor, Tensor, float, bool]:
        """Stabilized Nystrom eigenfactor of the sketched SPSD operator.

        Returns (U, lam_hat, tail_est) with lam_hat sorted descending.
        tail_est is the estimate of the first *uncaptured* eigenvalue: the
        smallest retained lam_hat in the regular case, and 0 when the probe
        Gram matrix was rank-deficient (the sketch exhausted the operator's
        numerical range, so nothing of significance remains beyond it --
        this happens by construction when a refresh is seeded with the
        previous basis).
        """
        n, k = Om.shape
        real_dtype = Y.real.dtype
        finfo = torch.finfo(real_dtype)
        eps = finfo.eps
        nu = math.sqrt(float(n)) * eps * float(torch.linalg.matrix_norm(Y, ord="fro"))
        Yn = Y + nu * Om
        G = Om.mH @ Yn
        G = 0.5 * (G + G.mH)
        scale = float(G.diagonal().abs().max().clamp(min=1.0))
        eye = torch.eye(k, dtype=G.dtype, device=G.device)
        C = None
        for j in range(4):
            ridge = 0.0 if j == 0 else (10.0 ** j) * 10.0 * eps * scale
            try:
                C = torch.linalg.cholesky(G + ridge * eye)
                break
            except Exception:
                C = None
        deficient = False
        if C is not None:
            B = torch.linalg.solve_triangular(
                C, Yn.mH.contiguous(), upper=False
            ).mH
        else:
            # rank-deficient probe: eigh-based pseudo-inverse square root,
            # dropping the null directions instead of amplifying them.
            w, V = torch.linalg.eigh(G)
            w_max = float(w.max().clamp(min=finfo.tiny))
            # Directions with w below ~sqrt(eps)*w_max carry no trustworthy
            # information (their B columns amplify probe noise by w^-1/2);
            # drop them rather than let them poison the basis.
            mask = w > 1e-8 * w_max
            if not bool(mask.any()):
                raise RuntimeError("nystrom probe Gram matrix is numerically zero")
            deficient = bool(int(mask.sum()) < k)
            B = (Yn @ V[:, mask]) * w[mask].rsqrt().unsqueeze(0)
        U, s, _ = torch.linalg.svd(B, full_matrices=False)
        lam_hat = (s * s - nu).clamp(min=0.0)
        lam_max = float(lam_hat[0]) if lam_hat.numel() else 0.0
        # Spectral floor: eigenvalues below ~1e-12 * lam_max are numerical
        # noise; keep only the significant part of the spectrum.  Hitting
        # the floor means the probe exhausted the operator's numerical
        # range -- growing the sketch further cannot help.
        keep = lam_hat > 1e-12 * max(lam_max, finfo.tiny)
        if bool(keep.any()) and int(keep.sum()) < int(lam_hat.numel()):
            U = U[:, keep]
            lam_hat = lam_hat[keep]
            deficient = True
        if deficient:
            # Honest floor: eigenvalues below the truncation are invisible
            # to the probe, so do not report an exact zero tail.
            tail_est = 1e-8 * lam_max
        else:
            tail_est = float(lam_hat[-1])
        return U, lam_hat, tail_est, deficient

    # ------------------------------------------------------------------ #
    # main route
    # ------------------------------------------------------------------ #

    def _nystrom_try_solve(self, b: Tensor, **kw):
        """Certificate-gated optimistic route: never propagates exceptions.

        Any internal failure records a fallback reason, drops the (possibly
        corrupt) sketch cache, and returns None so the caller falls through
        to the standard SPLA/base path.
        """
        try:
            return self._nystrom_try_solve_impl(b, **kw)
        except Exception as e:
            state = getattr(self, "state", None)
            if isinstance(state, dict):
                state["nystrom_fallback_reason"] = f"internal_error:{type(e).__name__}"
                state.pop("_nystrom_cache", None)
            return None

    def _nystrom_try_solve_impl(
        self,
        b: Tensor,
        *,
        matvec,
        n: Optional[int],
        x0: Optional[Tensor],
        rtol: float,
        atol: float,
        minit: int,
        maxit: Optional[int],
        track: bool,
        verbose: bool,
    ):
        """Attempt the Nystrom solve (direct tier, then PCG tier).

        Returns the solver result in the same shape as ``_pcg_solve`` or
        ``None`` to fall through to the standard SPLA/base path.  Every
        returned step has passed the fresh full-operator residual
        certificate.
        """
        state = getattr(self, "state", None)
        if not isinstance(state, dict) or matvec is None:
            return None
        n_eff = int(n) if n is not None else int(b.numel())
        if n_eff <= 8:
            return None

        lam = self._spla_current_lambda()
        if lam is None or not math.isfinite(float(lam)) or float(lam) < 0.0:
            return None
        lam = float(lam)

        try:
            D = self._spla_local_damping_diag(
                n=n_eff,
                device=b.device,
                dtype=b.real.dtype,
                fail_closed=False,
            )
        except Exception:
            D = None
        if D is None or D.numel() != n_eff:
            state["nystrom_fallback_reason"] = "no_damping_diag"
            return None
        real_dtype = b.real.dtype
        finfo = torch.finfo(real_dtype)
        D = D.to(device=b.device, dtype=real_dtype).reshape(-1).clamp_min(finfo.tiny)
        Dh = D.sqrt()

        t_route0 = time.perf_counter()
        counters = state.setdefault("nystrom_counters", {})

        def bump(key: str) -> None:
            counters[key] = int(counters.get(key, 0) or 0) + 1

        hard_tok, soft_tok = self._nystrom_tokens(n_eff, b.device, b.dtype)
        cache = self._nystrom_cache()
        if cache is not None and cache.get("hard") != hard_tok:
            cache = None
        stale = bool(cache is not None and cache.get("soft") != soft_tok)

        rank_init = max(8, int(getattr(self, "nystrom_rank_init", 32)))
        rank_max = max(rank_init, int(getattr(self, "nystrom_rank_max", 512)))
        rank_cap = min(rank_max, max(8, n_eff - 8))
        tail_factor = float(getattr(self, "nystrom_tail_factor", 1.0))
        direct_enable = bool(getattr(self, "nystrom_direct_enable", True))
        direct_tail_factor = float(getattr(self, "nystrom_direct_tail_factor", 0.05))
        refine_max = max(0, int(getattr(self, "nystrom_refine_max", 3)))
        refresh_block = max(4, int(getattr(self, "nystrom_refresh_block", 16)))

        nb = float(torch.linalg.vector_norm(b))
        if not (nb > 0.0):
            return None
        tol_cert = max(float(atol), float(rtol) * nb)
        tol_int = 0.25 * tol_cert

        def a0w_matmat(V: Tensor, dh: Tensor) -> Tensor:
            # A0_w V = D^{-1/2}(A_lam(D^{-1/2}V)) - lam*V with the current
            # lambda; A0_w itself is lambda-independent.
            W = V / dh.unsqueeze(1)
            AW = self._linop_matmat(matvec, W)
            return AW / dh.unsqueeze(1) - lam * V

        def count_setup(cols: int) -> None:
            state["nystrom_setup_matvecs_global"] = (
                int(state.get("nystrom_setup_matvecs_global", 0) or 0) + int(cols)
            )

        base_seed = int(state.get("nystrom_sketch_seed", 0x5EED) or 0x5EED)

        def fresh_block(cols: int, draw_round: int) -> Tensor:
            gen = torch.Generator(device="cpu").manual_seed(
                (base_seed + 1013904223 * int(draw_round)) & 0x7FFFFFFF
            )
            return torch.randn(n_eff, cols, generator=gen, dtype=b.dtype).to(b.device)

        def grow_fresh(cache: Optional[dict], max_rounds: int = 1) -> Optional[dict]:
            """Grow the sketch under the current whitening.

            Demand-driven: at most ``max_rounds`` doubling rounds per call;
            growth is skipped when the tail test already passes or the probe
            has exhausted the operator's numerical range.  The caller grows
            again only when the solver actually struggles.
            """
            if cache is None:
                cache = {"hard": hard_tok, "soft": soft_tok, "Om": None, "Y": None,
                         "U": None, "lam_hat": None, "Dh": Dh, "draws": 0}
            rounds = 0
            while rounds < int(max_rounds):
                lam_hat = cache["lam_hat"]
                have = 0 if cache["Om"] is None else int(cache["Om"].shape[1])
                if lam_hat is not None and have > 0:
                    tail = float(cache.get("tail", lam_hat[-1]))
                    lam_stop = tail_factor * lam
                    if lam_stop <= 0.0:
                        lam_stop = 1e-14 * max(float(lam_hat[0]), 1.0)
                    if tail <= lam_stop or have >= rank_cap or bool(cache.get("exhausted")):
                        break
                grow = rank_init if have == 0 else min(have, rank_cap - have)
                if grow <= 0:
                    break
                rounds += 1
                Om_new = fresh_block(grow, cache["draws"])
                cache["draws"] += 1
                Y_new = a0w_matmat(Om_new, Dh)
                count_setup(grow)
                cache["Om"] = Om_new if cache["Om"] is None else torch.cat([cache["Om"], Om_new], dim=1)
                cache["Y"] = Y_new if cache["Y"] is None else torch.cat([cache["Y"], Y_new], dim=1)
                cache["U"], cache["lam_hat"], cache["tail"], cache["exhausted"] = self._nystrom_factor(cache["Om"], cache["Y"])
                cache["V"] = cache["U"] * Dh.unsqueeze(1)
            if cache["U"] is None:
                return None
            cache["hard"], cache["soft"], cache["Dh"] = hard_tok, soft_tok, Dh
            state["_nystrom_cache"] = cache
            return cache

        def refresh_from(cache: dict) -> Optional[dict]:
            """Subspace-iteration refresh: re-sketch under the current
            whitening, seeded with the previous basis plus a fresh block."""
            U_prev = cache.get("U", None)
            if U_prev is None:
                return grow_fresh(None)
            # Re-whiten the previous basis into the current metric before
            # seeding the subspace iteration (V = Dh_old * U is the
            # metric-free object).
            V_prev = cache.get("V", None)
            if V_prev is not None:
                U_prev = V_prev / Dh.unsqueeze(1)
                U_prev, _ = torch.linalg.qr(U_prev)
            Om = torch.cat([U_prev, fresh_block(refresh_block, cache["draws"])], dim=1)
            cache["draws"] += 1
            Y = a0w_matmat(Om, Dh)
            count_setup(Om.shape[1])
            new = {"hard": hard_tok, "soft": soft_tok, "Om": Om, "Y": Y,
                   "Dh": Dh, "draws": cache["draws"]}
            new["U"], new["lam_hat"], new["tail"], new["exhausted"] = self._nystrom_factor(Om, Y)
            new["V"] = new["U"] * Dh.unsqueeze(1)
            state["_nystrom_cache"] = new
            return new

        def make_m_inv(cc: dict):
            """M^{-1} for M = V Lam V^T + lam * D_current (Woodbury).

            V = D_used^{1/2} U keeps the sketched eigenspace in original
            coordinates, while the damping term always uses the *current*
            diagonal: the component of the operator that changes most
            between linearizations (and that 1/lam amplifies) is thereby
            exact at zero matvec cost; only the slowly rotating eigenspace
            is stale.
            """
            V, lam_hat = cc.get("V"), cc["lam_hat"]
            tail_cc = float(cc.get("tail", lam_hat[-1]))
            if V is None or lam <= 0.0 or not torch.isfinite(lam_hat).all():
                return None, tail_cc
            Pinv = 1.0 / (lam * D)
            W = V * Pinv.unsqueeze(1)              # P^{-1} V
            Gw = torch.diag(1.0 / lam_hat) + V.mH @ W
            Gw = 0.5 * (Gw + Gw.mH)
            try:
                Cw = torch.linalg.cholesky(Gw)
            except Exception:
                jit = 1e3 * finfo.eps * float(
                    Gw.diagonal().abs().max().clamp(min=1.0)
                )
                try:
                    Cw = torch.linalg.cholesky(Gw + jit * torch.eye(Gw.shape[0], dtype=Gw.dtype, device=Gw.device))
                except Exception:
                    return None, tail_cc

            def m_inv(v: Tensor) -> Tensor:
                y = Pinv * v
                t = torch.cholesky_solve((V.mH @ y).unsqueeze(1), Cw).squeeze(1)
                return y - W @ t

            return m_inv, tail_cc

        def finalize(x: Tensor, its_i: int, mode: str, tail: float, refines: int):
            relres, certified = self._spla_record_final_residual(
                matvec, b, x, rtol=rtol, atol=atol, route="nystrom_" + mode,
                requested_rtol=rtol, internal_rtol_eff=tol_int / nb,
            )
            cc = self._nystrom_cache() or {}
            state["nystrom_rank"] = int(cc["U"].shape[1]) if cc.get("U") is not None else None
            state["nystrom_tail"] = tail
            state["nystrom_lambda"] = lam
            state["nystrom_mode"] = mode
            state["nystrom_stale_used"] = bool(mode == "direct" and stale)
            state["nystrom_refines"] = int(refines)
            state["nystrom_last_iters"] = int(its_i)
            state["nystrom_last_relres"] = float(relres)
            state["nystrom_route_ms_last"] = 1e3 * (time.perf_counter() - t_route0)
            state["nystrom_route_ms_total"] = (
                float(state.get("nystrom_route_ms_total", 0.0) or 0.0)
                + state["nystrom_route_ms_last"]
            )
            if not certified:
                state["nystrom_fallback_reason"] = "certificate_failed"
                return None
            state["nystrom_fallback_reason"] = None
            state["spla_route_label"] = "nystrom_" + mode
            if track:
                its_t = torch.tensor(its_i, dtype=torch.long, device=b.device)
                res_t = torch.tensor(relres * nb, dtype=real_dtype, device=b.device)
                return x, (its_t, res_t)
            return x

        def direct_tier(cc: dict) -> tuple[Optional[Tensor], int]:
            """M^{-1} apply + certified iterative refinement.

            Returns (x, refines) with x=None if the tier could not reach the
            internal tolerance within refine_max refinements.
            """
            m_inv, tail = make_m_inv(cc)
            if m_inv is None or lam <= 0.0:
                return None, 0
            if not bool(cc.get("exhausted")) and tail > direct_tail_factor * lam:
                return None, 0
            x = m_inv(b)
            rn_prev = float("inf")
            for m in range(refine_max + 1):
                r = b - self._linop_matvec(matvec, x)
                rn = float(torch.linalg.vector_norm(r))
                if not math.isfinite(rn):
                    return None, m
                if rn <= tol_int:
                    return x, m
                # Richardson refinement contracts by the factor
                # ||I - M^{-1}A||; keep refining while it genuinely
                # converges (each matvec is far cheaper than a sketch
                # refresh), hand over on stagnation or divergence.
                if rn > 0.9 * rn_prev:
                    return None, m
                rn_prev = rn
                if m == refine_max:
                    break
                x = x + m_inv(r)
            return None, refine_max

        def pcg_tier(cc: dict, pcg_maxit: Optional[int], label: str):
            """Nystrom-preconditioned PCG attempt with the given budget.

            Returns (result, certified_flag): result is the finalized solver
            output (or None), certified_flag says whether the certificate
            passed (to distinguish budget exhaustion from failure).
            """
            m_inv, tail = make_m_inv(cc)
            if m_inv is None:
                return None, False
            x_warm = x0
            try:
                x_try = m_inv(b)
                if x_warm is None and bool(torch.isfinite(x_try).all()):
                    x_warm = x_try
            except Exception:
                pass
            x, (its, _res) = self._pcg_solve(
                b, A=None, matvec=matvec, M_inv=m_inv, n=n_eff, x0=x_warm,
                rtol=0.25 * float(rtol), atol=0.25 * float(atol),
                minit=minit, maxit=pcg_maxit, track=True, verbose=verbose,
            )
            its_i = int(its.item()) if hasattr(its, "item") else int(its)
            out = finalize(x, its_i, "pcg", tail, 0)
            if out is not None:
                bump(label)
                return out, True
            return None, False

        def solve_attempt(cc: dict, pcg_maxit: Optional[int], tag: str):
            """Direct tier, then (budgeted) PCG tier, on the given factor."""
            if direct_enable:
                bump(f"direct_attempt_{tag}")
                x, refines = direct_tier(cc)
                if x is not None:
                    out = finalize(x, refines, "direct", float(cc.get("tail", 0.0)), refines)
                    if out is not None:
                        bump(f"direct_ok_{tag}")
                        return out
            return pcg_tier(cc, pcg_maxit, f"pcg_ok_{tag}")[0]

        # -------- cost-model policy ---------------------------------------
        # A sketch column costs the same arithmetic as one PCG matvec, so
        # reusing a stale factor is worthwhile exactly while stale PCG stays
        # under the cost of a rebuild (rank columns) plus a fresh solve.
        # Stale attempts are gated by a failure streak: after two
        # consecutive losses the gamble is skipped (rebuilding immediately),
        # re-probed every fourth linearization.
        stale_enable = bool(getattr(self, "nystrom_stale_enable", True))
        rebuild_rank = int(state.get("nystrom_good_rank", 0) or 0)
        rebuild_rank = min(max(rank_init, rebuild_rank), rank_cap)
        # Bound the stale gamble's downside: a failed attempt burns its
        # budget, so cap it well below the rebuild cost.
        budget_stale = min(max(int(getattr(self, "nystrom_pcg_budget", 30)), rebuild_rank // 2), 96)

        def note_success(cc: dict) -> None:
            state["nystrom_good_rank"] = int(cc["U"].shape[1]) if cc.get("U") is not None else 0

        def rank_of(cc) -> int:
            return int(cc["U"].shape[1]) if (cc and cc.get("U") is not None) else 0

        def budget_for(cc) -> Optional[int]:
            bud = max(int(getattr(self, "nystrom_pcg_budget", 30)), 2 * rank_of(cc))
            return bud if maxit is None else min(int(maxit), bud)

        def escalate(cc, first_tag: str):
            """Budgeted attempt; on failure double the rank and retry.

            PCG exceeding the cost-model budget (~2x rank iterations) is the
            growth signal: at that point sketch columns are cheaper than
            further iterations."""
            tries = 0
            while cc is not None and cc.get("U") is not None:
                out = solve_attempt(cc, budget_for(cc), first_tag if tries == 0 else "grown")
                if out is not None:
                    note_success(cc)
                    # proactive growth hint: a success near the budget means
                    # the next solve would be cheaper with a larger factor.
                    its = int(state.get("nystrom_last_iters", 0) or 0)
                    if its >= max(8, int(0.8 * budget_for(cc))) and rank_of(cc) < rank_cap:
                        bump("growth_hint")
                        grow_fresh(cc)
                    return out
                if rank_of(cc) >= rank_cap or tries >= 3:
                    break
                bump("grow")
                cc = grow_fresh(cc)
                tries += 1
            return None

        if cache is not None and cache.get("U") is not None:
            if not stale:
                # same linearization (lambda retry): factor is current
                out = escalate(cache, "warm")
                if out is not None:
                    return out
                cache = self._nystrom_cache()
            else:
                streak = int(state.get("nystrom_stale_streak", 0) or 0)
                probe = int(state.get("nystrom_stale_probe", 0) or 0) + 1
                state["nystrom_stale_probe"] = probe
                try_stale = stale_enable and (streak < 2 or probe % 4 == 0)
                if try_stale:
                    out = solve_attempt(cache, budget_stale, "stale")
                    if out is not None:
                        state["nystrom_stale_streak"] = 0
                        note_success(cache)
                        return out
                    state["nystrom_stale_streak"] = streak + 1
                else:
                    bump("stale_skipped")
                # rebuild fresh at the learned rank (cheaper than growing a
                # seeded refresh ever wider)
                bump("rebuild")
                cache = {"hard": hard_tok, "soft": soft_tok, "Om": None, "Y": None,
                         "U": None, "lam_hat": None, "Dh": Dh,
                         "draws": int(cache.get("draws", 0))}
                saved_init = rank_init
                rank_init = rebuild_rank  # first round builds the full width
                cache = grow_fresh(cache)
                rank_init = saved_init
        else:
            cache = grow_fresh(None)
        if cache is None or cache.get("U") is None:
            state["nystrom_fallback_reason"] = "empty_sketch"
            return None

        # -------- budget-escalated attempt with the updated factor --------
        out = escalate(cache, "fresh")
        if out is not None:
            return out
        # last resort: full caller budget with whatever factor we ended at
        cache = self._nystrom_cache()
        if cache is not None and cache.get("U") is not None:
            out = solve_attempt(cache, maxit, "last_full")
            if out is not None:
                note_success(cache)
                return out
        state.setdefault("nystrom_fallback_reason", "certificate_failed")
        return None
