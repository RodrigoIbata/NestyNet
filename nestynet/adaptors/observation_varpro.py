# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Windowed variable projection: eliminate amplitudes in observed space.

For a window ``A`` and a Gaussian family, the observed residual is linear in
the segmented model's amplitudes::

    r(theta, a) = r_y - D(theta) a,   D_j = W A phi_j(theta),

where ``phi_j`` are the unit-amplitude atoms and ``W`` is the family's
whitening (per-row sigma and optional correlated-noise whitener).  The
window otherwise induces severe amplitude--geometry correlations; solving
the amplitudes exactly in observed space at every linearization,

    a*(theta) = (D^T D + P_a)^{-1} (D^T r_y + P_a a_0),

removes that sloppiness from the outer problem.  This is the ordinary
VarPro construction with the design replaced by the *windowed, whitened*
design -- and with ``A = IdentityResponse`` it is plain weighted VarPro
with an amplitude prior.

The provider exposes the reduced residual ``r(theta) = r_y - D a*(theta)``
with the full Golub--Pereyra Jacobian (projection terms included, not the
Kaufman approximation)::

    dr = -(dD a*) - D M^{-1} [dD^T r* - D^T (dD a*)],  M = D^T D + P_a.

Both correction objects are supplied by existing analytic machinery:
``(dD a*) v`` is the child jvp restricted to nonlinear directions at the
solved amplitudes, and ``dD^T r*`` is the mixed amplitude-by-nonlinear
Hessian contraction, obtained from the child's exact-curvature hook with
the backprojected weights ``q = A^T W^T r*``.

Amplitude parameters become *derived* state: ``build_cache`` re-solves
``a*`` and writes it into parameter storage, so the reduced residual is
exactly independent of the stored amplitudes (their Jacobian columns are
zero, and finite differences agree).  The optimizer therefore effectively
optimizes only the nonlinear parameters; LM damping keeps the dead
amplitude columns harmless.  Note the write goes to parameter storage
only -- canonical re-initialization from ``*_pieces_fixed`` would revert
solved amplitudes.

Restrictions (v1): linear-in-mu family (Gaussian) and a link-free latent
chain; Poisson VarPro (an IRLS inner solve) and closed-form polylog design
columns for axis-aligned bins are future work.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from nestynet.adaptors._protocols import ExactCurvatureProvider
from nestynet.adaptors.likelihoods import LikelihoodFamily
from nestynet.adaptors.observation_growth import _leaf_segmented, _segment_column_maps
from nestynet.adaptors.observation_model import ObservationModelProvider
from nestynet.adaptors.response_operators import ResponseOperator

__all__ = ["WindowedVarProProvider"]


class WindowedVarProProvider(ObservationModelProvider):
    """Observation-model provider with exact observed-space amplitude solves."""

    def __init__(
        self,
        provider: torch.nn.Module,
        *,
        operator: ResponseOperator,
        family: LikelihoodFamily,
        y: torch.Tensor,
        x_latent: torch.Tensor,
        amp_prior_precision: float | torch.Tensor = 0.0,
        amp_prior_mean: Optional[torch.Tensor] = None,
        solve_jitter: float = 1e-12,
    ) -> None:
        if not getattr(family, "linear_in_mu", False):
            raise NotImplementedError(
                "WindowedVarProProvider requires a linear-in-mu family; Poisson "
                "VarPro needs an IRLS inner solve and is not implemented yet"
            )
        if getattr(provider, "provider", None) is not None:
            raise NotImplementedError(
                "WindowedVarProProvider requires a link-free latent chain (the "
                "wrapped provider must be the segmented adaptor itself)"
            )
        if not isinstance(provider, ExactCurvatureProvider):
            raise TypeError(
                "WindowedVarProProvider needs the wrapped provider's exact-curvature "
                "hook (residual_hessian_jvp_from_cache) for the Golub-Pereyra terms"
            )
        super().__init__(provider, operator=operator, family=family, y=y, x_latent=x_latent)
        # The optimizer's one-shot FD/JVP sanity probe is structurally
        # unreliable for a reduced VarPro residual with a sloppy amplitude
        # basis: the finite difference of the inner solve is dominated by
        # roundoff amplified through the near-null subspace (kappa(M) can
        # exceed 1e10), not by linearization error.  The Golub-Pereyra
        # linearization is validated by assert_residual_linearization in the
        # well-conditioned regime instead.
        self.skip_jac_sanity = True

        leaf = _leaf_segmented(provider)
        maps = _segment_column_maps(leaf)
        storage_by_seg: Dict[int, torch.Tensor] = {}
        for blk in leaf.blocks(1):
            segs = torch.as_tensor(blk["segments"]).reshape(-1)
            am = torch.as_tensor(blk["analytic_map"]).reshape(-1)
            lm = torch.as_tensor(blk["linear_mask"]).reshape(-1).bool()
            storage_by_seg[int(segs[0])] = am[lm]
        self._amp_ostp = torch.cat([maps[s]["ostp_amp"] for s in sorted(maps.keys())]).long()
        self._amp_storage = torch.cat([storage_by_seg[s] for s in sorted(maps.keys())]).long()
        self._m_amp = int(self._amp_ostp.numel())
        if self._m_amp == 0:
            raise ValueError("the wrapped model exposes no amplitude parameters")

        m = self._m_amp
        p_prec = torch.as_tensor(amp_prior_precision, dtype=self.x_latent.dtype)
        if p_prec.ndim == 0:
            p_prec = p_prec.expand(m).clone()
        if p_prec.numel() != m or float(p_prec.min()) < 0.0:
            raise ValueError(f"amp_prior_precision must be a nonnegative scalar or ({m},) vector")
        self.register_buffer("_amp_prior_precision", p_prec.contiguous())
        a0 = (
            torch.zeros(m, dtype=self.x_latent.dtype)
            if amp_prior_mean is None
            else torch.as_tensor(amp_prior_mean, dtype=self.x_latent.dtype).reshape(-1)
        )
        if a0.numel() != m:
            raise ValueError(f"amp_prior_mean must have {m} entries")
        self.register_buffer("_amp_prior_mean", a0.contiguous())
        self.solve_jitter = float(solve_jitter)
        # frozen at the first solve: a theta-dependent jitter would make the
        # exact Golub-Pereyra linearization disagree with finite differences
        self._jitter_frozen: Optional[float] = None

    # ------------------------------------------------------------------
    # amplitude machinery
    # ------------------------------------------------------------------
    def _unit(self, idx: int) -> torch.Tensor:
        e = torch.zeros(self.num_parameters(), device=self.x_latent.device, dtype=self.x_latent.dtype)
        e[int(idx)] = 1.0
        return e

    def _windowed_design(self, provider_cache) -> torch.Tensor:
        """D (n_res, m): whitened windowed unit-amplitude atom columns."""
        cols = []
        y, dtype = self.y_obs, self.x_latent.dtype
        mu0 = torch.zeros(int(self.operator.num_rows), self._O, device=y.device, dtype=dtype)
        for j in self._amp_ostp:
            phi = -self.provider.jvp(provider_cache, self._unit(j), out_dim=None)  # atom (Q, O)
            if phi.ndim == 1:
                phi = phi.unsqueeze(-1)
            cols.append(-self.family.dres(y, mu0, self.operator.matvec(phi)).reshape(-1))
        return torch.stack(cols, dim=1)

    def _solve_amplitudes(self, D: torch.Tensor, r_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self._m_amp
        M = D.mT @ D + torch.diag(self._amp_prior_precision)
        rhs = D.mT @ r_y.reshape(-1) + self._amp_prior_precision * self._amp_prior_mean
        if self._jitter_frozen is None:
            self._jitter_frozen = self.solve_jitter * float(M.diagonal().abs().mean() + 1.0)
        jitter = self._jitter_frozen
        eye = torch.eye(m, device=M.device, dtype=M.dtype)
        for _ in range(8):
            try:
                L = torch.linalg.cholesky(M + jitter * eye)
                a = torch.cholesky_solve(rhs.unsqueeze(-1), L).reshape(-1)
                self._jitter_frozen = jitter
                return a, M + jitter * eye
            except torch.linalg.LinAlgError:
                jitter = max(jitter * 100.0, 1e-14)
        raise torch.linalg.LinAlgError("windowed VarPro normal matrix is numerically singular")

    def _write_amplitudes(self, a: torch.Tensor) -> None:
        params = [p for p in self.provider.parameters() if p.requires_grad]
        theta = torch.nn.utils.parameters_to_vector(params).detach()
        theta[self._amp_storage.to(theta.device)] = a.to(theta.dtype)
        torch.nn.utils.vector_to_parameters(theta, params)

    # ------------------------------------------------------------------
    # cache: solve amplitudes, then linearize around the solved state
    # ------------------------------------------------------------------
    def build_cache(self, _data_unused=None, **kw) -> Dict[str, Any]:
        pre_cache = self.provider.build_cache((self.x_latent, self._y0, None), **kw)
        D = self._windowed_design(pre_cache)
        mu0 = torch.zeros(
            int(self.operator.num_rows), self._O, device=self.y_obs.device, dtype=self.x_latent.dtype
        )
        r_y = self.family.residuals(self.y_obs, self.family.mu_guard(mu0))
        a_star, M = self._solve_amplitudes(D, r_y)
        self._write_amplitudes(a_star)

        cache = super().build_cache(None, **kw)
        r_flat = cache["r"].reshape(-1)
        q = -self.operator.rmatvec(
            self.family.dres_adjoint(cache["y"], cache["mu"], cache["r"]) * cache["mu_active"]
        )  # A^T W^T r*  (Q, O)
        cache.update(
            {
                "varpro_D": D,
                "varpro_M": M,
                "varpro_a": a_star,
                "varpro_q": q,
                "varpro_r_flat": r_flat.detach(),
            }
        )
        return cache

    # ------------------------------------------------------------------
    # Golub--Pereyra linearization
    # ------------------------------------------------------------------
    def _zero_amp_components(self, v: torch.Tensor) -> torch.Tensor:
        out = torch.as_tensor(v).clone().reshape(-1)
        out[self._amp_ostp.to(out.device)] = 0.0
        return out

    def _dDa(self, cache, v_nl: torch.Tensor) -> torch.Tensor:
        """(dD a*) v as a flat residual-space vector."""
        g1 = -self.provider.jvp(cache["provider"], v_nl, out_dim=None)  # (dPhi v) a*
        if g1.ndim == 1:
            g1 = g1.unsqueeze(-1)
        dmu = self.operator.matvec(g1) * cache["mu_active"]
        return -self.family.dres(cache["y"], cache["mu"], dmu).reshape(-1)

    def _dDt_r(self, cache, v_nl: torch.Tensor) -> torch.Tensor:
        """dD^T r* along v: mixed amplitude-by-nonlinear curvature contraction."""
        h = self.provider.residual_hessian_jvp_from_cache(
            cache["provider"], v_nl, correction_weights=cache["varpro_q"]
        )
        # child residual is -f, so Sum q_i grad2(r_child)_i v = -HVP_f(q, v)
        return -torch.as_tensor(h).reshape(-1)[self._amp_ostp]

    def jvp(self, cache, v, out_dim: Optional[int] = None):
        v_nl = self._zero_amp_components(v)
        D, M = cache["varpro_D"], cache["varpro_M"]
        w1 = self._dDa(cache, v_nl)  # (dD a*) v
        da = torch.cholesky_solve(
            (self._dDt_r(cache, v_nl) - D.mT @ w1).unsqueeze(-1), torch.linalg.cholesky(M)
        ).reshape(-1)
        dr = -w1 - D @ da
        dr = dr.reshape(self._n_res_rows, self._O)
        if out_dim is not None:
            return dr[:, int(out_dim)]
        return dr

    def vjp(self, cache, w, out_dim: Optional[int] = None, **kwargs):
        w_full = self._cotangent_matrix(cache, w, out_dim).reshape(-1)
        D, M = cache["varpro_D"], cache["varpro_M"]
        L = torch.linalg.cholesky(M)
        c = torch.cholesky_solve((D.mT @ w_full).unsqueeze(-1), L).reshape(-1)
        w_proj = w_full - D @ c  # P~ w

        # term 1: adjoint of v -> -(dD a*) v against w_proj
        u = self.family.dres_adjoint(
            cache["y"], cache["mu"], w_proj.reshape(self._n_res_rows, self._O)
        )
        z = self.operator.rmatvec(u * cache["mu_active"])
        g = -torch.as_tensor(self.provider.vjp(cache["provider"], z, out_dim=None, **kwargs)).reshape(-1)

        # term 2: adjoint of the mixed-curvature contraction.  Since
        # <dD^T r* (v), c> = d/dv <f(theta, a=c), q> with r*, c, q all fixed,
        # this is an ordinary analytic gradient of the latent model evaluated
        # at amplitudes c (the child's exact-curvature hook is NOT used here:
        # it returns inconsistent results for amplitude-block directions --
        # see the design note).
        a_star = cache["varpro_a"]
        self._write_amplitudes(c.to(a_star.dtype))
        try:
            cache_c = self.provider.build_cache((self.x_latent, self._y0, None))
            t2 = torch.as_tensor(
                self.provider.vjp(cache_c, cache["varpro_q"], out_dim=None)
            ).reshape(-1)
        finally:
            self._write_amplitudes(a_star)

        out = g + t2
        return self._zero_amp_components(out)

    def jacobian(self, cache, out_dim: Optional[int] = None):
        P = self.num_parameters()
        dt = self.x_latent.dtype
        eye = torch.eye(P, device=self.x_latent.device, dtype=dt)
        J = torch.empty(self._n_res_rows, self._O, P, device=self.x_latent.device, dtype=dt)
        for i in range(P):
            J[..., i] = self.jvp(cache, eye[i], out_dim=None)
        if out_dim is not None:
            return J[:, int(out_dim) : int(out_dim) + 1, :].contiguous()
        return J.contiguous()

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        # the exact curvature of the *reduced* residual is not the child's;
        # decline so the optimizer stays on the Gauss-Newton backbone
        return None

    # ------------------------------------------------------------------
    # conveniences
    # ------------------------------------------------------------------
    def solved_amplitudes(self, cache: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        if cache is None:
            cache = self.build_cache(None)
        return cache["varpro_a"]
