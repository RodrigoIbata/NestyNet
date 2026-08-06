# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Observed-space observability and adjoint-canonical growth for windowed fits.

Companion to :mod:`nestynet.adaptors.observation_model`.  When data are
observed through a response operator ``A`` (binning, masks, PSF, projection),
the natural home of every seeding and ranking decision moves from latent
space to observed space:

* the residual signal that should drive segment growth is not the observed
  residual ``r`` itself but its adjoint backprojection to the latent nodes,
  ``q = -(dr/df)^T r`` (for a plain Gaussian window this is ``A^T W r``);
* a candidate segment's usefulness is measured by its *observed* response:
  the amplitude Jacobian columns ``c = dr/da`` (which carry the full chain
  ``family o A o link``), giving the linearized optimal amplitude
  ``a = -(C^T C + ridge)^{-1} C^T r`` and the predicted objective decrease
  ``gain = 0.5 r^T C (C^T C + ridge)^{-1} C^T r``;
* a segment with negligible observed column energy ``chi2_s = tr(C^T C)`` is
  *window-invisible*: it can change the latent field only where the window
  has no support, and should stay inert (or be anchored by a persistent
  prior) rather than build structure inside ``C = 0`` regions.

The functions here realize that program on top of the existing deterministic
canonical machinery: the mirror-identity affine embedding and the
residual-aligned direction/bias construction of the base model are reused
unchanged, and only the metric (which residual, which amplitude solve) moves
to observed space.  Everything works for any likelihood family through the
family's linearization; the affine seed additionally requires a
linear-in-``mu`` family and a link-free latent chain, since only then is the
windowed affine problem an exact GLS.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch

__all__ = [
    "segment_observability",
    "window_invisible_segments",
    "rank_segments_by_observed_gain",
    "windowed_affine_seed",
    "adjoint_canonical_growth",
]


# ---------------------------------------------------------------------------
# structure helpers
# ---------------------------------------------------------------------------

def _leaf_segmented(provider):
    """Deepest wrapped adaptor exposing a segmented base model and blocks."""
    node = provider
    leaf = None
    while node is not None:
        if getattr(node, "base_model", None) is not None and callable(getattr(node, "blocks", None)):
            leaf = node
        node = getattr(node, "provider", None)
    if leaf is None:
        raise TypeError(
            "Could not locate a segmented leaf adaptor under the observation model"
        )
    return leaf


def _storage_to_ostp_permutation(leaf) -> Optional[torch.Tensor]:
    """Map storage (TSOP) slots to provider-jvp (OSTP) coordinates.

    ``_provider_ostp_to_tsop`` is a pure gather ``v_tsop[t] = v_ostp[perm[t]]``;
    feeding it ``arange(P)`` therefore returns ``perm`` itself.  This is the
    same verified mapping the linearization audits rely on.
    """
    mapper = getattr(leaf, "_provider_ostp_to_tsop", None)
    if not callable(mapper):
        return None
    p = int(leaf.num_parameters())
    perm = torch.as_tensor(mapper(torch.arange(p, dtype=torch.float64))).round().long().reshape(-1)
    if perm.numel() != p or not torch.equal(perm.sort().values, torch.arange(p)):
        return None
    return perm


def _segment_column_maps(leaf) -> Dict[int, Dict[str, torch.Tensor]]:
    """Per-segment provider-jvp (OSTP) column indices, all and amplitude-only.

    The block dicts carry parallel arrays in block-local order:
    ``analytic_map`` (storage slots of the block's parameters) and
    ``linear_mask`` (True on amplitude entries).  Storage slots are converted
    to jvp coordinates through the leaf's OSTP->TSOP gather.
    """
    perm = _storage_to_ostp_permutation(leaf)
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for blk in leaf.blocks(1):
        segs = torch.as_tensor(blk["segments"]).reshape(-1)
        if int(segs.numel()) != 1:
            raise RuntimeError("expected per-segment blocks from blocks(block_size=1)")
        am = torch.as_tensor(blk["analytic_map"]).reshape(-1)
        lm = torch.as_tensor(blk["linear_mask"]).reshape(-1).bool()
        cols_all = am if perm is None else perm[am]
        cols_amp = am[lm] if perm is None else perm[am[lm]]
        out[int(segs[0])] = {"ostp_all": cols_all, "ostp_amp": cols_amp}
    return out


def _unit(p: int, idx: int, *, device, dtype) -> torch.Tensor:
    e = torch.zeros(p, device=device, dtype=dtype)
    e[idx] = 1.0
    return e


def _amp_columns(provider, cache, cols: torch.Tensor) -> torch.Tensor:
    """Observed residual-Jacobian columns for the given OSTP indices."""
    P = int(provider.num_parameters())
    dev, dt = provider.x_latent.device, provider.x_latent.dtype
    return torch.stack(
        [provider.jvp(cache, _unit(P, int(c), device=dev, dtype=dt)).reshape(-1) for c in cols],
        dim=1,
    )


# ---------------------------------------------------------------------------
# observability
# ---------------------------------------------------------------------------

def segment_observability(provider, cache: Optional[dict] = None, *, columns: str = "amplitude") -> Dict[int, float]:
    """Observed-space column energy ``chi2_s`` per active segment.

    With ``columns="amplitude"`` this is the windowed response energy of each
    segment's unit-amplitude atoms, ``chi2_s = ||dr/da_s||^2`` -- the
    quantitative form of "does this hinge survive the window?".
    """
    if columns not in ("amplitude", "all"):
        raise ValueError("columns must be 'amplitude' or 'all'")
    if cache is None:
        cache = provider.build_cache(None)
    J = provider.jacobian(cache)  # (rows, O, P)
    energy = (J * J).sum(dim=(0, 1))
    maps = _segment_column_maps(_leaf_segmented(provider.provider))
    key = "ostp_amp" if columns == "amplitude" else "ostp_all"
    return {s: float(energy[m[key]].sum()) for s, m in sorted(maps.items())}


def window_invisible_segments(
    provider,
    cache: Optional[dict] = None,
    *,
    rel_tol: float = 1e-6,
    columns: str = "amplitude",
) -> List[int]:
    """Segments whose observed response energy is negligible relative to the best."""
    chi2 = segment_observability(provider, cache, columns=columns)
    ref = max(chi2.values()) if chi2 else 0.0
    return [s for s, val in chi2.items() if val < rel_tol * ref]


# ---------------------------------------------------------------------------
# observed-space ranking of existing segments
# ---------------------------------------------------------------------------

def rank_segments_by_observed_gain(
    provider,
    segments: Optional[Sequence[int]] = None,
    *,
    cache: Optional[dict] = None,
    ridge: float = 1e-8,
) -> List[Dict[str, Any]]:
    """Score segments by the linearized objective decrease of an amplitude refit.

    For each segment's amplitude columns ``C``: ``step = -(C^T C + ridge)^{-1}
    C^T r`` and ``gain = -0.5 g^T step >= 0``.  Useful for activation and
    reseeding decisions; sorted by decreasing gain.
    """
    if cache is None:
        cache = provider.build_cache(None)
    maps = _segment_column_maps(_leaf_segmented(provider.provider))
    seg_ids = sorted(maps.keys()) if segments is None else [int(s) for s in segments]

    J = provider.jacobian(cache)  # (rows, O, P)
    Jf = J.reshape(-1, int(provider.num_parameters()))
    r = cache["r"].reshape(-1)

    results: List[Dict[str, Any]] = []
    for s in seg_ids:
        if s not in maps:
            raise ValueError(f"segment {s} is not among the active blocks")
        cols = maps[s]["ostp_amp"]
        C = Jf[:, cols]
        G = C.mT @ C
        g = C.mT @ r
        m = int(cols.numel())
        step = torch.linalg.solve(G + ridge * torch.eye(m, device=G.device, dtype=G.dtype), -g)
        results.append(
            {
                "segment": s,
                "gain": float(-0.5 * (g @ step)),
                "chi2": float(G.diagonal().sum()),
                "amplitude_step": step,
            }
        )
    results.sort(key=lambda item: item["gain"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# windowed affine seed (mirror-identity embedding through the window)
# ---------------------------------------------------------------------------

@torch.no_grad()
def windowed_affine_seed(
    provider,
    *,
    segments: Optional[Sequence[int]] = None,
    ridge: float = 1e-8,
    clear_amplitudes: bool = True,
) -> Dict[str, Any]:
    """Solve the affine problem *through the window* and embed it canonically.

    Finds the latent affine field ``f_o = x . beta_o + c_o`` minimizing the
    observed objective ``0.5 ||rho(y, A f)||^2`` (exact GLS: requires a
    linear-in-``mu`` family and a link-free latent chain), then embeds it with
    the base model's own mirror-identity construction by handing
    ``canonical_init_affine_ls`` the exact affine pseudo-targets ``X1 theta``
    -- so the slot conventions live in one place.

    With ``clear_amplitudes=True`` (default) all active segments' amplitudes
    are zeroed first, so the seeded model's observed residual is exactly the
    windowed-GLS optimum; hinge shapes are kept for later growth.
    """
    if not getattr(provider.family, "linear_in_mu", False):
        raise NotImplementedError(
            "windowed_affine_seed requires a linear-in-mu family; for count data "
            "warm-start the latent (see the observation-model design note) and "
            "use adjoint_canonical_growth instead"
        )
    child = provider.provider
    if getattr(child, "provider", None) is not None:
        raise NotImplementedError(
            "windowed_affine_seed requires a link-free latent chain (the wrapped "
            "provider must be the segmented adaptor itself)"
        )

    leaf = _leaf_segmented(child)
    base = leaf.base_model
    x = provider.x_latent
    q_nodes, nx = int(x.shape[0]), int(x.shape[1])
    n_out = int(provider.n_outputs)
    dev, dt = x.device, x.dtype

    if clear_amplitudes:
        for s in _segment_column_maps(leaf):
            base.a_pieces_fixed[s].zero_()
        base.commit_fixed_parameters_to_fit_()

    X1 = torch.cat([x, torch.ones(q_nodes, 1, device=dev, dtype=dt)], dim=1)  # (Q, Nx+1)
    y = provider.y_obs
    mu0 = provider.family.mu_guard(
        provider.operator.matvec(torch.zeros(q_nodes, n_out, device=dev, dtype=dt))
    )
    r0 = provider.family.residuals(y, mu0)

    theta = torch.empty(nx + 1, n_out, device=dev, dtype=dt)
    eye = torch.eye(nx + 1, device=dev, dtype=dt)
    for o in range(n_out):
        cols = []
        for j in range(nx + 1):
            dmu = torch.zeros(int(provider.operator.num_rows), n_out, device=dev, dtype=dt)
            dmu[:, o] = provider.operator.matvec(X1[:, j])
            cols.append(provider.family.dres(y, mu0, dmu).reshape(-1))
        D = torch.stack(cols, dim=1)  # (rows*O, Nx+1)
        theta[:, o] = torch.linalg.solve(D.mT @ D + ridge * eye, -(D.mT @ r0.reshape(-1)))

    seg_arg = segments if segments is not None else torch.arange(base.num_segments)
    info = base.canonical_init_affine_ls(x, X1 @ theta, segments=seg_arg)
    return {"theta": theta, **info}


# ---------------------------------------------------------------------------
# adjoint-canonical growth
# ---------------------------------------------------------------------------

@torch.no_grad()
def adjoint_canonical_growth(
    provider,
    segments: Sequence[int],
    *,
    ridge: float = 1e-6,
    bias_mode: str = "quantile",
    orthogonalize: bool = True,
    observability_floor: Optional[float] = None,
    max_backtracks: int = 6,
) -> List[Dict[str, Any]]:
    """Greedy observed-space segment growth (adjoint-canonical construction).

    For each segment in order: (i) backproject the current observed residual
    to the latent nodes, ``q = -(dr/df)^T r``; (ii) reuse the base model's
    residual-aligned direction and bias construction on ``q``; (iii) solve the
    new segment's amplitudes in *observed* space from its Jacobian columns
    (which carry the window, link, and likelihood weighting), with backtracking
    on the true objective; (iv) snapshot-restore if no decrease is found.

    A candidate whose observed column energy falls below
    ``observability_floor`` is left inert (zero amplitudes): the window cannot
    see it, and fitting it would build structure inside unobserved regions.

    Returns one record per segment: ``segment, chi2, gain, dev_before,
    dev_after, visible, accepted, amp_scale``.  Deviance never increases.
    """
    leaf = _leaf_segmented(provider.provider)
    base = leaf.base_model
    n_out, width = int(base.Nout_size), int(base.seg_width)
    maps = _segment_column_maps(leaf)

    records: List[Dict[str, Any]] = []
    for seg in segments:
        s = int(seg)
        if s not in maps:
            raise ValueError(f"segment {s} is not among the active blocks")
        snapshot = (
            base.a_pieces_fixed[s].clone(),
            base.b_pieces_fixed[s].clone(),
            base.K_pieces_fixed[s].clone(),
        )

        cache = provider.build_cache(None)
        dev0 = float(provider.deviance(cache))
        r = cache["r"]
        u_mu = provider.family.dres_adjoint(cache["y"], cache["mu"], r) * cache["mu_active"]
        q = -provider.operator.rmatvec(u_mu)  # latent descent signal (A^T W r for Gaussian)

        base.canonical_init_segment_from_residual(
            s, provider.x_latent, q, ridge=ridge, bias_mode=bias_mode, orthogonalize=orthogonalize
        )
        base.a_pieces_fixed[s].zero_()
        base.commit_fixed_parameters_to_fit_()

        cache1 = provider.build_cache(None)
        r1 = cache1["r"].reshape(-1)
        cols = maps[s]["ostp_amp"]
        C = _amp_columns(provider, cache1, cols)
        G = C.mT @ C
        g = C.mT @ r1
        chi2 = float(G.diagonal().sum())
        # deviance at the seeded, zero-amplitude state: identical to dev0
        # unless the reseed overwrote a previously active segment
        dev_seeded = float(provider.deviance(cache1))
        record: Dict[str, Any] = {
            "segment": s,
            "chi2": chi2,
            "dev_before": dev0,
            "dev_seeded": dev_seeded,
        }

        if observability_floor is not None and chi2 < observability_floor:
            # window-invisible candidate: keep it inert rather than let it
            # build structure the data cannot constrain
            record.update(
                {"visible": False, "accepted": False, "gain": 0.0, "dev_after": dev0, "amp_scale": 0.0}
            )
            records.append(record)
            continue

        m = int(cols.numel())
        step = torch.linalg.solve(G + ridge * torch.eye(m, device=G.device, dtype=G.dtype), -g)
        gain = float(-0.5 * (g @ step))

        a_view = base.a_pieces_fixed[s].view(n_out, width)
        accepted = False
        scale = 1.0
        dev1 = dev0
        for _ in range(max(1, int(max_backtracks))):
            a_view.copy_((scale * step).view(n_out, width))
            base.commit_fixed_parameters_to_fit_()
            dev1 = float(provider.deviance())
            if dev1 < dev0:
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            base.a_pieces_fixed[s].copy_(snapshot[0])
            base.b_pieces_fixed[s].copy_(snapshot[1])
            base.K_pieces_fixed[s].copy_(snapshot[2])
            base.commit_fixed_parameters_to_fit_()
            dev1 = dev0
            scale = 0.0

        record.update(
            {"visible": True, "accepted": accepted, "gain": gain, "dev_after": dev1, "amp_scale": scale}
        )
        records.append(record)
    return records
