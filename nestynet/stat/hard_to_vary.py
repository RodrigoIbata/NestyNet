# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""A hard-to-vary certificate for a fitted sister model.

David Deutsch's mark of a good explanation is that it is *hard to vary*: every
part is load-bearing, and there are few ways to change the account while still
fitting what it must.  That criterion has a concrete mechanical shadow in a
converged fit, and this module measures it from the sister's curvature and
function-space posterior.

Three facets, none of which is honesty in the moral sense; each is a measurement:

* **Parametric sloppiness.**  The singular-value spectrum of the standardized
  data Jacobian (the Fisher information) is the Sethna--Transtrum sloppiness
  spectrum: directions with tiny singular values are parameter combinations the
  data barely constrains, i.e. directions you can vary freely.  A hard-to-vary
  model has a compact spectrum; an easy-to-vary one has a long sloppy tail.

* **Observable degrees of freedom.**  The decisive, unit-correct discriminant is
  how many *distinguishable* ways the fitted function can be moved within the
  posterior (the effective dimension of the function-space posterior) set
  against the number of parameters.  An easy-to-vary explanation has many
  parameter combinations producing the same observable function: its observable
  degrees of freedom are far fewer than its parameters.  Over-parameterize a
  model and its observable content stays put while the free-to-vary subspace
  grows.

* **Reach.**  A rigid explanation stays pinned where it was not tested; a limp
  one explodes the moment it leaves its data.  The growth of the function-space
  posterior band off the tested domain measures reach, and is what separates a
  genuinely hard-to-vary law from a tightly-tuned but ad hoc one (an epicycle is
  parametrically stiff yet reaches nowhere).

The verdict thresholds are heuristics, exposed as arguments and reported with
their reasons; the measurements themselves are not.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class HardToVaryReport:
    """Assembled hard-to-vary measurement for a converged fit."""

    verdict: str                       # "hard-to-vary" | "mixed" | "easy-to-vary"
    n_params: int
    observable_dof: int                # distinguishable function-space directions (coincides
                                       # with the curvature rank: the posterior is rank-dim'l)
    easy_to_vary_dim: int              # parameter directions with no observable effect
    stiff_fraction: float              # observable_dof / n_params
    rank: int                          # curvature rank (data+prior constrained)
    n_null: int                        # curvature-truncated directions (near-exact gauge)
    n_data_constrained: int            # Fisher singular values within rel_floor of the top
    sloppiness_decades: float          # log10(sv_max / sv_min) of the data Jacobian
    reach_ratio: float | None          # off-domain / in-domain band width (None if not asked)
    data_singular_values: np.ndarray = field(repr=False, default=None)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        sv = d.pop("data_singular_values", None)
        d["data_singular_values"] = None if sv is None else np.asarray(sv).tolist()
        return d


def _band_width(sister, X: torch.Tensor) -> float:
    """RMS pointwise prediction standard deviation over a query cloud.

    ``uncertainty_modes`` returns singular values ``s`` with ``sum s_k^2`` equal
    to the total function-space posterior variance over the cloud (the trace),
    so the RMS pointwise std is ``sqrt(sum s_k^2 / B)``.  Taking a ratio of these
    between an in-domain and an off-domain cloud measures reach.
    """
    s, _ = sister.uncertainty_modes(X)
    s = s.detach().cpu().numpy()
    b = max(int(X.shape[0]), 1)
    return float(np.sqrt((s**2).sum() / b))


def hard_to_vary_report(
    sister,
    Xq,
    *,
    extended_points=None,
    epsilon: float = 0.01,
    rel_floor: float = 1e-3,
    stiff_hi: float = 0.6,
    stiff_lo: float = 0.34,
    reach_hi: float = 10.0,
    reach_ok: float = 3.0,
) -> HardToVaryReport:
    """Measure how hard-to-vary a converged sister fit is.

    Parameters
    ----------
    sister
        A converged ``nestynet_stat.SisterModel``.
    Xq
        Anchor cloud (shape ``(B, d_in)``) on which observable content is read.
    extended_points
        Optional cloud reaching beyond the tested domain; if given, the reach
        ratio (off-domain band width / in-domain band width) is reported.
    epsilon
        Variance tolerance for the effective (observable) dimension: the number
        of modes retaining ``1 - epsilon`` of the function-space posterior
        variance.
    rel_floor
        A data Fisher singular value counts as data-constrained if it is at
        least ``rel_floor`` of the largest (default: within three decades).
    stiff_hi, stiff_lo, reach_hi, reach_ok
        Verdict thresholds (heuristic, reported with their reasons).

    Returns
    -------
    HardToVaryReport
    """
    cur = sister.curvature
    dtype = cur.J.dtype
    P = int(cur.n_params)
    rank = int(cur.rank)
    n_null = int(cur.n_truncated)

    # --- parametric sloppiness: singular values of the standardized data Jacobian
    with torch.no_grad():
        sv = torch.linalg.svdvals(cur.J.detach()).cpu().numpy()
    sv = np.sort(np.asarray(sv, dtype=float))[::-1]
    sv_pos = sv[sv > 0.0]
    sv_max = float(sv_pos[0]) if sv_pos.size else 0.0
    n_data_constrained = int((sv >= sv_max * rel_floor).sum()) if sv_max > 0.0 else 0
    sloppiness_decades = (
        float(np.log10(sv_max / sv_pos[-1])) if sv_pos.size > 1 and sv_pos[-1] > 0 else 0.0
    )

    # --- observable degrees of freedom (the decisive, unit-correct discriminant)
    Xq_t = torch.as_tensor(np.atleast_2d(np.asarray(Xq, dtype=float)), dtype=dtype)
    observable_dof = int(sister.effective_dimension(Xq_t, epsilon))
    easy_to_vary_dim = P - observable_dof
    stiff_fraction = observable_dof / P if P > 0 else float("nan")

    # --- reach: how far the posterior band grows off the tested domain
    reach_ratio: float | None = None
    if extended_points is not None:
        Xr_t = torch.as_tensor(
            np.atleast_2d(np.asarray(extended_points, dtype=float)), dtype=dtype
        )
        w_in = _band_width(sister, Xq_t)
        w_out = _band_width(sister, Xr_t)
        reach_ratio = float(w_out / w_in) if w_in > 0.0 else float("inf")

    # --- verdict (heuristic, with reasons)
    reach_bad = reach_ratio is not None and reach_ratio > reach_hi
    reach_fine = reach_ratio is None or reach_ratio <= reach_ok
    if stiff_fraction >= stiff_hi and reach_fine:
        verdict = "hard-to-vary"
    elif stiff_fraction <= stiff_lo or reach_bad:
        verdict = "easy-to-vary"
    else:
        verdict = "mixed"

    notes: list[str] = []
    if easy_to_vary_dim > 0:
        notes.append(
            f"{easy_to_vary_dim}/{P} parameter directions produce no distinguishable "
            f"observable change: they are free to vary."
        )
    if sloppiness_decades >= 6.0:
        notes.append(
            f"the data Fisher spectrum spans {sloppiness_decades:.1f} decades: a long "
            f"sloppy tail of near-unconstrained directions."
        )
    if reach_bad:
        notes.append(
            f"the posterior band grows {reach_ratio:.0f}x off the tested domain: little reach."
        )
    elif reach_ratio is not None:
        notes.append(
            f"the posterior band grows {reach_ratio:.1f}x off the tested domain."
        )

    return HardToVaryReport(
        verdict=verdict,
        n_params=P,
        observable_dof=observable_dof,
        easy_to_vary_dim=easy_to_vary_dim,
        stiff_fraction=stiff_fraction,
        rank=rank,
        n_null=n_null,
        n_data_constrained=n_data_constrained,
        sloppiness_decades=sloppiness_decades,
        reach_ratio=reach_ratio,
        data_singular_values=sv,
        notes=tuple(notes),
    )


__all__ = ["HardToVaryReport", "hard_to_vary_report"]
