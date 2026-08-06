# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Blind chart discovery: fit -> diagnose -> lift -> refit.

Given raw samples (x, y) of a scalar time-series-like channel, discover an
input chart (today: products of periodic circles) that makes the target easy
for a NestyNet model, and return a fitted
:class:`~nestynet.charts.charted_model.ChartedModel` whose analytic
derivatives live in the raw coordinates.

The loop (validated blind on control/Kepler/torus synthetics, 2026-08):
  1. identity-chart baseline (also the fallback guard);
  2. additive (matching-pursuit) rounds: propose a frequency from the
     spectrum of the current residual, bake off subharmonic candidates with
     Gauss-Newton refinement through cheap fits, select by the KEY-SHARPNESS
     certificate (primitive key = smallest delta*), accept by residual
     reduction at the held-out comb;
  3. phase B: joint harmonic enrichment (a richer embedding is a JOINT
     effect, invisible to additive gating), gated on joint validation;
  4. final joint deep fit; if it cannot beat the identity baseline the
     identity model is returned (the search never does harm).

All gates are declared config constants. Validation is interpolation-only
(comb split): this module targets densely sampled records, not forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .chart import Chart, CircleChart, IdentityChart, ProductChart
from .charted_model import ChartedModel
from .fitting import FitConfig, comb_masks, fit_chart, gn_refine_params
from .sharpness import SharpnessConfig, SharpnessReport, key_sharpness


@dataclass
class ChartSearchConfig:
    # proposal gates
    min_cycles: int = 4              # peak must repeat >= this across the span
    propose_min_frac: float = 0.3    # residual power fraction in the peak band
    subharmonics: tuple[int, ...] = (1, 2, 3)
    prefilter_factor: float = 2.0    # candidates within this of the best survive
    # acceptance gates
    accept_min_improve: float = 3.0  # residual reduction factor per round
    max_rounds: int = 3
    harmonics: tuple[int, ...] = (2, 3)
    # deck-symmetry quotient: a k-fold cover carries a 2pi/k rotation
    # symmetry of the FITTED function on the circle; detect and quotient
    # to the primitive frequency.
    deck_divisors: tuple[int, ...] = (2, 3)
    deck_sym_tol: float = 0.05
    # selection principle
    use_sharpness: bool = True
    sharpness: SharpnessConfig = field(default_factory=SharpnessConfig)
    # fit capacities (best-of-N restarts tame LM basin roulette)
    cheap: FitConfig = field(
        default_factory=lambda: FitConfig(segments=16, epochs=300, restarts=3)
    )
    deep: FitConfig = field(
        default_factory=lambda: FitConfig(segments=48, epochs=2000, restarts=2)
    )
    baseline_segments: tuple[int, int] = (32, 64)
    gn_iters: int = 2


@dataclass
class ChartDiscoveryResult:
    model: ChartedModel
    val_rel_rmse: float
    omegas: list[float]
    certificates: list[SharpnessReport]
    log: list[str]
    fallback_used: bool = False


def matched_filter_frequency(y: np.ndarray, t: np.ndarray, k_min: int = 1) -> float:
    """Single-tone ML estimate: Hann-windowed FFT peak + golden-section."""
    yc = y - y.mean()
    w = np.hanning(len(yc))
    yw = yc * w
    F = np.abs(np.fft.rfft(yw))
    f = np.fft.rfftfreq(len(yc), d=t[1] - t[0])
    k = k_min + int(np.argmax(F[k_min:]))

    def power(om: float) -> float:
        return float(np.abs(np.sum(yw * np.exp(-1j * om * t))) ** 2)

    a, b = 2 * np.pi * f[max(k - 1, 1)], 2 * np.pi * f[min(k + 1, len(f) - 1)]
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(80):
        if power(c) > power(d):
            b, d = d, c
            c = b - gr * (b - a)
        else:
            a, c = c, d
            d = a + gr * (b - a)
    return 0.5 * (a + b)


def spectral_proposal(r: np.ndarray, t: np.ndarray, cfg: ChartSearchConfig):
    """Peak band of the residual spectrum -> (omega0, power fraction) or None."""
    rc = r - r.mean()
    w = np.hanning(len(rc))
    F = np.abs(np.fft.rfft(rc * w)) ** 2
    k_min = cfg.min_cycles
    if len(F) <= k_min + 2:
        return None
    k = k_min + int(np.argmax(F[k_min:]))
    band = slice(max(k - 2, 1), min(k + 3, len(F)))
    frac = float(F[band].sum() / F[1:].sum())
    if frac < cfg.propose_min_frac:
        return None
    return matched_filter_frequency(rc, t, k_min=k_min), frac


def _circle_product(t: np.ndarray, omegas: list[float]) -> Chart:
    x0 = float(0.5 * (t[0] + t[-1]))
    return ProductChart([CircleChart(om, x0=x0) for om in omegas])


def discover_charted_model(
    x: np.ndarray,
    y: np.ndarray,
    cfg: ChartSearchConfig | None = None,
) -> ChartDiscoveryResult:
    """Blind chart discovery on a single raw axis (densely sampled record)."""
    cfg = cfg or ChartSearchConfig()
    t = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if t.shape != y.shape:
        raise ValueError("x and y must be 1D arrays of equal length")
    log: list[str] = []
    certificates: list[SharpnessReport] = []
    _, va_m = comb_masks(len(t), cfg.cheap.comb_every, cfg.cheap.comb_offset)

    # -- identity baseline (and fallback guard) ----------------------------
    ident = IdentityChart.from_data(
        torch.as_tensor(t, dtype=torch.float64).unsqueeze(1)
    )
    seg_a, seg_b = cfg.baseline_segments
    val_a = fit_chart(t, y, ident, _with(cfg.cheap, segments=seg_a)).val_rel_rmse
    val_b = fit_chart(t, y, ident, _with(cfg.cheap, segments=seg_b)).val_rel_rmse
    log.append(
        f"identity baseline: val {val_a:.2e} ({seg_a} segs) -> {val_b:.2e} "
        f"({seg_b} segs)"
    )

    # -- additive discovery rounds -----------------------------------------
    resid = y - y.mean()
    omegas: list[float] = []
    for round_i in range(cfg.max_rounds):
        prop = spectral_proposal(resid, t, cfg)
        if prop is None:
            log.append(f"round {round_i + 1}: no spectral proposal; stop")
            break
        om0, frac = prop
        log.append(f"round {round_i + 1}: peak fraction {frac:.2f}, omega0 {om0:.6e}")
        rms_before = float(np.sqrt(np.mean(resid[va_m] ** 2)))

        cands = []
        for sub in cfg.subharmonics:
            chart = _circle_product(t, [om0 / sub])
            chart = gn_refine_params(
                t, resid, chart, ["0.omega"], cfg.cheap, iters=cfg.gn_iters
            )
            res = fit_chart(t, resid, chart, cfg.cheap)
            fv = _predict(res.charted_model, t)
            rms_after = float(np.sqrt(np.mean((resid - fv)[va_m] ** 2)))
            cands.append(
                {"sub": sub, "omega": chart.get_param("0.omega"),
                 "rms_after": rms_after, "fv": fv, "model": res.charted_model}
            )
            log.append(
                f"    candidate omega0/{sub}: residual rms "
                f"{rms_before:.2e} -> {rms_after:.2e}"
            )

        best_rms = min(c["rms_after"] for c in cands)
        survivors = [c for c in cands if c["rms_after"] <= cfg.prefilter_factor * best_rms]
        if cfg.use_sharpness and len(survivors) > 1:
            for c in survivors:
                chart = _circle_product(t, [c["omega"]])
                rep = key_sharpness(
                    t, resid, chart, "0.omega", cfg.cheap, cfg.sharpness
                )
                c["cert"] = rep
                log.append(f"    sharpness omega0/{c['sub']}: {rep.summary()}")
            keys = [c for c in survivors if c["cert"].is_key]
            if keys:
                pick = min(
                    keys,
                    key=lambda c: (c["cert"].delta_star or np.inf, -c["omega"]),
                )
            else:
                log.append("    no candidate certifies as a key; stop")
                break
        else:
            pick = min(survivors, key=lambda c: c["rms_after"])

        pick = _deck_quotient(t, resid, pick, va_m, cfg, log)

        reduction = rms_before / max(pick["rms_after"], 1e-300)
        if reduction > cfg.accept_min_improve:
            omegas.append(pick["omega"])
            resid = resid - pick["fv"]
            if "cert" in pick:
                certificates.append(pick["cert"])
            log.append(
                f"    ACCEPT circle {len(omegas)} (residual x{reduction:.0f}); "
                f"omega {pick['omega']:.6e}"
            )
        else:
            log.append(f"    REJECT (residual only x{reduction:.1f} smaller)")
            break

    # -- phase B: joint harmonic enrichment --------------------------------
    if omegas:
        chart = _circle_product(t, omegas)
        names = [f"{i}.omega" for i in range(len(omegas))]
        chart = gn_refine_params(t, y, chart, names, cfg.cheap, iters=cfg.gn_iters)
        omegas = [chart.get_param(n) for n in names]
        val_joint = fit_chart(t, y, chart, cfg.cheap).val_rel_rmse
        for om_base in list(omegas):
            for k in cfg.harmonics:
                trial = omegas + [k * om_base]
                val_t = fit_chart(t, y, _circle_product(t, trial), cfg.cheap).val_rel_rmse
                gain = val_joint / max(val_t, 1e-300)
                if gain > cfg.accept_min_improve:
                    omegas, val_joint = trial, val_t
                    log.append(
                        f"phase B: ACCEPT harmonic {k}x of {om_base:.6e} "
                        f"(joint val x{gain:.0f})"
                    )
                    break

    # -- final deep fit + fallback guard -----------------------------------
    fallback = False
    if omegas:
        final = fit_chart(t, y, _circle_product(t, omegas), cfg.deep)
        log.append(
            f"final joint deep fit ({len(omegas)} circle(s)): "
            f"val {final.val_rel_rmse:.2e}"
        )
        if final.val_rel_rmse > val_b:
            log.append("GUARD: chart model worse than identity baseline; reverting")
            omegas, fallback = [], True
            final = fit_chart(t, y, ident, _with(cfg.deep, segments=seg_b))
    else:
        final = fit_chart(t, y, ident, _with(cfg.deep, segments=seg_b))
        log.append(f"final identity deep fit: val {final.val_rel_rmse:.2e}")

    return ChartDiscoveryResult(
        model=final.charted_model,
        val_rel_rmse=final.val_rel_rmse,
        omegas=omegas,
        certificates=certificates,
        log=log,
        fallback_used=fallback,
    )


def deck_symmetry_error(cm: ChartedModel, k: int, n_grid: int = 512) -> float:
    """Rotation-symmetry defect of a single-circle fitted function.

    Evaluates the fitted model around the embedding circle at angles theta
    and theta + 2pi/k and returns RMS(f_shift - f) / RMS(f - mean f). A
    k-fold cover of a periodic signal fits to a function with this defect
    at the fit-error level; a primitive circle has defect O(1). Assumes the
    data wrapped the circle at least once (they did, or the circle would
    not have fit).
    """
    theta = torch.linspace(0.0, 2.0 * np.pi, n_grid + 1, dtype=torch.float64)[:-1]
    shift = theta + 2.0 * np.pi / k
    U0 = torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)
    U1 = torch.stack([torch.cos(shift), torch.sin(shift)], dim=1)
    with torch.no_grad():
        f0 = cm.model(U0).squeeze(1)
        f1 = cm.model(U1).squeeze(1)
    denom = torch.sqrt(torch.mean((f0 - f0.mean()) ** 2)).clamp_min(1e-300)
    return float(torch.sqrt(torch.mean((f1 - f0) ** 2)) / denom)


def _deck_quotient(t, resid, pick, va_m, cfg: ChartSearchConfig, log: list[str]):
    """Replace a k-fold-cover candidate by its primitive frequency.

    Iterates in case of nested covers (omega/6 -> omega/3 -> omega); each
    quotient step multiplies omega by k, refits at cheap capacity (with one
    GN polish), and refreshes the candidate's prediction and residual.
    """
    for _ in range(3):
        found = None
        for k in cfg.deck_divisors:
            sym = deck_symmetry_error(pick["model"], k)
            if sym < cfg.deck_sym_tol:
                found = (k, sym)
                break
        if found is None:
            return pick
        k, sym = found
        new_omega = k * pick["omega"]
        chart = _circle_product(t, [new_omega])
        chart = gn_refine_params(t, resid, chart, ["0.omega"], cfg.cheap, iters=1)
        res = fit_chart(t, resid, chart, cfg.cheap)
        fv = _predict(res.charted_model, t)
        rms_after = float(np.sqrt(np.mean((resid - fv)[va_m] ** 2)))
        log.append(
            f"    DECK QUOTIENT: {k}-fold cover detected (sym defect {sym:.1e}); "
            f"omega {pick['omega']:.6e} -> {chart.get_param('0.omega'):.6e} "
            f"(residual rms {rms_after:.2e})"
        )
        pick = {
            "sub": pick.get("sub"),
            "omega": chart.get_param("0.omega"),
            "rms_after": rms_after,
            "fv": fv,
            "model": res.charted_model,
        }
    return pick


def _with(cfg: FitConfig, **kw) -> FitConfig:
    return FitConfig(**{**cfg.__dict__, **kw})


def _predict(cm: ChartedModel, t: np.ndarray) -> np.ndarray:
    X = torch.as_tensor(t, dtype=torch.float64).unsqueeze(1)
    with torch.no_grad():
        return cm(X).squeeze(1).cpu().numpy()
