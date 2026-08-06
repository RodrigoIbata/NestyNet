# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""The key-sharpness certificate for chart selection.

Principle (R. Ibata, 2026-08): the right transformation acts as a key in a
flexible lock. Variations around a WRONG key are roughly equally wrong;
variations around a RIGHT key are not. Formally, the PROFILED validation
loss L(theta*(1+delta)) -- the network refits at each perturbation, so the
lock flexes -- is flat at all scales for a non-key parameter and develops a
well for a key. This is Deutsch's hard-to-vary criterion applied to
coordinates, and stiff-vs-sloppy identifiability in the Transtrum sense.

Measured facts driving the design (NestyNet_Kepler rung 2c):
- the well WIDTH self-calibrates to the loss floor, so delta must be scanned
  over decades, not probed at one scale;
- the contrast plateau C_max ~ L(plateau)/L(0) measures the FRACTION of the
  signal the key unlocks (a key can be real while only opening part of the
  lock, e.g. one frequency of a torus);
- the opening scale delta* is the identifiability scale; among commensurate
  keys (a subharmonic tower) the PRIMITIVE key has the smallest delta*.

Certificate per (chart, parameter): (C_max, delta*, is_key).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .chart import Chart
from .fitting import FitConfig, fit_chart


@dataclass
class SharpnessConfig:
    deltas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)
    key_contrast: float = 3.0     # C above this at some delta << 1 -> key
    two_sided: bool = True


@dataclass
class SharpnessReport:
    param: str
    floor: float
    contrasts: dict = field(default_factory=dict)  # delta -> C(delta)
    c_max: float = 1.0
    delta_star: float | None = None
    is_key: bool = False

    def summary(self) -> str:
        ds = "none" if self.delta_star is None else f"{self.delta_star:.0e}"
        return (
            f"{self.param}: floor {self.floor:.2e}  C_max {self.c_max:.1f}  "
            f"delta* {ds}  {'KEY' if self.is_key else 'not a key'}"
        )


def key_sharpness(
    X_raw: np.ndarray,
    y: np.ndarray,
    chart: Chart,
    param: str,
    fit_cfg: FitConfig,
    cfg: SharpnessConfig | None = None,
) -> SharpnessReport:
    """Profile the validation well of one chart parameter by refitting."""
    cfg = cfg or SharpnessConfig()
    theta0 = chart.get_param(param)
    floor = fit_chart(X_raw, y, chart, fit_cfg).val_rel_rmse

    rep = SharpnessReport(param=param, floor=floor)
    for d in cfg.deltas:
        vals = []
        signs = (+1.0, -1.0) if cfg.two_sided else (+1.0,)
        for s in signs:
            pert = copy.deepcopy(chart)
            pert.set_param(param, theta0 * (1.0 + s * d))
            vals.append(fit_chart(X_raw, y, pert, fit_cfg).val_rel_rmse)
        C = float(np.mean(vals) / max(floor, 1e-300))
        rep.contrasts[d] = C
        if rep.delta_star is None and C > cfg.key_contrast:
            rep.delta_star = d
        rep.c_max = max(rep.c_max, C)
    rep.is_key = rep.c_max > cfg.key_contrast
    return rep
