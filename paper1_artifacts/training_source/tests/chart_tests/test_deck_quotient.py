# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""A k-fold-cover circle must be detected by its 2pi/k rotation symmetry
and quotiented to the primitive frequency."""

import numpy as np

from nestynet.charts import CircleChart, FitConfig, ProductChart, fit_chart
from nestynet.charts.search import deck_symmetry_error

N = 2400
T_SPAN = 60.0
OMEGA_TRUE = 2.0 * np.pi * 6.5 / T_SPAN


def _signal():
    t = np.linspace(0.0, T_SPAN, N)
    M = OMEGA_TRUE * t
    return t, np.exp(0.8 * np.sin(M)) + 0.3 * np.cos(2 * M + 0.4)


def _fit(t, y, omega):
    chart = ProductChart([CircleChart(omega=omega, x0=0.5 * T_SPAN)])
    return fit_chart(t, y, chart, FitConfig(segments=16, epochs=200)).charted_model


def test_double_cover_has_pi_symmetry_and_primitive_does_not():
    t, y = _signal()
    cover = _fit(t, y, OMEGA_TRUE / 2.0)
    prim = _fit(t, y, OMEGA_TRUE)
    assert deck_symmetry_error(cover, 2) < 0.05
    assert deck_symmetry_error(prim, 2) > 0.3


def test_quotient_recovers_primitive_frequency():
    from nestynet.charts import ChartSearchConfig
    from nestynet.charts.fitting import comb_masks
    from nestynet.charts.search import _deck_quotient, _predict

    t, y = _signal()
    resid = y - y.mean()
    cfg = ChartSearchConfig(cheap=FitConfig(segments=16, epochs=200))
    cover_model = _fit(t, resid, OMEGA_TRUE / 2.0)
    fv = _predict(cover_model, t)
    _, va_m = comb_masks(len(t))
    pick = {
        "sub": 2,
        "omega": OMEGA_TRUE / 2.0,
        "rms_after": float(np.sqrt(np.mean((resid - fv)[va_m] ** 2))),
        "fv": fv,
        "model": cover_model,
    }
    log = []
    out = _deck_quotient(t, resid, pick, va_m, cfg, log)
    assert abs(out["omega"] - OMEGA_TRUE) / OMEGA_TRUE < 1e-4
    assert any("DECK QUOTIENT" in line for line in log)
