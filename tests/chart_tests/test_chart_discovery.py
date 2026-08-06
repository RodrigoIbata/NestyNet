# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Blind-discovery acceptance tests at reduced scale.

Contracts (the same ones validated at full scale in the NestyNet_Kepler
sandbox): an aperiodic control must yield NO charts; a periodic signal must
yield its circle with a sharply refined frequency and beat the plain
identity fit by a large factor; the returned model must never be worse than
the identity baseline; GN refinement must sharpen a frequency by orders of
magnitude; the key-sharpness certificate must separate a true key from a
wrong one.
"""

import numpy as np

from nestynet.charts import (
    ChartSearchConfig,
    CircleChart,
    FitConfig,
    SharpnessConfig,
    discover_charted_model,
    fit_chart,
    gn_refine_params,
    key_sharpness,
    rel_rmse,
)

N = 2400
T_SPAN = 60.0
OMEGA_TRUE = 2.0 * np.pi * 6.5 / T_SPAN  # 6.5 periods across the span


def _t():
    return np.linspace(0.0, T_SPAN, N)


def _periodic(t):
    # non-sinusoidal periodic signal (needs a function on the circle, not a tone)
    M = OMEGA_TRUE * t
    return np.exp(0.8 * np.sin(M)) + 0.3 * np.cos(2 * M + 0.4)


def _aperiodic(t):
    return 0.7 * np.exp(-(((t - 0.5 * T_SPAN) / (0.2 * T_SPAN)) ** 2)) + 0.01 * t


def _small_cfg():
    return ChartSearchConfig(
        cheap=FitConfig(segments=12, epochs=150),
        deep=FitConfig(segments=24, epochs=500),
        baseline_segments=(16, 32),
        max_rounds=2,
        sharpness=SharpnessConfig(deltas=(1e-3, 1e-2, 1e-1)),
    )


def test_control_finds_nothing():
    t = _t()
    res = discover_charted_model(t, _aperiodic(t), _small_cfg())
    assert res.omegas == []
    assert res.val_rel_rmse < 1e-3  # identity fit itself must be good


def test_periodic_finds_circle_and_beats_identity():
    t = _t()
    y = _periodic(t)
    cfg = _small_cfg()
    res = discover_charted_model(t, y, cfg)
    assert len(res.omegas) >= 1
    om = res.omegas[0]
    assert abs(om - OMEGA_TRUE) / OMEGA_TRUE < 1e-4
    # must decisively beat a plain identity fit of the same deep capacity
    import torch

    from nestynet.charts import IdentityChart

    ident = IdentityChart.from_data(
        torch.as_tensor(t, dtype=torch.float64).unsqueeze(1)
    )
    ident_val = fit_chart(t, y, ident, cfg.deep).val_rel_rmse
    assert res.val_rel_rmse < 0.1 * ident_val


def test_gn_refinement_sharpens_frequency():
    t = _t()
    y = _periodic(t)
    start = OMEGA_TRUE * (1.0 + 5e-4)
    chart = CircleChart(omega=start, x0=0.5 * T_SPAN)
    from nestynet.charts import ProductChart

    p = ProductChart([chart])
    p = gn_refine_params(t, y, p, ["0.omega"], FitConfig(segments=12, epochs=150),
                         iters=3)
    err = abs(p.get_param("0.omega") - OMEGA_TRUE) / OMEGA_TRUE
    assert err < 1e-6


def test_key_sharpness_separates_true_from_wrong():
    t = _t()
    y = _periodic(t)
    fit_cfg = FitConfig(segments=12, epochs=150)
    sh_cfg = SharpnessConfig(deltas=(1e-3, 1e-2, 1e-1))
    true_rep = key_sharpness(
        t, y, CircleChart(omega=OMEGA_TRUE, x0=0.5 * T_SPAN), "omega", fit_cfg, sh_cfg
    )
    wrong_rep = key_sharpness(
        t, y, CircleChart(omega=1.37 * OMEGA_TRUE, x0=0.5 * T_SPAN), "omega",
        fit_cfg, sh_cfg
    )
    assert true_rep.is_key
    assert true_rep.c_max > 30
    assert not wrong_rep.is_key


def test_charted_model_derivative_beats_finite_differences():
    t = _t()
    y = _periodic(t)
    res = discover_charted_model(t, y, _small_cfg())
    import torch

    X = torch.as_tensor(t, dtype=torch.float64).unsqueeze(1)
    with torch.no_grad():
        d1 = res.model.grad(X).squeeze(1).squeeze(1).cpu().numpy()
    M = OMEGA_TRUE * t
    d1_true = (
        0.8 * OMEGA_TRUE * np.cos(M) * np.exp(0.8 * np.sin(M))
        - 0.6 * OMEGA_TRUE * np.sin(2 * M + 0.4)
    )
    fd = np.gradient(y, t, edge_order=2)
    sl = slice(4, -4)
    assert rel_rmse(d1[sl], d1_true[sl]) < rel_rmse(fd[sl], d1_true[sl])
