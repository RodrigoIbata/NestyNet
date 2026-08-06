# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Demo support: exact synthetic two-body orbit and the finite-difference
acceleration baseline that the chart-discovery demos try to beat.

Units: AU and days, float64. The finite-difference baseline mirrors the
np.gradient-at-data-cadence approach a careful practitioner would use on
daily ephemerides (second-order stencils, edge-trimmed).
"""

from __future__ import annotations

import numpy as np

MU_SUN = 2.959122082855911e-4  # GM_sun in AU^3 / day^2


def solve_kepler(M: np.ndarray, e: float, tol: float = 1e-14, max_iter: int = 60) -> np.ndarray:
    """Solve M = E - e sin E by Newton iteration (vectorized)."""
    E = M + e * np.sin(M)
    for _ in range(max_iter):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E = E - dE
        if float(np.max(np.abs(dE))) < tol:
            break
    return E


def kepler_orbit(
    a: float = 2.7,
    e: float = 0.2,
    years: float = 30.0,
    cadence_days: float = 1.0,
    phase_frac: float = 0.13,
    mu: float = MU_SUN,
) -> dict:
    """Exact planar two-body orbit sampled at fixed cadence.

    Returns t plus exact x, y, vx, vy, ax, ay arrays and orbit metadata.
    """
    n = float(np.sqrt(mu / a**3))
    period = 2.0 * np.pi / n
    b = a * np.sqrt(1.0 - e * e)
    t = np.arange(0.0, years * 365.25, cadence_days, dtype=np.float64)
    M = n * t + 2.0 * np.pi * phase_frac
    E = solve_kepler(M, e)
    cosE, sinE = np.cos(E), np.sin(E)
    x = a * (cosE - e)
    y = b * sinE
    Edot = n / (1.0 - e * cosE)
    vx = -a * sinE * Edot
    vy = b * cosE * Edot
    r3 = np.power(x * x + y * y, 1.5)
    return {
        "t": t, "x": x, "y": y, "vx": vx, "vy": vy,
        "ax": -mu * x / r3, "ay": -mu * y / r3,
        "a": a, "e": e, "mu": mu, "period_days": period, "n": n,
        "n_periods": t[-1] / period,
    }


def fd_acceleration(v: np.ndarray, t: np.ndarray, edge_trim: int = 4):
    """Finite-difference baseline: np.gradient at data cadence, edge-trimmed."""
    acc = np.gradient(v, t, edge_order=2)
    sl = slice(edge_trim, len(t) - edge_trim)
    return acc, sl
