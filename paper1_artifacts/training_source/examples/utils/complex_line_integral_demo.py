# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Validate numerical line integrals in the complex plane.

Checks:
1) Path-independence for an entire integrand on open curves:
   integral 2z dz from z0 to z1 equals z1^2 - z0^2.
2) Residue theorem on a closed contour:
   integral dz/z around the origin equals 2*pi*i.
3) Pole outside a closed contour:
   integral dz/(z-z_outside) equals 0.
"""

import os

import numpy as np


def getenv_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def getenv_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def simpson_complex(values: np.ndarray, a: float, b: float) -> complex:
    n = values.size - 1
    if n % 2 != 0:
        raise ValueError("Composite Simpson's rule requires an even number of subintervals.")
    h = (b - a) / n
    odd_sum = values[1:-1:2].sum()
    even_sum = values[2:-1:2].sum()
    return complex((h / 3.0) * (values[0] + values[-1] + 4.0 * odd_sum + 2.0 * even_sum))


def line_integral(f, z_of_t, dz_dt, t0: float, t1: float, n: int) -> complex:
    t = np.linspace(t0, t1, n + 1, dtype=np.float64)
    z = z_of_t(t)
    integrand = f(z) * dz_dt(t)
    return simpson_complex(integrand, t0, t1)


def main():
    n = getenv_int("COMPLEX_LINE_DEMO_N", 4096)
    tol = getenv_float("COMPLEX_LINE_DEMO_TOL", 1e-9)
    radius = getenv_float("COMPLEX_LINE_DEMO_RADIUS", 1.0)
    bend = getenv_float("COMPLEX_LINE_DEMO_BEND", 0.35)

    if n < 16:
        raise SystemExit("COMPLEX_LINE_DEMO_N must be >= 16.")
    if n % 2 != 0:
        raise SystemExit("COMPLEX_LINE_DEMO_N must be even for Simpson quadrature.")
    if radius <= 0.0:
        raise SystemExit("COMPLEX_LINE_DEMO_RADIUS must be > 0.")

    # Open-path test on an entire function.
    z0 = -0.8 + 0.3j
    z1 = 1.1 - 0.4j
    f_entire = lambda z: 2.0 * z

    z_straight = lambda t: z0 + t * (z1 - z0)
    dz_straight = lambda t: np.full_like(t, z1 - z0, dtype=np.complex128)

    z_curved = lambda t: z0 + t * (z1 - z0) + 1j * bend * np.sin(np.pi * t)
    dz_curved = lambda t: (z1 - z0) + 1j * bend * np.pi * np.cos(np.pi * t)

    i_straight = line_integral(f_entire, z_straight, dz_straight, 0.0, 1.0, n)
    i_curved = line_integral(f_entire, z_curved, dz_curved, 0.0, 1.0, n)
    expected_open = z1**2 - z0**2

    err_straight = abs(i_straight - expected_open)
    err_curved = abs(i_curved - expected_open)
    err_path_match = abs(i_straight - i_curved)

    # Closed contour around the origin.
    z_circle = lambda t: radius * np.exp(1j * t)
    dz_circle = lambda t: 1j * radius * np.exp(1j * t)

    i_residue = line_integral(lambda z: 1.0 / z, z_circle, dz_circle, 0.0, 2.0 * np.pi, n)
    expected_residue = 2.0j * np.pi
    err_residue = abs(i_residue - expected_residue)

    z_outside = (3.0 + 0.25j) * radius
    i_outside = line_integral(
        lambda z: 1.0 / (z - z_outside),
        z_circle,
        dz_circle,
        0.0,
        2.0 * np.pi,
        n,
    )
    err_outside = abs(i_outside)

    print(f"open(straight) max|err| = {err_straight:.3e}")
    print(f"open(curved) max|err|   = {err_curved:.3e}")
    print(f"path-match max|err|     = {err_path_match:.3e}")
    print(f"closed(1/z) max|err|    = {err_residue:.3e}")
    print(f"closed(outside pole)    = {err_outside:.3e}")
    print(f"tolerance               = {tol:.1e}")

    if max(err_straight, err_curved, err_path_match, err_residue, err_outside) > tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
