# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Demonstrate winding-number effects on complex contour integrals.

For integrand 1/(z-a):
  integral dz/(z-a) = 2*pi*i*n
where n is the winding number of the contour around a.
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


def circular_path(center: complex, radius: float, winding: int):
    z_of_t = lambda t: center + radius * np.exp(1j * winding * t)
    dz_dt = lambda t: 1j * winding * radius * np.exp(1j * winding * t)
    return z_of_t, dz_dt


def main():
    n = getenv_int("WINDING_DEMO_N", 4096)
    tol = getenv_float("WINDING_DEMO_TOL", 1e-9)
    radius = getenv_float("WINDING_DEMO_RADIUS", 1.0)

    if n < 16:
        raise SystemExit("WINDING_DEMO_N must be >= 16.")
    if n % 2 != 0:
        raise SystemExit("WINDING_DEMO_N must be even for Simpson quadrature.")
    if radius <= 0.0:
        raise SystemExit("WINDING_DEMO_RADIUS must be > 0.")

    pole = 0.1 - 0.2j
    f = lambda z: 1.0 / (z - pole)

    cases = [
        ("outside, n=0", pole + (3.0 + 0.0j) * radius, 1, 0.0j),
        ("once ccw, n=1", pole, 1, 2.0j * np.pi),
        ("twice ccw, n=2", pole, 2, 4.0j * np.pi),
        ("once cw, n=-1", pole, -1, -2.0j * np.pi),
    ]

    max_err = 0.0
    for name, center, winding, expected in cases:
        z_of_t, dz_dt = circular_path(center, radius, winding)
        integral = line_integral(f, z_of_t, dz_dt, 0.0, 2.0 * np.pi, n)
        err = abs(integral - expected)
        max_err = max(max_err, err)
        print(f"{name:14s} max|err| = {err:.3e}")

    print(f"tolerance        = {tol:.1e}")
    if max_err > tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
