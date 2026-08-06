# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Validate Cauchy's integral formula numerically on a circular contour.

Checks:
1) f(z) = exp(z)
2) f(z) = z^3 + 2z - 1

For both:
  integral f(z)/(z-z0) dz around a contour enclosing z0 equals 2*pi*i*f(z0).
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
    n = getenv_int("CAUCHY_FORMULA_DEMO_N", 4096)
    tol = getenv_float("CAUCHY_FORMULA_DEMO_TOL", 1e-9)
    radius = getenv_float("CAUCHY_FORMULA_DEMO_RADIUS", 0.85)

    if n < 16:
        raise SystemExit("CAUCHY_FORMULA_DEMO_N must be >= 16.")
    if n % 2 != 0:
        raise SystemExit("CAUCHY_FORMULA_DEMO_N must be even for Simpson quadrature.")
    if radius <= 0.0:
        raise SystemExit("CAUCHY_FORMULA_DEMO_RADIUS must be > 0.")

    center = 0.15 + 0.05j
    z0 = 0.2 - 0.1j
    if abs(z0 - center) >= radius:
        raise SystemExit("z0 must lie strictly inside the contour.")

    z_circle = lambda t: center + radius * np.exp(1j * t)
    dz_circle = lambda t: 1j * radius * np.exp(1j * t)

    cases = [
        ("exp(z)", lambda z: np.exp(z)),
        ("z^3 + 2z - 1", lambda z: z**3 + 2.0 * z - 1.0),
    ]

    max_err = 0.0
    for name, f in cases:
        integral = line_integral(lambda z, f=f: f(z) / (z - z0), z_circle, dz_circle, 0.0, 2.0 * np.pi, n)
        expected = 2.0j * np.pi * f(z0)
        err = abs(integral - expected)
        max_err = max(max_err, err)
        print(f"{name:16s} max|err| = {err:.3e}")

    print(f"tolerance           = {tol:.1e}")
    if max_err > tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
