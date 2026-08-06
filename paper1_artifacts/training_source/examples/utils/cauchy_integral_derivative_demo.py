# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Validate Cauchy's derivative integral formulas numerically.

Checks for analytic f:
1) integral f(z)/(z-z0)^2 dz = 2*pi*i*f'(z0)
2) integral f(z)/(z-z0)^3 dz = (2*pi*i/2!)*f''(z0)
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
    n = getenv_int("CAUCHY_DERIVATIVE_DEMO_N", 4096)
    tol = getenv_float("CAUCHY_DERIVATIVE_DEMO_TOL", 1e-9)
    radius = getenv_float("CAUCHY_DERIVATIVE_DEMO_RADIUS", 0.9)

    if n < 16:
        raise SystemExit("CAUCHY_DERIVATIVE_DEMO_N must be >= 16.")
    if n % 2 != 0:
        raise SystemExit("CAUCHY_DERIVATIVE_DEMO_N must be even for Simpson quadrature.")
    if radius <= 0.0:
        raise SystemExit("CAUCHY_DERIVATIVE_DEMO_RADIUS must be > 0.")

    center = -0.1 + 0.2j
    z0 = 0.25 + 0.05j
    if abs(z0 - center) >= radius:
        raise SystemExit("z0 must lie strictly inside the contour.")

    z_circle = lambda t: center + radius * np.exp(1j * t)
    dz_circle = lambda t: 1j * radius * np.exp(1j * t)

    def f(z):
        return np.exp(z) + z**4 - 0.5j * z

    def f_prime(z):
        return np.exp(z) + 4.0 * z**3 - 0.5j

    def f_second(z):
        return np.exp(z) + 12.0 * z**2

    i_first = line_integral(lambda z: f(z) / (z - z0) ** 2, z_circle, dz_circle, 0.0, 2.0 * np.pi, n)
    i_second = line_integral(lambda z: f(z) / (z - z0) ** 3, z_circle, dz_circle, 0.0, 2.0 * np.pi, n)

    expected_first = 2.0j * np.pi * f_prime(z0)
    expected_second = (1.0j * np.pi) * f_second(z0)

    err_first = abs(i_first - expected_first)
    err_second = abs(i_second - expected_second)

    print(f"first-derivative  max|err| = {err_first:.3e}")
    print(f"second-derivative max|err| = {err_second:.3e}")
    print(f"tolerance                 = {tol:.1e}")

    if max(err_first, err_second) > tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
