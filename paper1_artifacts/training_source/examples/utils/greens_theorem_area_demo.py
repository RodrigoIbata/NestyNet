# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Compute enclosed area from contour integrals (Green's theorem / complex form).

Formula:
  Area = (1 / (2i)) * integral conj(z) dz

Checks:
1) Circle area pi*R^2
2) Ellipse area pi*a*b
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


def area_from_contour(z_of_t, dz_dt, n: int) -> float:
    integral = line_integral(lambda z: np.conjugate(z), z_of_t, dz_dt, 0.0, 2.0 * np.pi, n)
    return float((integral / (2.0j)).real)


def main():
    n = getenv_int("GREENS_AREA_DEMO_N", 4096)
    tol = getenv_float("GREENS_AREA_DEMO_TOL", 1e-9)
    radius = getenv_float("GREENS_AREA_DEMO_RADIUS", 1.2)
    a = getenv_float("GREENS_AREA_DEMO_A", 1.7)
    b = getenv_float("GREENS_AREA_DEMO_B", 0.8)

    if n < 16:
        raise SystemExit("GREENS_AREA_DEMO_N must be >= 16.")
    if n % 2 != 0:
        raise SystemExit("GREENS_AREA_DEMO_N must be even for Simpson quadrature.")
    if radius <= 0.0 or a <= 0.0 or b <= 0.0:
        raise SystemExit("R, a, and b must be > 0.")

    z_circle = lambda t: radius * np.exp(1j * t)
    dz_circle = lambda t: 1j * radius * np.exp(1j * t)
    area_circle = area_from_contour(z_circle, dz_circle, n)
    area_circle_expected = np.pi * radius**2
    err_circle = abs(area_circle - area_circle_expected)

    z_ellipse = lambda t: a * np.cos(t) + 1j * b * np.sin(t)
    dz_ellipse = lambda t: -a * np.sin(t) + 1j * b * np.cos(t)
    area_ellipse = area_from_contour(z_ellipse, dz_ellipse, n)
    area_ellipse_expected = np.pi * a * b
    err_ellipse = abs(area_ellipse - area_ellipse_expected)

    print(f"circle area  max|err| = {err_circle:.3e}")
    print(f"ellipse area max|err| = {err_ellipse:.3e}")
    print(f"tolerance            = {tol:.1e}")

    if max(err_circle, err_ellipse) > tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
