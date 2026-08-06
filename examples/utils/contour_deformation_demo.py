# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Demonstrate contour deformation effects for an integrand with one simple pole.

Checks:
1) Two upper-half paths (same homotopy class, no crossed singularity) give equal integrals.
2) Upper path minus lower path encloses the pole once clockwise, shifting by -2*pi*i.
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
    n = getenv_int("CONTOUR_DEFORM_DEMO_N", 8192)
    tol = getenv_float("CONTOUR_DEFORM_DEMO_TOL", 1e-8)

    if n < 16:
        raise SystemExit("CONTOUR_DEFORM_DEMO_N must be >= 16.")
    if n % 2 != 0:
        raise SystemExit("CONTOUR_DEFORM_DEMO_N must be even for Simpson quadrature.")

    z_start = -1.0 + 0.0j
    z_end = 1.0 + 0.0j
    pole = 0.0 + 0.2j
    f = lambda z: 1.0 / (z - pole)

    z_upper_a = lambda t: z_start + t * (z_end - z_start) + 1j * 0.60 * np.sin(np.pi * t)
    dz_upper_a = lambda t: (z_end - z_start) + 1j * 0.60 * np.pi * np.cos(np.pi * t)

    z_upper_b = lambda t: z_start + t * (z_end - z_start) + 1j * (
        0.45 * np.sin(np.pi * t) + 0.10 * np.sin(2.0 * np.pi * t)
    )
    dz_upper_b = lambda t: (z_end - z_start) + 1j * (
        0.45 * np.pi * np.cos(np.pi * t) + 0.20 * np.pi * np.cos(2.0 * np.pi * t)
    )

    z_lower = lambda t: z_start + t * (z_end - z_start) - 1j * 0.55 * np.sin(np.pi * t)
    dz_lower = lambda t: (z_end - z_start) - 1j * 0.55 * np.pi * np.cos(np.pi * t)

    i_upper_a = line_integral(f, z_upper_a, dz_upper_a, 0.0, 1.0, n)
    i_upper_b = line_integral(f, z_upper_b, dz_upper_b, 0.0, 1.0, n)
    i_lower = line_integral(f, z_lower, dz_lower, 0.0, 1.0, n)

    err_same_side = abs(i_upper_a - i_upper_b)
    expected_crossing_shift = -2.0j * np.pi
    err_crossing = abs((i_upper_a - i_lower) - expected_crossing_shift)

    print(f"same-side deformation max|err| = {err_same_side:.3e}")
    print(f"pole-enclosing shift max|err|  = {err_crossing:.3e}")
    print(f"tolerance                    = {tol:.1e}")

    if max(err_same_side, err_crossing) > tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
