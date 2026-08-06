# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Validate residue sums for a rational integrand with multiple poles.

For a closed contour C:
  integral_C f(z) dz = 2*pi*i * sum(residues inside C).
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
    n = getenv_int("MULTI_RESIDUE_DEMO_N", 4096)
    tol = getenv_float("MULTI_RESIDUE_DEMO_TOL", 1e-9)
    r_small = getenv_float("MULTI_RESIDUE_DEMO_SMALL_RADIUS", 1.0)
    r_large = getenv_float("MULTI_RESIDUE_DEMO_LARGE_RADIUS", 2.5)

    if n < 16:
        raise SystemExit("MULTI_RESIDUE_DEMO_N must be >= 16.")
    if n % 2 != 0:
        raise SystemExit("MULTI_RESIDUE_DEMO_N must be even for Simpson quadrature.")
    if r_small <= 0.0 or r_large <= 0.0:
        raise SystemExit("Contour radii must be > 0.")
    if r_large <= r_small:
        raise SystemExit("MULTI_RESIDUE_DEMO_LARGE_RADIUS must be larger than SMALL_RADIUS.")

    center = 0.0 + 0.0j
    poles = np.array([0.25 + 0.1j, -0.35 + 0.2j, 1.7 - 0.15j], dtype=np.complex128)
    residues = np.array([1.0 + 0.0j, -2.0 + 0.0j, 0.5 + 0.0j], dtype=np.complex128)

    def f(z):
        out = np.zeros_like(z, dtype=np.complex128)
        for pole, residue in zip(poles, residues):
            out = out + residue / (z - pole)
        return out

    def contour(radius: float):
        z_of_t = lambda t: center + radius * np.exp(1j * t)
        dz_dt = lambda t: 1j * radius * np.exp(1j * t)
        return z_of_t, dz_dt

    def expected_for_radius(radius: float) -> complex:
        inside = np.abs(poles - center) < radius
        return 2.0j * np.pi * residues[inside].sum()

    z_small, dz_small = contour(r_small)
    z_large, dz_large = contour(r_large)

    i_small = line_integral(f, z_small, dz_small, 0.0, 2.0 * np.pi, n)
    i_large = line_integral(f, z_large, dz_large, 0.0, 2.0 * np.pi, n)

    expected_small = expected_for_radius(r_small)
    expected_large = expected_for_radius(r_large)

    err_small = abs(i_small - expected_small)
    err_large = abs(i_large - expected_large)

    print(f"small contour max|err| = {err_small:.3e}")
    print(f"large contour max|err| = {err_large:.3e}")
    print(f"tolerance             = {tol:.1e}")

    if max(err_small, err_large) > tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
