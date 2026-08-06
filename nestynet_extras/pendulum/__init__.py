# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Pendulum Module
===============

1D simple pendulum for Hamilton-Jacobi from data demonstrations.

This provides a clean 1D test case for the HJ implicit differentiation
machinery, with analytic validation via elliptic integrals.

Modules
-------
pendulum_dynamics
    Symplectic integration and toy action-angle extraction.

pendulum_action
    Analytic action J(E) and frequency Omega(E) via quadrature.
"""

from .pendulum_action import (
    pendulum_action_elliptic_numpy,
    pendulum_action_from_energy,
    pendulum_dJdE,
    pendulum_frequency_from_energy,
)
from .pendulum_dynamics import (
    generate_pendulum_orbits,
    harmonic_toy_action_angle,
    harmonic_toy_from_xv,
    pendulum_energy,
    pendulum_energy_from_xv,
    pendulum_integrate,
)

__all__ = [
    "pendulum_energy",
    "pendulum_energy_from_xv",
    "pendulum_integrate",
    "harmonic_toy_action_angle",
    "harmonic_toy_from_xv",
    "generate_pendulum_orbits",
    "pendulum_action_from_energy",
    "pendulum_action_elliptic_numpy",
    "pendulum_frequency_from_energy",
    "pendulum_dJdE",
]
