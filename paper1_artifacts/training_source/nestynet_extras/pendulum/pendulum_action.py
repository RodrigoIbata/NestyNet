# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Pendulum Action Formulas
========================

Analytic action J(E) and frequency Ω(E) for the simple pendulum.

For the pendulum H(q,p) = p²/2 + (1 - cos(q)), the action is:

    J(E) = (1/2π) ∮ p dq

For librations (E < 2), the orbit oscillates between turning points
q_± = ±arccos(1 - E), and:

    J(E) = (1/π) ∫_{-q_max}^{q_max} sqrt(2(E - V(q))) dq

For rotations (E > 2), the momentum never vanishes and:

    J(E) = (1/2π) ∫_0^{2π} sqrt(2(E - V(q))) dq

The frequency is Ω(E) = dE/dJ = (dJ/dE)^{-1}.

This module uses numerical quadrature for the first implementation.
Elliptic integral formulas can be added for higher accuracy if needed.
"""

import math
from typing import Union

import numpy as np
import torch
from scipy import integrate
from scipy import special as sp
from torch import Tensor


def _action_integrand(q: float, E: float) -> float:
    """Integrand for action integral: p(q) = sqrt(2(E - V(q)))."""
    V = 1.0 - np.cos(q)
    arg = 2.0 * (E - V)
    if arg < 0:
        return 0.0  # Should not happen if limits are correct
    return np.sqrt(arg)


def _action_libration(E: float) -> float:
    """Compute action for librating pendulum (E < 2).

    J = (1/π) ∫_{-q_max}^{q_max} sqrt(2(E - (1 - cos(q)))) dq
    """
    if E <= 0:
        return 0.0
    if E >= 2.0:
        raise ValueError(f"Libration requires E < 2, got E = {E}")

    # Turning point: V(q_max) = E => 1 - cos(q_max) = E => q_max = arccos(1 - E)
    q_max = np.arccos(1.0 - E)

    # Integrate from -q_max to q_max
    result, _ = integrate.quad(_action_integrand, -q_max, q_max, args=(E,))

    return result / np.pi


def _action_rotation(E: float) -> float:
    """Compute action for rotating pendulum (E > 2).

    J = (1/2π) ∫_0^{2π} sqrt(2(E - (1 - cos(q)))) dq
    """
    if E <= 2.0:
        raise ValueError(f"Rotation requires E > 2, got E = {E}")

    # Full period integral
    result, _ = integrate.quad(_action_integrand, 0, 2 * np.pi, args=(E,))

    return result / (2 * np.pi)


def pendulum_action_numpy(E: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Compute pendulum action J(E) via numerical quadrature (numpy).

    Parameters
    ----------
    E : float or ndarray
        Energy value(s). Must be positive.
        E < 2 for librations, E > 2 for rotations.
        E = 2 is the separatrix (action is undefined/discontinuous).

    Returns
    -------
    J : float or ndarray
        Action value(s).

    Notes
    -----
    The action is computed via numerical quadrature of the phase-space
    integral J = (1/2π) ∮ p dq.

    At the separatrix (E = 2), the period diverges and J has a
    discontinuity. Avoid E very close to 2.
    """
    scalar = np.isscalar(E)
    E = np.atleast_1d(E)

    J = np.zeros_like(E)
    for i, e in enumerate(E):
        if e <= 0:
            J[i] = 0.0
        elif e < 2.0:
            J[i] = _action_libration(e)
        elif e > 2.0:
            J[i] = _action_rotation(e)
        else:
            # E = 2 exactly: separatrix, action diverges
            J[i] = np.inf

    if scalar:
        return float(J[0])
    return J


def pendulum_action_elliptic_numpy(E: Union[float, np.ndarray], tiny: float = 1e-15) -> Union[float, np.ndarray]:
    """Compute pendulum action J(E) via elliptic integrals (machine precision).

    For the pendulum H(q,p) = p²/2 + (1 - cos(q)):

    Librations (0 < E < 2):
        m = E/2
        J(E) = (8/π) * [E(m) - (1-m)*K(m)]

    Rotations (E > 2):
        m = 2/E
        J(E) = (2/π) * sqrt(2E) * E(m)

    where K(m), E(m) are complete elliptic integrals of the first and second kind.

    Parameters
    ----------
    E : float or ndarray
        Energy value(s). Must be positive.
        E < 2 for librations, E > 2 for rotations.
    tiny : float, default 1e-15
        Small value to avoid division by zero.

    Returns
    -------
    J : float or ndarray
        Action value(s) with machine precision accuracy.

    Notes
    -----
    This uses scipy.special.ellipk and ellipe which provide ~15 digits of accuracy.
    Much more accurate than numerical quadrature for precision-critical applications.
    """
    scalar = np.isscalar(E)
    E_arr = np.atleast_1d(np.asarray(E, dtype=np.float64)).ravel()

    J = np.empty_like(E_arr)

    # Librations: E < 2
    lib_mask = E_arr < 2.0
    if np.any(lib_mask):
        E_lib = E_arr[lib_mask]
        # m = E/2, clamped to avoid m=1 singularity
        m = np.clip(E_lib / 2.0, 0.0, 1.0 - 1e-16)
        K = sp.ellipk(m)
        EE = sp.ellipe(m)
        J[lib_mask] = (8.0 / math.pi) * (EE - (1.0 - m) * K)

    # Rotations: E > 2
    rot_mask = E_arr >= 2.0
    if np.any(rot_mask):
        E_rot = np.maximum(E_arr[rot_mask], 2.0 + tiny)
        # m = 2/E
        m = np.clip(2.0 / E_rot, 0.0, 1.0)
        EE = sp.ellipe(m)
        J[rot_mask] = (2.0 / math.pi) * np.sqrt(2.0 * E_rot) * EE

    # Handle E <= 0
    J[E_arr <= 0] = 0.0

    if scalar:
        return float(J[0])
    return J.reshape(np.asarray(E).shape)


def pendulum_action_from_energy(
    E: Tensor,
    eps: float = 1e-15,
    use_elliptic: bool = True,
) -> Tensor:
    """Compute pendulum action J(E) for torch tensors.

    Parameters
    ----------
    E : Tensor
        Energy values with arbitrary shape.
    eps : float, default 1e-15
        Small value to clamp E away from the separatrix (E=2).
    use_elliptic : bool, default True
        If True, use elliptic integral formulas (machine precision).
        If False, use numerical quadrature (lower precision, ~1e-8).

    Returns
    -------
    J : Tensor
        Action values with same shape as E.

    Notes
    -----
    The elliptic integral formulas provide ~15 digits of accuracy,
    while numerical quadrature is limited to ~8-12 digits.
    """
    orig_shape = E.shape
    E_np = E.detach().cpu().to(torch.float64).numpy()

    # Clamp away from separatrix
    E_np = np.clip(E_np, eps, 2.0 - eps)

    if use_elliptic:
        J_np = pendulum_action_elliptic_numpy(E_np)
    else:
        J_np = pendulum_action_numpy(E_np)

    J = torch.from_numpy(J_np).to(device=E.device, dtype=E.dtype)
    return J.reshape(orig_shape)


def _dJdE_libration(E: float, dE: float = 1e-6) -> float:
    """Compute dJ/dE for librating pendulum numerically."""
    if E <= dE or E >= 2.0 - dE:
        return np.inf

    # Central difference
    J_plus = _action_libration(E + dE)
    J_minus = _action_libration(E - dE)

    return (J_plus - J_minus) / (2 * dE)


def _dJdE_rotation(E: float, dE: float = 1e-6) -> float:
    """Compute dJ/dE for rotating pendulum numerically."""
    if E <= 2.0 + dE:
        return np.inf

    # Central difference
    J_plus = _action_rotation(E + dE)
    J_minus = _action_rotation(E - dE)

    return (J_plus - J_minus) / (2 * dE)


def pendulum_dJdE_numpy(E: Union[float, np.ndarray], dE: float = 1e-6) -> Union[float, np.ndarray]:
    """Compute dJ/dE via finite differences.

    Parameters
    ----------
    E : float or ndarray
        Energy value(s).
    dE : float, default 1e-6
        Step size for finite difference.

    Returns
    -------
    dJdE : float or ndarray
        Derivative dJ/dE.
    """
    scalar = np.isscalar(E)
    E = np.atleast_1d(E)

    dJdE = np.zeros_like(E)
    for i, e in enumerate(E):
        if e <= 0:
            dJdE[i] = np.inf
        elif e < 2.0:
            dJdE[i] = _dJdE_libration(e, dE)
        elif e > 2.0:
            dJdE[i] = _dJdE_rotation(e, dE)
        else:
            dJdE[i] = np.inf

    if scalar:
        return float(dJdE[0])
    return dJdE


def pendulum_dJdE(
    E: Tensor,
    dE: float = 1e-6,
    eps: float = 1e-8,
) -> Tensor:
    """Compute dJ/dE for torch tensors.

    Parameters
    ----------
    E : Tensor
        Energy values.
    dE : float, default 1e-6
        Step size for finite difference.
    eps : float, default 1e-8
        Small value to clamp E away from singularities.

    Returns
    -------
    dJdE : Tensor
        Derivative values with same shape as E.
    """
    E_np = E.detach().cpu().numpy()
    E_np = np.clip(E_np, eps, 2.0 - eps)
    dJdE_np = pendulum_dJdE_numpy(E_np, dE)
    return torch.tensor(dJdE_np, dtype=E.dtype, device=E.device).reshape(E.shape)


def pendulum_frequency_numpy(E: Union[float, np.ndarray], dE: float = 1e-6) -> Union[float, np.ndarray]:
    """Compute pendulum frequency Ω(E) = dE/dJ = 1/(dJ/dE).

    Parameters
    ----------
    E : float or ndarray
        Energy value(s).
    dE : float, default 1e-6
        Step size for finite difference.

    Returns
    -------
    Omega : float or ndarray
        Frequency value(s).

    Notes
    -----
    The frequency is the inverse of the period derivative:
        Ω = 2π/T = dE/dJ

    At low energies (small amplitude oscillations), Ω ≈ 1.
    As E → 2 (separatrix), Ω → 0 (period diverges).
    """
    dJdE = pendulum_dJdE_numpy(E, dE)
    return 1.0 / dJdE


def pendulum_frequency_from_energy(
    E: Tensor,
    dE: float = 1e-6,
    eps: float = 1e-8,
) -> Tensor:
    """Compute pendulum frequency Ω(E) for torch tensors.

    Parameters
    ----------
    E : Tensor
        Energy values.
    dE : float, default 1e-6
        Step size for finite difference.
    eps : float, default 1e-8
        Small value to clamp E.

    Returns
    -------
    Omega : Tensor
        Frequency values with same shape as E.
    """
    E_np = E.detach().cpu().numpy()
    E_np = np.clip(E_np, eps, 2.0 - eps)
    Omega_np = pendulum_frequency_numpy(E_np, dE)
    return torch.tensor(Omega_np, dtype=E.dtype, device=E.device).reshape(E.shape)


# Alternative: Elliptic integral formulas (more accurate, can be added later)
# For librations:
#   J = (8/π) * sqrt(k) * (E(k) - (1-k)*K(k))  where k = E/2
#   Ω = π / (2*K(k))
# where K(k), E(k) are complete elliptic integrals of first and second kind.
