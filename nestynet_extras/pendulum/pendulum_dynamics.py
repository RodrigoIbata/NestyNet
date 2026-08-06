# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Pendulum Dynamics
=================

Symplectic integration and phase-space utilities for the simple pendulum.

The dimensionless pendulum Hamiltonian is:

    H(q, p) = p²/2 + (1 - cos(q))

where:
- q is the angle from vertical (q=0 is down)
- p is the angular momentum
- Energy E ∈ [0, 2) for librations (oscillations)
- Energy E > 2 for rotations (full circles)
- Separatrix at E = 2

Hamilton's equations:
    dq/dt = p
    dp/dt = -sin(q)
"""

import math
from typing import List, Optional, Tuple

import torch
from torch import Tensor


def pendulum_energy(q: Tensor, p: Tensor) -> Tensor:
    """Compute pendulum energy.

    Parameters
    ----------
    q : Tensor
        Angle(s), shape (...,).
    p : Tensor
        Momentum(a), shape (...,).

    Returns
    -------
    E : Tensor
        Energy with shape (...,).
        E ∈ [0, 2) for librations, E > 2 for rotations.
    """
    return 0.5 * p**2 + (1.0 - torch.cos(q))


def pendulum_energy_from_xv(xv: Tensor) -> Tensor:
    """Compute energy from phase-space vector.

    Parameters
    ----------
    xv : Tensor
        Phase-space coordinates with shape (..., 2) = (q, p).

    Returns
    -------
    E : Tensor
        Energy with shape (..., 1).
    """
    q = xv[..., 0]
    p = xv[..., 1]
    return pendulum_energy(q, p).unsqueeze(-1)


def pendulum_integrate(
    q0: Tensor,
    p0: Tensor,
    t_span: Tuple[float, float],
    n_steps: int,
    *,
    return_times: bool = True,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Integrate pendulum using symplectic leapfrog (Störmer-Verlet).

    Parameters
    ----------
    q0 : Tensor
        Initial angle(s), shape (N,) or scalar.
    p0 : Tensor
        Initial momentum(a), shape (N,) or scalar.
    t_span : tuple
        (t_start, t_end) integration interval.
    n_steps : int
        Number of time steps.
    return_times : bool, default True
        If True, return the time array.

    Returns
    -------
    q_traj : Tensor
        Angle trajectory with shape (n_steps+1,) or (N, n_steps+1).
    p_traj : Tensor
        Momentum trajectory with shape (n_steps+1,) or (N, n_steps+1).
    t : Tensor, optional
        Time array with shape (n_steps+1,) if return_times=True.

    Notes
    -----
    The leapfrog integrator is symplectic and preserves the Hamiltonian
    structure, making it ideal for generating training data.
    """
    t0, t1 = t_span
    dt = (t1 - t0) / n_steps

    # Handle batched or scalar input
    q = q0.clone()
    p = p0.clone()
    is_batched = q.dim() > 0

    if is_batched:
        N = q.shape[0]
        q_traj = torch.zeros(N, n_steps + 1, dtype=q.dtype, device=q.device)
        p_traj = torch.zeros(N, n_steps + 1, dtype=p.dtype, device=p.device)
    else:
        q_traj = torch.zeros(n_steps + 1, dtype=q.dtype, device=q.device)
        p_traj = torch.zeros(n_steps + 1, dtype=p.dtype, device=p.device)

    # Store initial conditions
    if is_batched:
        q_traj[:, 0] = q
        p_traj[:, 0] = p
    else:
        q_traj[0] = q
        p_traj[0] = p

    # Leapfrog integration
    # Kick-Drift-Kick form (position Verlet)
    for i in range(n_steps):
        # Half kick
        p = p - 0.5 * dt * torch.sin(q)
        # Full drift
        q = q + dt * p
        # Half kick
        p = p - 0.5 * dt * torch.sin(q)

        if is_batched:
            q_traj[:, i + 1] = q
            p_traj[:, i + 1] = p
        else:
            q_traj[i + 1] = q
            p_traj[i + 1] = p

    if return_times:
        t = torch.linspace(t0, t1, n_steps + 1, dtype=q0.dtype, device=q0.device)
        return q_traj, p_traj, t
    else:
        return q_traj, p_traj, None


def harmonic_toy_action_angle(
    q: Tensor,
    p: Tensor,
    omega: float = 1.0,
) -> Tuple[Tensor, Tensor]:
    """Compute toy harmonic oscillator action-angle variables.

    For a harmonic oscillator H_toy = p²/2 + ω²q²/2, the action-angle
    variables are:

        J' = H_toy / ω = (p² + ω²q²) / (2ω)
        θ' = atan2(p, ωq)  wrapped to [0, 2π)

    Parameters
    ----------
    q : Tensor
        Position(s), shape (...,).
    p : Tensor
        Momentum(a), shape (...,).
    omega : float, default 1.0
        Harmonic oscillator frequency.

    Returns
    -------
    theta_prime : Tensor
        Toy angle(s) in [0, 2π), shape (...,).
    J_prime : Tensor
        Toy action(s), shape (...,).
    """
    # Energy in harmonic potential
    H_toy = 0.5 * p**2 + 0.5 * omega**2 * q**2

    # Action
    J_prime = H_toy / omega

    # Angle (atan2 gives [-π, π], shift to [0, 2π))
    theta_prime = torch.atan2(p, omega * q)
    theta_prime = torch.where(theta_prime < 0, theta_prime + 2 * math.pi, theta_prime)

    return theta_prime, J_prime


def harmonic_toy_from_xv(xv: Tensor, omega: float = 1.0) -> Tensor:
    """Compute toy action-angle from phase-space vector.

    Parameters
    ----------
    xv : Tensor
        Phase-space coordinates with shape (..., 2) = (q, p).
    omega : float, default 1.0
        Harmonic oscillator frequency.

    Returns
    -------
    toy_coords : Tensor
        Toy coordinates with shape (..., 2) = (θ', J').
    """
    q = xv[..., 0]
    p = xv[..., 1]
    theta_prime, J_prime = harmonic_toy_action_angle(q, p, omega)
    return torch.stack([theta_prime, J_prime], dim=-1)


def generate_pendulum_orbits(
    n_orbits: int,
    n_steps: int,
    E_range: Tuple[float, float] = (0.1, 1.8),
    t_span: Tuple[float, float] = (0.0, 50.0),
    omega_toy: float = 1.0,
    seed: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> Tuple[List[Tensor], List[Tensor], List[Tensor], List[Tensor]]:
    """Generate pendulum orbit data for training.

    Parameters
    ----------
    n_orbits : int
        Number of orbits to generate.
    n_steps : int
        Number of time steps per orbit.
    E_range : tuple, default (0.1, 1.8)
        (E_min, E_max) energy range for orbits.
        Keep E < 2 for librations (oscillations).
    t_span : tuple, default (0.0, 50.0)
        Time integration interval.
    omega_toy : float, default 1.0
        Toy harmonic oscillator frequency.
    seed : int, optional
        Random seed for reproducibility.
    dtype : torch.dtype, default torch.float64
        Data type.
    device : torch.device, optional
        Device for tensors.

    Returns
    -------
    xv_list : list of Tensor
        Phase-space trajectories, each (n_steps+1, 2).
    t_list : list of Tensor
        Time arrays, each (n_steps+1,).
    toy_list : list of Tensor
        Toy action-angle trajectories, each (n_steps+1, 2).
    E_list : list of Tensor
        True energies, each (n_steps+1,).

    Example
    -------
    >>> xv_list, t_list, toy_list, E_list = generate_pendulum_orbits(
    ...     n_orbits=10, n_steps=200, E_range=(0.2, 1.5)
    ... )
    >>> # xv_list[i] has shape (201, 2) for orbit i
    """
    if seed is not None:
        torch.manual_seed(seed)

    E_min, E_max = E_range
    xv_list = []
    t_list = []
    toy_list = []
    E_list = []

    for _ in range(n_orbits):
        # Sample energy uniformly
        E = E_min + (E_max - E_min) * torch.rand(1, dtype=dtype, device=device).item()

        # For libration (E < 2), start at q=0 with p = sqrt(2E)
        # This gives maximum momentum at the bottom of the swing
        q0 = torch.tensor(0.0, dtype=dtype, device=device)
        p0 = torch.tensor(math.sqrt(2 * E), dtype=dtype, device=device)

        # Integrate
        q_traj, p_traj, t = pendulum_integrate(q0, p0, t_span, n_steps, return_times=True)

        # Stack into phase-space vector
        xv = torch.stack([q_traj, p_traj], dim=-1)  # (n_steps+1, 2)

        # Compute toy action-angle
        toy = harmonic_toy_from_xv(xv, omega_toy)  # (n_steps+1, 2)

        # Compute true energy (should be constant along orbit)
        E_traj = pendulum_energy(q_traj, p_traj)  # (n_steps+1,)

        xv_list.append(xv)
        t_list.append(t)
        toy_list.append(toy)
        E_list.append(E_traj)

    return xv_list, t_list, toy_list, E_list
