# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Hamilton-Jacobi Dataset Classes
===============================

Datasets for H-J from data training. These take orbit data (x, v, t) and
produce training items for HJImplicitProvider and HJInvariantsImplicitProvider.

The classes are dimension-agnostic: they work for 1D systems (e.g., pendulum
with 2D phase space) up to 3D systems (6D phase space).

Classes
-------
PointwiseHJDataset
    Pointwise dataset for supervised invariant constraints.
    Each item is one phase-space point with toy coords and target labels.

OrbitPairDataset
    Pairwise dataset for action constancy constraints.
    Each item is a pair of points from the same orbit.

Example: 1D Pendulum
--------------------
>>> from nestynet_extras.pendulum import (
...     harmonic_toy_from_xv, pendulum_action_from_energy, pendulum_energy_from_xv
... )
>>> # xv_list: list of (N_i, 2) tensors with (q, p) per orbit
>>> dataset = PointwiseHJDataset(
...     xv_data=xv_list,
...     toy_map=harmonic_toy_from_xv,
...     target_func=lambda xv: pendulum_action_from_energy(pendulum_energy_from_xv(xv)),
... )

Example: 3D Galactic Dynamics
-----------------------------
>>> # xv_list: list of (N_i, 6) tensors with (x,y,z,vx,vy,vz) per orbit
>>> dataset = PointwiseHJDataset(
...     xv_data=xv_list,
...     toy_map=lambda xv: isochrone_toy_map(xv, M_toy, b_toy),
...     target_func=lambda xv: torch.cat([energy(xv), Lz(xv)], dim=-1),
...     filter_func=lambda xv: energy(xv)[:, 0] < 0,  # bound orbits only
... )
"""

from typing import Callable, List, Optional, Tuple, Union

import torch
from torch import Tensor
from torch.utils.data import Dataset


class PointwiseHJDataset(Dataset):
    """Dataset for pointwise H-J invariant constraints.

    Takes orbit data (phase-space samples) and produces training items with:
    - x: toy coordinates from toy_map
    - y: target labels from target_func

    This class is dimension-agnostic: it infers dimensions from the data.

    Parameters
    ----------
    xv_data : Tensor or list of Tensors
        Phase-space data with shape (..., D) where D is the phase-space dimension.
        Can be:
        - Single tensor of shape (N, D) for pooled samples
        - List of tensors, one per orbit, each (N_i, D)

    toy_map : callable
        Function that maps phase-space (B, D) -> toy coordinates (B, D_toy).
        Examples:
        - 1D: harmonic_toy_from_xv: (B, 2) -> (B, 2) returning (θ', J')
        - 3D: isochrone_map: (B, 6) -> (B, 6) returning (θ'_φ, θ'_z, θ'_r, J_φ, J_z, J_r)

    target_func : callable, optional
        Function that computes targets from phase-space (B, D) -> (B, D_target).
        Examples:
        - 1D pendulum: lambda xv: J_from_E(E_from_xv(xv)) returning (B, 1)
        - 3D: lambda xv: cat([E(xv), Lz(xv)], dim=-1) returning (B, 2)
        If None, must provide energy_func for backward compatibility.

    filter_func : callable, optional
        Function that returns a boolean mask (B,) for samples to keep.
        Example: lambda xv: E(xv)[:, 0] < 0 for bound orbits.
        If None and filter_unbound=True, uses E < 0 filter (requires energy_func).

    energy_func : callable, optional
        [Backward compatibility] Computes energy (B, D) -> (B, 1).
        Used if target_func is None to build [E, Lz] targets.

    lz_func : callable, optional
        [Backward compatibility] Computes Lz (B, D) -> (B, 1).
        If None, uses x*vy - y*vx (only for D=6).

    filter_unbound : bool, default False
        [Backward compatibility] If True and filter_func is None, filter E > 0.
        Note: default changed to False for dimension-agnostic behavior.

    device : torch.device, optional
        Device for output tensors.

    dtype : torch.dtype, optional
        Data type for output tensors. Default: torch.float64.

    Notes
    -----
    The dataset pools all orbit samples together. For orbit-aware training
    (action constancy), use OrbitPairDataset instead.
    """

    def __init__(
        self,
        xv_data: Union[Tensor, List[Tensor]],
        toy_map: Callable[[Tensor], Tensor],
        target_func: Optional[Callable[[Tensor], Tensor]] = None,
        filter_func: Optional[Callable[[Tensor], Tensor]] = None,
        # Backward compatibility parameters
        energy_func: Optional[Callable[[Tensor], Tensor]] = None,
        lz_func: Optional[Callable[[Tensor], Tensor]] = None,
        filter_unbound: bool = False,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()

        self.device = device
        self.dtype = dtype or torch.float64

        # Pool all data into a single tensor, inferring phase-space dimension
        if isinstance(xv_data, (list, tuple)):
            phase_dim = xv_data[0].shape[-1]
            xv_all = torch.cat([xv.reshape(-1, phase_dim) for xv in xv_data], dim=0)
        else:
            phase_dim = xv_data.shape[-1]
            xv_all = xv_data.reshape(-1, phase_dim)

        self.phase_dim = phase_dim

        if self.dtype is not None:
            xv_all = xv_all.to(dtype=self.dtype)

        # Compute targets
        with torch.no_grad():
            if target_func is not None:
                # New API: unified target function
                y_all = target_func(xv_all)
                if y_all.dim() == 1:
                    y_all = y_all.unsqueeze(-1)
            elif energy_func is not None:
                # Backward compatibility: build [E, Lz] targets
                E_true = energy_func(xv_all)
                if E_true.dim() == 1:
                    E_true = E_true.unsqueeze(-1)

                if lz_func is not None:
                    Lz_true = lz_func(xv_all)
                elif phase_dim == 6:
                    # Standard Lz = x*vy - y*vx for 3D
                    Lz_true = (xv_all[..., 0] * xv_all[..., 4] -
                               xv_all[..., 1] * xv_all[..., 3]).unsqueeze(-1)
                else:
                    raise ValueError(
                        "lz_func required for phase_dim != 6, or use target_func"
                    )

                if Lz_true.dim() == 1:
                    Lz_true = Lz_true.unsqueeze(-1)

                y_all = torch.cat([E_true, Lz_true], dim=-1)
            else:
                raise ValueError("Must provide either target_func or energy_func")

        # Apply filter
        with torch.no_grad():
            if filter_func is not None:
                # New API: custom filter function
                mask = filter_func(xv_all)
                xv_all = xv_all[mask]
                y_all = y_all[mask]
            elif filter_unbound and energy_func is not None:
                # Backward compatibility: filter E > 0
                E_for_filter = energy_func(xv_all)
                if E_for_filter.dim() == 2:
                    E_for_filter = E_for_filter[:, 0]
                mask = E_for_filter < 0
                xv_all = xv_all[mask]
                y_all = y_all[mask]

        # Compute toy coordinates
        with torch.no_grad():
            toy_coords = toy_map(xv_all)

        # Store processed data
        self.x_data = toy_coords
        self.y_data = y_all
        self.toy_dim = toy_coords.shape[-1]
        self.target_dim = y_all.shape[-1]

        if self.device is not None:
            self.x_data = self.x_data.to(device=self.device)
            self.y_data = self.y_data.to(device=self.device)

    def __len__(self) -> int:
        return self.x_data.shape[0]

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        """Return (x, y) for index idx.

        Returns
        -------
        x : Tensor
            Toy coordinates with shape (toy_dim,)
        y : Tensor
            Target labels with shape (target_dim,)
        """
        return self.x_data[idx], self.y_data[idx]

    @property
    def n_samples(self) -> int:
        """Total number of samples."""
        return len(self)

    def get_all_data(self) -> Tuple[Tensor, Tensor]:
        """Return all data as (x, y) tensors."""
        return self.x_data, self.y_data


class OrbitPairDataset(Dataset):
    """Dataset for pairwise action constancy constraints.

    Samples pairs of points from the same orbit for enforcing J(t_i) ≈ J(t_j).

    This class is dimension-agnostic: it infers toy_dim from the data.

    Parameters
    ----------
    toy_list : list of Tensors
        List of toy coordinates per orbit, each (N_i, toy_dim).

    t_list : list of Tensors
        List of time arrays per orbit, each (N_i,).

    n_pairs : int
        Number of pairs to generate per epoch.

    dt_min : float, default 0.0
        Minimum time separation |t_j - t_i| for pair selection.
        Use > 0 to avoid nearly-identical points.

    include_dt : bool, default False
        If True, append dt = t_j - t_i to x.
        Used for angle linearity constraints where dt is needed as input.

    n_angles : int, optional
        Number of angle components (for include_dt=True output dimension).
        If None, defaults to toy_dim // 2 (assuming half are angles, half are actions).

    device : torch.device, optional
        Device for output tensors.

    dtype : torch.dtype, optional
        Data type for output tensors.

    Notes
    -----
    Each __getitem__ call returns a random pair from a random orbit.
    The dataset length is n_pairs (configurable per epoch).

    Output formats (where D = toy_dim):
    - include_dt=False: x=(toy_i, toy_j) shape (2*D,), y=zeros(D,)
    - include_dt=True:  x=(toy_i, toy_j, dt) shape (2*D+1,), y=zeros(n_angles,)

    Example: 1D pendulum (toy_dim=2)
    - include_dt=False: x shape (4,), y shape (2,)
    - include_dt=True:  x shape (5,), y shape (1,)

    Example: 3D dynamics (toy_dim=6)
    - include_dt=False: x shape (12,), y shape (6,)
    - include_dt=True:  x shape (13,), y shape (3,)
    """

    def __init__(
        self,
        toy_list: List[Tensor],
        t_list: List[Tensor],
        n_pairs: int,
        dt_min: float = 0.0,
        include_dt: bool = False,
        n_angles: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()

        self.toy_list = toy_list
        self.t_list = t_list
        self.n_pairs = int(n_pairs)
        self.dt_min = float(dt_min)
        self.include_dt = include_dt
        self.device = device
        self.dtype = dtype
        self.n_orb = len(toy_list)

        # Infer toy dimension from data
        self.toy_dim = toy_list[0].shape[-1] if toy_list else 0

        # Number of angles (default: half of toy_dim)
        self.n_angles = n_angles if n_angles is not None else self.toy_dim // 2

        # Validate inputs
        if len(t_list) != self.n_orb:
            raise ValueError("toy_list and t_list must have same length")

    def __len__(self) -> int:
        return self.n_pairs

    def __getitem__(self, _: int) -> Tuple[Tensor, Tensor]:
        """Return a random pair from a random orbit.

        Returns
        -------
        x : Tensor
            If include_dt=False: [toy_i, toy_j] with shape (2*toy_dim,)
            If include_dt=True: [toy_i, toy_j, dt] with shape (2*toy_dim+1,)
        y : Tensor
            If include_dt=False: zeros with shape (toy_dim,) for action constancy
            If include_dt=True: zeros with shape (n_angles,) for angle linearity
        """
        # Pick random orbit
        o = torch.randint(0, self.n_orb, (1,)).item()
        toy = self.toy_list[o]
        t = self.t_list[o]
        n = toy.shape[0]

        # Pick first index
        i = torch.randint(0, n, (1,)).item()

        # Pick second index with dt constraint
        for _k in range(32):
            j = torch.randint(0, n, (1,)).item()
            if abs(float(t[j] - t[i])) >= self.dt_min:
                break

        # Build output
        if self.include_dt:
            # For angle linearity: x = (toy_i, toy_j, dt), y = zeros(n_angles)
            # Use reshape to preserve exact dtype/device without Python float conversion
            dt_tensor = (t[j] - t[i]).reshape(1).to(device=toy.device, dtype=toy.dtype)
            x = torch.cat([toy[i], toy[j], dt_tensor], dim=-1)
            y = torch.zeros(self.n_angles, device=toy.device, dtype=toy.dtype)
        else:
            # For action constancy: x = (toy_i, toy_j), y = zeros(toy_dim)
            x = torch.cat([toy[i], toy[j]], dim=-1)
            y = torch.zeros(self.toy_dim, device=toy.device, dtype=toy.dtype)

        if self.device is not None:
            x = x.to(device=self.device)
            y = y.to(device=self.device)

        if self.dtype is not None:
            x = x.to(dtype=self.dtype)
            y = y.to(dtype=self.dtype)

        return x, y

    @property
    def n_orbits(self) -> int:
        """Number of orbits in the dataset."""
        return self.n_orb


def create_hj_datasets_from_orbits(
    orbit_xv_list: List[Tensor],
    orbit_t_list: List[Tensor],
    toy_map: Callable[[Tensor], Tensor],
    target_func: Optional[Callable[[Tensor], Tensor]] = None,
    filter_func: Optional[Callable[[Tensor], Tensor]] = None,
    n_pairs: int = 10000,
    dt_min: float = 0.0,
    n_angles: Optional[int] = None,
    # Backward compatibility parameters
    energy_func: Optional[Callable[[Tensor], Tensor]] = None,
    lz_func: Optional[Callable[[Tensor], Tensor]] = None,
    filter_unbound: bool = False,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[PointwiseHJDataset, OrbitPairDataset]:
    """Create both pointwise and pairwise datasets from orbit data.

    This is a convenience function that creates both datasets from the same
    orbit data, ensuring consistent preprocessing.

    This function is dimension-agnostic and works for any phase-space dimension.

    Parameters
    ----------
    orbit_xv_list : list of Tensors
        List of phase-space data per orbit, each (N_i, D).

    orbit_t_list : list of Tensors
        List of time arrays per orbit, each (N_i,).

    toy_map : callable
        Maps phase-space (B, D) -> toy action-angles (B, D_toy).

    target_func : callable, optional
        Computes targets from phase-space (B, D) -> (B, D_target).
        If None, must provide energy_func for backward compatibility.

    filter_func : callable, optional
        Returns boolean mask (B,) for samples to keep.

    n_pairs : int, default 10000
        Number of pairs for OrbitPairDataset.

    dt_min : float, default 0.0
        Minimum time separation for pair selection.

    n_angles : int, optional
        Number of angle components for OrbitPairDataset.
        Default: toy_dim // 2.

    energy_func : callable, optional
        [Backward compatibility] Computes energy (B, D) -> (B, 1).

    lz_func : callable, optional
        [Backward compatibility] Computes Lz (B, D) -> (B, 1).

    filter_unbound : bool, default False
        [Backward compatibility] Filter E > 0 if True.

    device : torch.device, optional
        Device for output tensors.

    dtype : torch.dtype, optional
        Data type for output tensors.

    Returns
    -------
    pointwise_dataset : PointwiseHJDataset
        Dataset for supervised invariant constraints.

    pair_dataset : OrbitPairDataset
        Dataset for action constancy constraints.

    Example: 1D Pendulum
    --------------------
    >>> from nestynet_extras.pendulum import (
    ...     harmonic_toy_from_xv, pendulum_action_from_energy, pendulum_energy_from_xv
    ... )
    >>> pointwise, pairs = create_hj_datasets_from_orbits(
    ...     orbit_xv_list=xv_list,  # list of (N_i, 2) tensors
    ...     orbit_t_list=t_list,
    ...     toy_map=harmonic_toy_from_xv,
    ...     target_func=lambda xv: pendulum_action_from_energy(pendulum_energy_from_xv(xv)),
    ...     n_pairs=5000,
    ... )
    """
    dtype = dtype or torch.float64

    # Precompute toy coordinates for all orbits
    toy_list = []
    for xv in orbit_xv_list:
        xv = xv.to(dtype=dtype)
        with torch.no_grad():
            toy = toy_map(xv)
        toy_list.append(toy)

    # Create pointwise dataset
    pointwise = PointwiseHJDataset(
        xv_data=orbit_xv_list,
        toy_map=toy_map,
        target_func=target_func,
        filter_func=filter_func,
        energy_func=energy_func,
        lz_func=lz_func,
        filter_unbound=filter_unbound,
        device=device,
        dtype=dtype,
    )

    # Create pair dataset using precomputed toy coords
    pair = OrbitPairDataset(
        toy_list=toy_list,
        t_list=orbit_t_list,
        n_pairs=n_pairs,
        dt_min=dt_min,
        n_angles=n_angles,
        device=device,
        dtype=dtype,
    )

    return pointwise, pair
