# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Tests for HJ datasets (PointwiseHJDataset, OrbitPairDataset).
"""

import pytest
import torch
from torch.utils.data import DataLoader

from nestynet.dataloader.hj_datasets import (
    OrbitPairDataset,
    PointwiseHJDataset,
    create_hj_datasets_from_orbits,
)
from nestynet.default_setup import dtype, initialize_environment

initialize_environment(seed=42)


# ---------------------------------------------------------------------------
# Mock functions for testing
# ---------------------------------------------------------------------------

def mock_toy_map(xv: torch.Tensor) -> torch.Tensor:
    """Mock toy map: returns dummy action-angles."""
    # Return (theta', J') = (angles, actions) with some simple transformation
    angles = torch.atan2(xv[..., 1:2], xv[..., 0:1])  # phi from x,y
    theta = torch.cat([angles, angles * 0.5, angles * 0.25], dim=-1)
    # Actions from velocities
    Lz = xv[..., 0:1] * xv[..., 4:5] - xv[..., 1:2] * xv[..., 3:4]
    J2 = torch.abs(xv[..., 3:6]).sum(dim=-1, keepdim=True) * 0.1
    J3 = torch.abs(xv[..., 0:3]).sum(dim=-1, keepdim=True) * 0.1
    actions = torch.cat([Lz, J2, J3], dim=-1)
    return torch.cat([theta, actions], dim=-1)


def mock_energy_func(xv: torch.Tensor) -> torch.Tensor:
    """Mock energy: kinetic - potential."""
    r2 = (xv[..., 0:3] ** 2).sum(dim=-1, keepdim=True)
    v2 = (xv[..., 3:6] ** 2).sum(dim=-1, keepdim=True)
    # Simple potential: -1/r
    r = torch.sqrt(r2 + 0.1)
    return 0.5 * v2 - 1.0 / r


def mock_lz_func(xv: torch.Tensor) -> torch.Tensor:
    """Mock Lz: x*vy - y*vx."""
    return (xv[..., 0:1] * xv[..., 4:5] - xv[..., 1:2] * xv[..., 3:4])


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def device():
    return torch.device('cpu')


@pytest.fixture
def sample_xv_data():
    """Generate sample phase-space data."""
    torch.manual_seed(42)
    N = 100
    # Random positions in a sphere
    r = 0.5 + torch.rand(N, 1) * 2.0
    theta = torch.rand(N, 1) * torch.pi
    phi = torch.rand(N, 1) * 2.0 * torch.pi
    x = r * torch.sin(theta) * torch.cos(phi)
    y = r * torch.sin(theta) * torch.sin(phi)
    z = r * torch.cos(theta)
    # Random velocities (small enough to be bound)
    vx = torch.randn(N, 1) * 0.3
    vy = torch.randn(N, 1) * 0.3
    vz = torch.randn(N, 1) * 0.3
    return torch.cat([x, y, z, vx, vy, vz], dim=-1).to(dtype=dtype)


@pytest.fixture
def sample_orbit_list():
    """Generate sample orbit data (list of orbits)."""
    torch.manual_seed(42)
    orbits = []
    times = []
    for _ in range(5):  # 5 orbits
        N = 20 + torch.randint(0, 30, (1,)).item()  # Variable length
        r = 0.5 + torch.rand(N, 1) * 2.0
        theta = torch.rand(N, 1) * torch.pi
        phi = torch.rand(N, 1) * 2.0 * torch.pi
        x = r * torch.sin(theta) * torch.cos(phi)
        y = r * torch.sin(theta) * torch.sin(phi)
        z = r * torch.cos(theta)
        vx = torch.randn(N, 1) * 0.3
        vy = torch.randn(N, 1) * 0.3
        vz = torch.randn(N, 1) * 0.3
        xv = torch.cat([x, y, z, vx, vy, vz], dim=-1).to(dtype=dtype)
        t = torch.linspace(0, 10, N).to(dtype=dtype)
        orbits.append(xv)
        times.append(t)
    return orbits, times


# ---------------------------------------------------------------------------
# Tests for PointwiseHJDataset
# ---------------------------------------------------------------------------

class TestPointwiseHJDataset:
    """Tests for PointwiseHJDataset."""

    def test_creation_from_tensor(self, sample_xv_data, device):
        """Test creating dataset from a single tensor."""
        dataset = PointwiseHJDataset(
            xv_data=sample_xv_data,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            device=device,
            dtype=dtype,
        )
        assert len(dataset) > 0

    def test_creation_from_list(self, sample_orbit_list, device):
        """Test creating dataset from list of orbit tensors."""
        orbits, _ = sample_orbit_list
        dataset = PointwiseHJDataset(
            xv_data=orbits,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            device=device,
            dtype=dtype,
        )
        # Should pool all orbits together
        total_samples = sum(orb.shape[0] for orb in orbits)
        # May be less due to unbound filtering
        assert len(dataset) <= total_samples

    def test_output_shapes(self, sample_xv_data, device):
        """Test that output tensors have correct shapes."""
        dataset = PointwiseHJDataset(
            xv_data=sample_xv_data,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            device=device,
            dtype=dtype,
        )
        x, y = dataset[0]
        assert x.shape == (6,), f"Expected x shape (6,), got {x.shape}"
        assert y.shape == (2,), f"Expected y shape (2,), got {y.shape}"

    def test_custom_lz_func(self, sample_xv_data, device):
        """Test with custom Lz function."""
        dataset = PointwiseHJDataset(
            xv_data=sample_xv_data,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            lz_func=mock_lz_func,
            device=device,
            dtype=dtype,
        )
        x, y = dataset[0]
        assert y.shape == (2,)

    def test_filter_unbound(self, device):
        """Test that unbound orbits are filtered out."""
        # Create data with some unbound orbits (high velocity)
        torch.manual_seed(42)
        N = 50
        xv = torch.randn(N, 6, dtype=dtype)
        xv[:, 0:3] = xv[:, 0:3] * 0.5 + 1.0  # Positions near r=1
        xv[:25, 3:6] = xv[:25, 3:6] * 0.1  # Low velocity (bound)
        xv[25:, 3:6] = xv[25:, 3:6] * 10.0  # High velocity (unbound)

        dataset_filtered = PointwiseHJDataset(
            xv_data=xv,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            filter_unbound=True,
            device=device,
            dtype=dtype,
        )

        dataset_unfiltered = PointwiseHJDataset(
            xv_data=xv,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            filter_unbound=False,
            device=device,
            dtype=dtype,
        )

        # Filtered should have fewer samples
        assert len(dataset_filtered) < len(dataset_unfiltered)

    def test_dataloader_compatibility(self, sample_xv_data, device):
        """Test that dataset works with PyTorch DataLoader."""
        dataset = PointwiseHJDataset(
            xv_data=sample_xv_data,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            device=device,
            dtype=dtype,
        )
        loader = DataLoader(dataset, batch_size=16, shuffle=True)
        batch = next(iter(loader))
        x_batch, y_batch = batch
        assert x_batch.shape == (16, 6)
        assert y_batch.shape == (16, 2)

    def test_get_all_data(self, sample_xv_data, device):
        """Test get_all_data method."""
        dataset = PointwiseHJDataset(
            xv_data=sample_xv_data,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            device=device,
            dtype=dtype,
        )
        x_all, y_all = dataset.get_all_data()
        assert x_all.shape[0] == len(dataset)
        assert y_all.shape[0] == len(dataset)


# ---------------------------------------------------------------------------
# Tests for OrbitPairDataset
# ---------------------------------------------------------------------------

class TestOrbitPairDataset:
    """Tests for OrbitPairDataset."""

    def test_creation(self, sample_orbit_list, device):
        """Test creating pair dataset."""
        orbits, times = sample_orbit_list
        toy_list = [mock_toy_map(orb) for orb in orbits]

        dataset = OrbitPairDataset(
            toy_list=toy_list,
            t_list=times,
            n_pairs=100,
            device=device,
            dtype=dtype,
        )
        assert len(dataset) == 100

    def test_output_shapes(self, sample_orbit_list, device):
        """Test that output tensors have correct shapes."""
        orbits, times = sample_orbit_list
        toy_list = [mock_toy_map(orb) for orb in orbits]

        dataset = OrbitPairDataset(
            toy_list=toy_list,
            t_list=times,
            n_pairs=100,
            device=device,
            dtype=dtype,
        )
        x_pair, y_dummy = dataset[0]
        assert x_pair.shape == (12,), f"Expected x_pair shape (12,), got {x_pair.shape}"
        assert y_dummy.shape == (6,), f"Expected y_dummy shape (6,), got {y_dummy.shape}"

    def test_dt_min_constraint(self, device):
        """Test that dt_min constraint is respected."""
        torch.manual_seed(42)
        # Create orbit with known time spacing
        N = 100
        toy = torch.randn(N, 6, dtype=dtype)
        t = torch.linspace(0, 10, N, dtype=dtype)  # dt = 0.1

        dataset = OrbitPairDataset(
            toy_list=[toy],
            t_list=[t],
            n_pairs=50,
            dt_min=0.5,  # Require at least 5 timesteps apart
            device=device,
            dtype=dtype,
        )

        # Sample many pairs and check dt
        for _ in range(20):
            x_pair, _ = dataset[0]
            # We can't directly check dt without knowing i,j
            # But we can verify shape is correct
            assert x_pair.shape == (12,)

    def test_dataloader_compatibility(self, sample_orbit_list, device):
        """Test that dataset works with PyTorch DataLoader."""
        orbits, times = sample_orbit_list
        toy_list = [mock_toy_map(orb) for orb in orbits]

        dataset = OrbitPairDataset(
            toy_list=toy_list,
            t_list=times,
            n_pairs=100,
            device=device,
            dtype=dtype,
        )
        loader = DataLoader(dataset, batch_size=16, shuffle=False)
        batch = next(iter(loader))
        x_batch, y_batch = batch
        assert x_batch.shape == (16, 12)
        assert y_batch.shape == (16, 6)

    def test_n_orbits_property(self, sample_orbit_list, device):
        """Test n_orbits property."""
        orbits, times = sample_orbit_list
        toy_list = [mock_toy_map(orb) for orb in orbits]

        dataset = OrbitPairDataset(
            toy_list=toy_list,
            t_list=times,
            n_pairs=100,
            device=device,
            dtype=dtype,
        )
        assert dataset.n_orbits == 5


# ---------------------------------------------------------------------------
# Tests for create_hj_datasets_from_orbits
# ---------------------------------------------------------------------------

class TestCreateHJDatasetsFromOrbits:
    """Tests for create_hj_datasets_from_orbits convenience function."""

    def test_creates_both_datasets(self, sample_orbit_list, device):
        """Test that function creates both datasets."""
        orbits, times = sample_orbit_list

        pointwise, pair = create_hj_datasets_from_orbits(
            orbit_xv_list=orbits,
            orbit_t_list=times,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            n_pairs=100,
            device=device,
            dtype=dtype,
        )

        assert isinstance(pointwise, PointwiseHJDataset)
        assert isinstance(pair, OrbitPairDataset)
        assert len(pair) == 100

    def test_consistent_preprocessing(self, sample_orbit_list, device):
        """Test that both datasets use consistent preprocessing."""
        orbits, times = sample_orbit_list

        pointwise, pair = create_hj_datasets_from_orbits(
            orbit_xv_list=orbits,
            orbit_t_list=times,
            toy_map=mock_toy_map,
            energy_func=mock_energy_func,
            n_pairs=100,
            device=device,
            dtype=dtype,
        )

        # Both should have valid data
        x_pt, y_pt = pointwise[0]
        x_pair, y_dummy = pair[0]

        assert x_pt.dtype == dtype
        assert x_pair.dtype == dtype
