# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

#!/usr/bin/env python3
"""
Integration tests for MaskedProviderAdaptor with full LM optimization pipeline.

Tests that:
1. Frozen parameters don't change during optimization
2. Free parameters converge correctly
3. The optimization works with various mask configurations
"""

import pytest
import torch

import nestynet
from nestynet.adaptors import (
    MaskedProviderAdaptor,
    SegmentedAdaptor,
    freeze_parameters,
    freeze_segments,
    freeze_types,
)
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

# Integration tests for MaskedProviderAdaptor with full LM optimization pipeline.
# The param_refresh mechanism now properly respects frozen parameters via
# _refresh_params_masked() which is detected by _refresh_NestyNet_params().


@pytest.fixture(scope="module")
def setup():
    """Initialize environment and create test fixtures."""
    initialize_environment(42)
    dtype = torch.float64
    device = torch.device('cpu')

    return {
        'dtype': dtype,
        'device': device,
    }


def generate_test_function(x: torch.Tensor) -> torch.Tensor:
    """Generate a simple test function: y = sin(x0) + x1^2"""
    return torch.sin(x[:, 0:1]) + x[:, 1:2] ** 2


def create_training_data(n_samples: int, Nx: int, Nout: int, dtype, device):
    """Create synthetic training data."""
    x = torch.randn(n_samples, Nx, dtype=dtype, device=device)
    y = generate_test_function(x)
    return x, y


class TestFrozenParametersUnchanged:
    """Test that frozen parameters remain unchanged during optimization."""

    def test_freeze_half_params(self, setup):
        """Test that first half of params stay frozen."""
        dtype, device = setup['dtype'], setup['device']

        # Create model
        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=1,
            Nx_size=2,
            num_segments=4,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )

        adaptor = SegmentedAdaptor(model)
        n_params = adaptor.num_parameters()

        # Freeze first half
        freeze_idx = torch.arange(n_params // 2, device=device)
        masked = freeze_parameters(adaptor, freeze_idx)

        # Get frozen param values before training
        # theta_fixed is stored in TSOP order (same as model.parameters())
        # fixed_idx indexes into this TSOP-ordered vector
        masked.sync_theta_fixed()
        frozen_before = masked.theta_fixed[masked.fixed_idx].clone()

        # Create data
        x, y = create_training_data(100, 2, 1, dtype, device)
        dataset = PhysDataset(X_data=x, y_data=y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=50)

        # Create residuals and optimizer
        residuals = ResidualsModule([masked], dataloader=loader, device=device)
        cfg = LMConfig(LM_strategy='direct_solve', max_iter=5, verbose=False)
        opt = Predictive_LM_Optimizer(model.parameters(), [lambda opt: residuals], cfg=cfg)

        # Train for a few steps
        for _ in range(5):
            opt.step()
            if opt.state.get('halt'):
                break

        # Check frozen params haven't changed
        # Compare in TSOP order (same order as theta_fixed and fixed_idx)
        final_params_tsop = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        frozen_after = final_params_tsop[masked.fixed_idx]

        assert torch.allclose(frozen_before, frozen_after, atol=1e-10), \
            f"Frozen params changed! Max diff: {(frozen_before - frozen_after).abs().max()}"

    def test_freeze_segments(self, setup):
        """Test that frozen segments remain unchanged."""
        dtype, device = setup['dtype'], setup['device']

        # Create model with more segments
        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=1,
            Nx_size=2,
            num_segments=8,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )

        adaptor = SegmentedAdaptor(model)

        # Freeze segments 0-3
        masked = freeze_segments(adaptor, range(4))

        # Get frozen param values before training
        # theta_fixed is stored in TSOP order (same as model.parameters())
        # fixed_idx indexes into this TSOP-ordered vector
        masked.sync_theta_fixed()
        frozen_before = masked.theta_fixed[masked.fixed_idx].clone()

        # Create data
        x, y = create_training_data(100, 2, 1, dtype, device)
        dataset = PhysDataset(X_data=x, y_data=y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=50)

        # Create residuals and optimizer
        residuals = ResidualsModule([masked], dataloader=loader, device=device)
        cfg = LMConfig(LM_strategy='direct_solve', max_iter=5, verbose=False)
        opt = Predictive_LM_Optimizer(model.parameters(), [lambda opt: residuals], cfg=cfg)

        # Train
        for _ in range(5):
            opt.step()
            if opt.state.get('halt'):
                break

        # Check frozen params haven't changed
        # Compare in TSOP order (same order as theta_fixed and fixed_idx)
        final_params_tsop = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        frozen_after = final_params_tsop[masked.fixed_idx]

        assert torch.allclose(frozen_before, frozen_after, atol=1e-10), \
            f"Frozen segment params changed! Max diff: {(frozen_before - frozen_after).abs().max()}"


class TestFreeParametersConverge:
    """Test that free parameters converge correctly."""

    def test_convergence_with_mask(self, setup):
        """Test that optimization converges with masked params."""
        dtype, device = setup['dtype'], setup['device']

        # Create model
        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=1,
            Nx_size=2,
            num_segments=8,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )

        adaptor = SegmentedAdaptor(model)
        n_params = adaptor.num_parameters()

        # Freeze last quarter (optimize first 3/4)
        freeze_idx = torch.arange(3 * n_params // 4, n_params, device=device)
        masked = freeze_parameters(adaptor, freeze_idx)

        # Create data
        x, y = create_training_data(200, 2, 1, dtype, device)
        dataset = PhysDataset(X_data=x, y_data=y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=100)

        # Create residuals and optimizer
        residuals = ResidualsModule([masked], dataloader=loader, device=device)
        cfg = LMConfig(LM_strategy='direct_solve', max_iter=20, verbose=False)
        opt = Predictive_LM_Optimizer(model.parameters(), [lambda opt: residuals], cfg=cfg)

        # Get initial loss
        initial_loss = None
        final_loss = None

        for i in range(20):
            loss = opt.step()
            if i == 0:
                initial_loss = loss
            final_loss = loss
            if opt.state.get('halt'):
                break

        # Loss should decrease
        assert final_loss < initial_loss, \
            f"Loss did not decrease: {initial_loss} -> {final_loss}"


class TestVariousStrategies:
    """Test masked adaptor with different LM strategies."""

    @pytest.mark.parametrize("strategy", ["direct_solve", "explicit"])
    def test_strategy(self, setup, strategy):
        """Test masked adaptor works with given strategy."""
        dtype, device = setup['dtype'], setup['device']

        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=1,
            Nx_size=2,
            num_segments=4,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )

        adaptor = SegmentedAdaptor(model)
        n_params = adaptor.num_parameters()

        # Freeze some params
        free_idx = torch.arange(n_params // 2, n_params, device=device)
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Create data
        x, y = create_training_data(50, 2, 1, dtype, device)
        dataset = PhysDataset(X_data=x, y_data=y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=50)

        # Create residuals and optimizer
        residuals = ResidualsModule([masked], dataloader=loader, device=device)
        cfg = LMConfig(LM_strategy=strategy, max_iter=5, verbose=False)
        opt = Predictive_LM_Optimizer(model.parameters(), [lambda opt: residuals], cfg=cfg)

        # Should not raise
        for _ in range(5):
            loss = opt.step()
            if opt.state.get('halt'):
                break

        assert loss is not None


class TestEdgeCases:
    """Test edge cases."""

    def test_single_free_param(self, setup):
        """Test with only one free parameter."""
        dtype, device = setup['dtype'], setup['device']

        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=1,
            Nx_size=2,
            num_segments=4,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )

        adaptor = SegmentedAdaptor(model)

        # Only one free param
        free_idx = torch.tensor([0], device=device)
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # n_free returns the count of free (optimizable) parameters
        assert masked.n_free == 1

        # Create data
        x, y = create_training_data(20, 2, 1, dtype, device)
        dataset = PhysDataset(X_data=x, y_data=y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=20)

        # Should work without error
        residuals = ResidualsModule([masked], dataloader=loader, device=device)
        cfg = LMConfig(LM_strategy='direct_solve', max_iter=3, verbose=False)
        opt = Predictive_LM_Optimizer(model.parameters(), [lambda opt: residuals], cfg=cfg)

        loss = opt.step()
        assert loss is not None

    def test_freeze_types_then_optimize(self, setup):
        """Test freezing parameter types then optimizing."""
        dtype, device = setup['dtype'], setup['device']

        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=1,
            Nx_size=2,
            num_segments=4,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )

        adaptor = SegmentedAdaptor(model)

        # Freeze K parameters, optimize only a and b
        masked = freeze_types(adaptor, ['K'])

        # n_free returns the count of free (optimizable) parameters
        assert masked.n_free > 0
        assert masked.n_free < adaptor.num_parameters()

        # Create data
        x, y = create_training_data(50, 2, 1, dtype, device)
        dataset = PhysDataset(X_data=x, y_data=y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=50)

        # Should work
        residuals = ResidualsModule([masked], dataloader=loader, device=device)
        cfg = LMConfig(LM_strategy='direct_solve', max_iter=5, verbose=False)
        opt = Predictive_LM_Optimizer(model.parameters(), [lambda opt: residuals], cfg=cfg)

        initial_loss = None
        final_loss = None
        for i in range(5):
            result = opt.step()
            loss = result[0] if isinstance(result, tuple) else result
            if i == 0:
                initial_loss = loss
            final_loss = loss
            if opt.state.get('halt'):
                break

        # Should converge at least somewhat
        assert final_loss <= initial_loss * 1.1  # Allow small increase due to numerical noise


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
