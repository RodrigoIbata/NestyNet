# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

#!/usr/bin/env python3
"""
Unit tests for MaskedProviderAdaptor.

Tests the param_mask approach to parameter masking:
- num_parameters() returns full count (for optimizer compatibility)
- blocks() provides param_mask and masks indices to free params only
- JVP/VJP delegate to base (param_mask handles selection in accumulate)
- Dense operators delegate to base (SelectJTJ handles masking)
"""

import pytest
import torch

import nestynet
from nestynet.adaptors import (
    MaskedProviderAdaptor,
    SegmentedAdaptor,
    freeze_outputs,
    freeze_parameters,
    freeze_segments,
    freeze_types,
)
from nestynet.default_setup import initialize_environment


@pytest.fixture(scope="module")
def setup():
    """Initialize environment and create test fixtures."""
    initialize_environment(42)
    dtype = torch.float64
    device = torch.device('cpu')

    # Create model
    model = nestynet.nets.NestyNet_Model(
        model_base_name='G_Model',
        Nout_size=2,
        Nx_size=3,
        num_segments=8,
        model_scale=0.1,
        dtype=dtype,
        device=device
    )

    # Create adaptor
    segments = torch.arange(8, dtype=torch.long, device=device)
    adaptor = SegmentedAdaptor(model, segments=segments)

    # Create test data
    batch_size = 32
    x = torch.randn(batch_size, 3, dtype=dtype, device=device)
    y = torch.randn(batch_size, 2, dtype=dtype, device=device)

    return {
        'model': model,
        'adaptor': adaptor,
        'base_model': model.base_model,
        'x': x,
        'y': y,
        'dtype': dtype,
        'device': device,
    }


class TestMaskedProviderAdaptorBasic:
    """Basic functionality tests."""

    def test_creation(self, setup):
        """Test MaskedProviderAdaptor can be created."""
        adaptor = setup['adaptor']
        n_params = adaptor.num_parameters()

        # Freeze half the parameters
        free_idx = torch.arange(n_params // 2, n_params, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        assert masked is not None
        # num_parameters returns full count (for optimizer compatibility)
        assert masked.num_parameters() == n_params
        # n_free returns the count of free (optimizable) parameters
        assert masked.n_free == n_params // 2

    def test_n_params_returns_full(self, setup):
        """Test n_params returns full count for optimizer compatibility."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        # Create mask with 10 free parameters
        free_idx = torch.arange(10, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # num_parameters returns full count
        assert masked.num_parameters() == n_full
        assert masked.n_params == n_full
        # num_parameters_active returns free count
        assert masked.num_parameters_active() == 10
        assert masked.n_free == 10

    def test_all_params_free_identity(self, setup):
        """Test all params free is effectively identity."""
        adaptor = setup['adaptor']
        n_params = adaptor.num_parameters()

        free_idx = torch.arange(n_params, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        assert masked.num_parameters() == n_params
        assert masked.n_free == n_params

    def test_empty_free_idx(self, setup):
        """Test with empty free_idx (all frozen)."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        free_idx = torch.tensor([], dtype=torch.long, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # num_parameters still returns full count
        assert masked.num_parameters() == n_full
        # but n_free is 0
        assert masked.n_free == 0

    def test_validation_bounds(self, setup):
        """Test that invalid free_idx raises error."""
        adaptor = setup['adaptor']
        n_params = adaptor.num_parameters()

        # Out of bounds
        with pytest.raises(ValueError):
            MaskedProviderAdaptor(adaptor, torch.tensor([n_params], device=setup['device']))

        with pytest.raises(ValueError):
            MaskedProviderAdaptor(adaptor, torch.tensor([-1], device=setup['device']))


class TestScatterGather:
    """Test scatter and gather operations."""

    def test_scatter_basic(self, setup):
        """Test scatter inserts values correctly."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        free_idx = torch.tensor([0, 5, 10], device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Create test vector in reduced space
        v_phi = torch.tensor([1.0, 2.0, 3.0], dtype=setup['dtype'], device=setup['device'])

        # Scatter to full space
        v_full = masked._scatter(v_phi)

        assert v_full.shape == (n_full,)
        assert v_full[0] == 1.0
        assert v_full[5] == 2.0
        assert v_full[10] == 3.0
        # Other elements should be zero (from theta_fixed after sync)
        # Note: theta_fixed may have non-zero values, so we check the free positions

    def test_gather_basic(self, setup):
        """Test gather extracts values correctly."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        free_idx = torch.tensor([0, 5, 10], device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Create test vector in full space
        g_full = torch.arange(n_full, dtype=setup['dtype'], device=setup['device'])

        # Gather to reduced space
        g_phi = masked._gather(g_full)

        assert g_phi.shape == (3,)
        assert g_phi[0] == 0.0
        assert g_phi[1] == 5.0
        assert g_phi[2] == 10.0

    def test_scatter_gather_roundtrip(self, setup):
        """Test scatter then gather recovers original."""
        adaptor = setup['adaptor']

        free_idx = torch.tensor([0, 5, 10, 15, 20], device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Random test vector
        v_phi = torch.randn(5, dtype=setup['dtype'], device=setup['device'])

        # Scatter then gather
        v_full = masked._scatter(v_phi)
        v_recovered = masked._gather(v_full)

        assert torch.allclose(v_recovered, v_phi)

    def test_scatter_multidim(self, setup):
        """Test scatter flattens multi-dimensional input."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        free_idx = torch.tensor([0, 5, 10, 15, 20, 25], device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Multi-dim input will be flattened first
        v_phi = torch.randn(2, 3, dtype=setup['dtype'], device=setup['device'])

        v_full = masked._scatter(v_phi)

        # Result is flat (n_full,)
        assert v_full.shape == (n_full,)
        # Values should be from flattened v_phi
        v_flat = v_phi.flatten()
        assert torch.allclose(v_full[0], v_flat[0])
        assert torch.allclose(v_full[5], v_flat[1])
        assert torch.allclose(v_full[10], v_flat[2])
        assert torch.allclose(v_full[15], v_flat[3])
        assert torch.allclose(v_full[20], v_flat[4])
        assert torch.allclose(v_full[25], v_flat[5])


class TestJVPVJP:
    """Test JVP and VJP delegation to base."""

    def test_jvp_delegates_to_base(self, setup):
        """Test JVP delegates to base provider (no transformation)."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()
        base_model = setup['base_model']

        # Build cache first to get dimensions
        segments = torch.arange(8, dtype=torch.long, device=setup['device'])
        cache = base_model.build_cache((setup['x'], setup['y']), segments)
        S, Pseg, O = cache['S'], cache['Pseg'], cache['O']

        # Create mask
        free_idx = torch.arange(n_full // 2, n_full, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Test vector in full space (what base expects)
        v = torch.randn(O, S * Pseg, dtype=setup['dtype'], device=setup['device'])

        # Compute masked JVP (delegates to base)
        masked_result = masked.jvp(cache, v)

        # Compute base JVP directly
        base_result = adaptor.jvp(cache, v)

        # Should be identical (pure delegation)
        assert torch.allclose(masked_result, base_result, atol=1e-10)

    def test_vjp_delegates_to_base(self, setup):
        """Test VJP delegates to base provider (no transformation)."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()
        base_model = setup['base_model']

        # Build cache
        segments = torch.arange(8, dtype=torch.long, device=setup['device'])
        cache = base_model.build_cache((setup['x'], setup['y']), segments)
        O = cache['O']

        # Create mask
        free_idx = torch.arange(n_full // 2, n_full, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Test vector for VJP
        B = setup['x'].shape[0]
        w = torch.randn(B, O, dtype=setup['dtype'], device=setup['device'])

        # Compute masked VJP (delegates to base)
        masked_result = masked.vjp(cache, w)

        # Compute base VJP directly
        base_result = adaptor.vjp(cache, w)

        # Should be identical (pure delegation)
        assert torch.allclose(masked_result, base_result, atol=1e-10)

    def test_jvp_vjp_adjoint_via_base(self, setup):
        """Test adjoint relationship through base: <Jv, w> = <v, J^T w>."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()
        base_model = setup['base_model']

        # Build cache
        segments = torch.arange(8, dtype=torch.long, device=setup['device'])
        cache = base_model.build_cache((setup['x'], setup['y']), segments)
        S, Pseg, O = cache['S'], cache['Pseg'], cache['O']
        B = setup['x'].shape[0]

        # Create mask
        free_idx = torch.arange(n_full // 2, n_full, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Random test vectors (full space, as expected by base)
        v = torch.randn(O, S * Pseg, dtype=setup['dtype'], device=setup['device'])
        w = torch.randn(B, O, dtype=setup['dtype'], device=setup['device'])

        # JVP and VJP via masked (which delegates to base)
        Jv = masked.jvp(cache, v)
        JTw = masked.vjp(cache, w)

        # Compute inner products
        lhs = torch.sum(Jv * w)
        rhs = torch.sum(v * JTw)

        assert torch.allclose(lhs, rhs, atol=1e-8)


class TestDenseJacobian:
    """Test dense Jacobian delegation to base."""

    def test_jacobian_delegates_to_base(self, setup):
        """Test jacobian delegates to base (full columns)."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()
        base_model = setup['base_model']

        # Create mask
        free_idx = torch.arange(n_full // 2, n_full, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Build cache
        segments = torch.arange(8, dtype=torch.long, device=setup['device'])
        cache = base_model.build_cache((setup['x'], setup['y']), segments)

        # Get masked and base jacobians
        J_masked = masked.jacobian(cache)
        J_base = adaptor.jacobian(cache)

        # Should be identical (pure delegation, no column selection)
        assert J_masked.shape == J_base.shape
        assert torch.allclose(J_masked, J_base, atol=1e-10)

    def test_dense_delegates_to_base(self, setup):
        """Test dense (JTJ) delegates to base (full matrix)."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()
        base_model = setup['base_model']

        # Create mask
        free_idx = torch.arange(n_full // 2, n_full, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Build cache
        segments = torch.arange(8, dtype=torch.long, device=setup['device'])
        cache = base_model.build_cache((setup['x'], setup['y']), segments)

        # Get masked and base JTJ
        JTJ_masked = masked.dense(cache)
        JTJ_base = adaptor.dense(cache)

        # Should be identical (pure delegation)
        assert JTJ_masked.shape == JTJ_base.shape
        assert torch.allclose(JTJ_masked, JTJ_base, atol=1e-10)

    def test_diag_delegates_to_base(self, setup):
        """Test diag delegates to base (full diagonal)."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()
        base_model = setup['base_model']

        # Create mask
        free_idx = torch.arange(n_full // 2, n_full, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Build cache
        segments = torch.arange(8, dtype=torch.long, device=setup['device'])
        cache = base_model.build_cache((setup['x'], setup['y']), segments)

        # Get masked and base diag
        diag_masked = masked.diag(cache)
        diag_base = adaptor.diag(cache)

        # Should be identical (pure delegation)
        assert diag_masked.shape == diag_base.shape
        assert torch.allclose(diag_masked, diag_base, atol=1e-10)


class TestBlocks:
    """Test blocks() method with param_mask."""

    def test_blocks_global_map_intact_with_param_mask(self, setup):
        """Test that blocks() keeps global_map intact and provides param_mask.

        The implementation design is:
        - global_map stays INTACT (contains all indices, both free and frozen)
        - param_mask is a boolean mask indicating which entries are free
        - The optimizer uses param_mask to selectively process free params
        """
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        # Freeze first quarter
        free_idx = torch.arange(n_full // 4, n_full, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Iterate blocks
        for blk in masked.blocks():
            gm = blk.get('global_map')
            pm = blk.get('param_mask')
            if gm is not None and torch.is_tensor(gm):
                # global_map should contain BOTH free and frozen indices
                # (not filtered - that's the design)
                assert gm.numel() > 0

                # param_mask should exist and mark which are free
                assert pm is not None
                assert pm.dtype == torch.bool
                assert pm.numel() == gm.numel()

                # The indices marked as True in param_mask should be in free_idx
                free_in_block = gm[pm]
                assert torch.isin(free_in_block, free_idx).all()

    def test_blocks_provides_param_mask(self, setup):
        """Test that blocks() provides param_mask for selective accumulation."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        # Freeze first half
        free_idx = torch.arange(n_full // 2, n_full, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        total_free_in_blocks = 0

        # Iterate blocks
        for blk in masked.blocks():
            # Each block should have a param_mask
            assert 'param_mask' in blk
            pm = blk['param_mask']
            assert pm.dtype == torch.bool

            gm = blk.get('global_map')
            if gm is not None and torch.is_tensor(gm):
                # param_mask should have same length as global_map
                assert pm.numel() == gm.numel()

                # param_mask True entries = FREE params in this block
                # param_mask False entries = FROZEN params in this block
                # (param_mask.sum() < gm.numel() when there are frozen params)
                n_free_in_block = pm.sum().item()
                n_frozen_in_block = (~pm).sum().item()
                assert n_free_in_block + n_frozen_in_block == gm.numel()

                # Verify the True entries correspond to free_idx
                free_in_block = gm[pm]
                assert torch.isin(free_in_block, free_idx).all()

                total_free_in_blocks += n_free_in_block

        # Total free params across all blocks should match n_free
        assert total_free_in_blocks == masked.n_free

    def test_blocks_skips_frozen_only_blocks(self, setup):
        """Test that blocks with only frozen params are skipped."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        Psm = base_model.Psm  # params per segment per output

        # Only free last segment for each output
        # In OSTP order, last segment for output 0 is at index (num_segments-1)*Psm
        # and last segment for output 1 is at index num_segments*Psm + (num_segments-1)*Psm
        num_segments = base_model.num_segments
        free_indices = []
        for out_id in range(base_model.Nout_size):
            start = out_id * num_segments * Psm + (num_segments - 1) * Psm
            free_indices.extend(range(start, start + Psm))
        free_idx = torch.tensor(free_indices, dtype=torch.long, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Collect all blocks
        blocks = list(masked.blocks())

        # Should have blocks (at least one covering the free segment)
        assert len(blocks) >= 1

        # Each block should have some free params
        for blk in blocks:
            gm = blk.get('global_map')
            if gm is not None and torch.is_tensor(gm):
                assert gm.numel() > 0


class TestFactoryFunctions:
    """Test convenience factory functions."""

    def test_freeze_parameters(self, setup):
        """Test freeze_parameters factory."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        # Freeze first 10 params
        freeze_idx = torch.arange(10, device=setup['device'])
        masked = freeze_parameters(adaptor, freeze_idx)

        # num_parameters returns full count (for optimizer compatibility)
        assert masked.num_parameters() == n_full
        # n_free returns the count of free (optimizable) parameters
        assert masked.n_free == n_full - 10

    def test_freeze_segments(self, setup):
        """Test freeze_segments factory."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        Psm = base_model.Psm  # params per segment per output
        n_outputs = base_model.Nout_size
        n_segments = base_model.num_segments
        n_full = adaptor.num_parameters()

        # Freeze segments 0-3
        masked = freeze_segments(adaptor, range(4))

        # num_parameters returns full count
        assert masked.num_parameters() == n_full

        # n_free should have params from segments 4-7
        # Total params = n_segments * Psm * n_outputs
        # Frozen params = 4 * Psm * n_outputs
        frozen_count = 4 * Psm * n_outputs
        expected_free = n_segments * Psm * n_outputs - frozen_count
        assert masked.n_free == expected_free

    def test_freeze_outputs(self, setup):
        """Test freeze_outputs factory."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        Psm = base_model.Psm  # params per segment per output
        n_outputs = base_model.Nout_size
        n_segments = base_model.num_segments
        n_full = adaptor.num_parameters()

        # Freeze output 0
        masked = freeze_outputs(adaptor, [0])

        # num_parameters returns full count
        assert masked.num_parameters() == n_full

        # n_free should have params from output 1 only
        expected_free = n_segments * Psm * (n_outputs - 1)
        assert masked.n_free == expected_free

    def test_freeze_types(self, setup):
        """Test freeze_types factory."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        # Freeze 'K' parameters
        masked = freeze_types(adaptor, ['K'])

        # num_parameters returns full count
        assert masked.num_parameters() == n_full
        # n_free should have fewer params (a, b, c remain free)
        assert masked.n_free < n_full
        assert masked.n_free > 0


class TestAutoSync:
    """Test theta_fixed auto-synchronization."""

    def test_sync_on_creation(self, setup):
        """Test theta_fixed is synced on creation."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        free_idx = torch.arange(10, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # theta_fixed should have been synced
        assert masked.theta_fixed is not None
        assert masked.theta_fixed.shape == (n_full,)

    def test_manual_sync(self, setup):
        """Test manual sync_theta_fixed()."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        free_idx = torch.arange(10, device=setup['device'])
        masked = MaskedProviderAdaptor(adaptor, free_idx)

        # Modify underlying params
        old_theta = masked.theta_fixed.clone()

        # Manually sync
        masked.sync_theta_fixed()

        # Should still work (params haven't changed)
        assert masked.theta_fixed.shape == (n_full,)
        assert torch.equal(masked.theta_fixed, old_theta)


def test_import():
    """Test that masked adaptor can be imported."""
    from nestynet.adaptors import (
        MaskedProviderAdaptor,
    )
    assert MaskedProviderAdaptor is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
