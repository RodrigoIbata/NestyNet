# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

#!/usr/bin/env python3
"""
Unit tests for parameter selector system.

Tests IndexSelector, SegmentSelector, TypeSelector, OutputSelector,
NamePatternSelector, CompositeSelector, and mask_from_selector.
"""

import pytest
import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor
from nestynet.adaptors.selectors import (
    CompositeSelector,
    IndexSelector,
    NamePatternSelector,
    OutputSelector,
    SegmentSelector,
    TypeSelector,
    mask_from_selector,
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

    return {
        'model': model,
        'adaptor': adaptor,
        'base_model': model.base_model,
        'dtype': dtype,
        'device': device,
    }


class TestIndexSelector:
    """Tests for IndexSelector."""

    def test_freeze_false(self, setup):
        """Test IndexSelector with freeze=False returns given indices."""
        adaptor = setup['adaptor']

        indices = torch.tensor([0, 5, 10, 15])
        selector = IndexSelector(indices, freeze=False)
        free_idx = selector.compile(adaptor)

        assert torch.equal(free_idx, indices.to(setup['device']))

    def test_freeze_true(self, setup):
        """Test IndexSelector with freeze=True returns complement."""
        adaptor = setup['adaptor']
        n_params = adaptor.num_parameters()

        indices = torch.tensor([0, 5, 10, 15])
        selector = IndexSelector(indices, freeze=True)
        free_idx = selector.compile(adaptor)

        # Should have all except 0, 5, 10, 15
        assert free_idx.numel() == n_params - 4
        assert 0 not in free_idx.tolist()
        assert 5 not in free_idx.tolist()
        assert 10 not in free_idx.tolist()
        assert 15 not in free_idx.tolist()

    def test_iterable_input(self, setup):
        """Test IndexSelector accepts iterable."""
        adaptor = setup['adaptor']

        selector = IndexSelector([0, 1, 2, 3], freeze=False)
        free_idx = selector.compile(adaptor)

        assert free_idx.numel() == 4

    def test_validation(self, setup):
        """Test IndexSelector validates bounds."""
        adaptor = setup['adaptor']
        n_params = adaptor.num_parameters()

        # Out of bounds
        selector = IndexSelector([n_params], freeze=False)
        with pytest.raises(ValueError):
            selector.compile(adaptor)


class TestSegmentSelector:
    """Tests for SegmentSelector."""

    def test_freeze_segments(self, setup):
        """Test SegmentSelector freezes correct segments."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        Psm = base_model.Psm  # params per segment per output
        n_outputs = base_model.Nout_size
        n_segments = base_model.num_segments

        # Freeze segments 0-3
        selector = SegmentSelector(range(4), freeze=True)
        free_idx = selector.compile(adaptor)

        # Should have params from segments 4-7
        n_frozen = 4 * Psm * n_outputs
        expected_free = n_segments * Psm * n_outputs - n_frozen
        assert free_idx.numel() == expected_free

    def test_optimize_segments(self, setup):
        """Test SegmentSelector with freeze=False."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        Psm = base_model.Psm  # params per segment per output
        n_outputs = base_model.Nout_size

        # Optimize only segment 0
        selector = SegmentSelector([0], freeze=False)
        free_idx = selector.compile(adaptor)

        expected_free = Psm * n_outputs
        assert free_idx.numel() == expected_free

    def test_validation(self, setup):
        """Test SegmentSelector validates segment IDs."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        n_segments = base_model.num_segments

        # Invalid segment
        selector = SegmentSelector([n_segments], freeze=True)
        with pytest.raises(ValueError):
            selector.compile(adaptor)


class TestTypeSelector:
    """Tests for TypeSelector."""

    def test_freeze_K(self, setup):
        """Test TypeSelector freezes K parameters."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        selector = TypeSelector(['K'], freeze=True)
        free_idx = selector.compile(adaptor)

        # Should have fewer params (a, b, c remain free)
        assert free_idx.numel() < n_full
        assert free_idx.numel() > 0

    def test_freeze_a(self, setup):
        """Test TypeSelector freezes a parameters."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']

        selector = TypeSelector(['a'], freeze=True)
        free_idx = selector.compile(adaptor)

        Na = getattr(base_model, 'Na', 0)
        n_segments = base_model.num_segments
        n_outputs = base_model.Nout_size
        n_full = adaptor.num_parameters()

        # Should have all except 'a' params
        n_a = Na * n_segments * n_outputs
        assert free_idx.numel() == n_full - n_a

    def test_multiple_types(self, setup):
        """Test TypeSelector with multiple types."""
        adaptor = setup['adaptor']

        selector = TypeSelector(['a', 'b'], freeze=True)
        free_idx = selector.compile(adaptor)

        # Should freeze both a and b
        selector_a = TypeSelector(['a'], freeze=True)
        selector_b = TypeSelector(['b'], freeze=True)
        free_a = selector_a.compile(adaptor)
        free_b = selector_b.compile(adaptor)

        # free_idx should be intersection of free_a and free_b
        # (what's free from both)
        n_full = adaptor.num_parameters()
        n_frozen_a = n_full - free_a.numel()
        n_frozen_b = n_full - free_b.numel()

        # Total frozen = a + b, so free = full - (a + b)
        expected = n_full - (n_frozen_a + n_frozen_b)
        assert free_idx.numel() == expected

    def test_invalid_type(self, setup):
        """Test TypeSelector rejects invalid types."""
        with pytest.raises(ValueError):
            TypeSelector(['invalid'])


class TestOutputSelector:
    """Tests for OutputSelector."""

    def test_freeze_output_0(self, setup):
        """Test OutputSelector freezes output 0."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        Psm = base_model.Psm  # params per segment per output
        n_segments = base_model.num_segments
        n_outputs = base_model.Nout_size

        selector = OutputSelector([0], freeze=True)
        free_idx = selector.compile(adaptor)

        # Should have params from output 1 only
        expected_free = Psm * n_segments * (n_outputs - 1)
        assert free_idx.numel() == expected_free

    def test_optimize_single_output(self, setup):
        """Test OutputSelector with freeze=False."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        Psm = base_model.Psm  # params per segment per output
        n_segments = base_model.num_segments

        selector = OutputSelector([1], freeze=False)
        free_idx = selector.compile(adaptor)

        # Should have params from output 1 only
        expected = Psm * n_segments
        assert free_idx.numel() == expected

    def test_validation(self, setup):
        """Test OutputSelector validates output IDs."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        n_outputs = base_model.Nout_size

        # Invalid output
        selector = OutputSelector([n_outputs], freeze=True)
        with pytest.raises(ValueError):
            selector.compile(adaptor)


class TestNamePatternSelector:
    """Tests for NamePatternSelector."""

    def test_freeze_K_fit(self, setup):
        """Test NamePatternSelector with K_fit pattern."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        selector = NamePatternSelector(r'K_fit', freeze=True)
        free_idx = selector.compile(adaptor)

        # Should freeze K parameters
        assert free_idx.numel() < n_full

    def test_freeze_a_fit(self, setup):
        """Test NamePatternSelector with a_fit pattern."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        selector = NamePatternSelector(r'a_fit', freeze=True)
        free_idx = selector.compile(adaptor)

        # Should freeze a parameters
        assert free_idx.numel() < n_full

    def test_no_match(self, setup):
        """Test NamePatternSelector with pattern that doesn't match."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        selector = NamePatternSelector(r'nonexistent_pattern', freeze=True)
        free_idx = selector.compile(adaptor)

        # Nothing frozen, all free
        assert free_idx.numel() == n_full


class TestCompositeSelector:
    """Tests for CompositeSelector."""

    def test_union(self, setup):
        """Test CompositeSelector with union mode."""
        adaptor = setup['adaptor']

        # Union of two non-overlapping index sets
        sel1 = IndexSelector([0, 1, 2], freeze=False)
        sel2 = IndexSelector([10, 11, 12], freeze=False)

        composite = CompositeSelector([sel1, sel2], mode='union')
        free_idx = composite.compile(adaptor)

        # Should have all 6 indices
        assert free_idx.numel() == 6
        assert set(free_idx.tolist()) == {0, 1, 2, 10, 11, 12}

    def test_union_overlapping(self, setup):
        """Test CompositeSelector union with overlapping sets."""
        adaptor = setup['adaptor']

        sel1 = IndexSelector([0, 1, 2, 3], freeze=False)
        sel2 = IndexSelector([2, 3, 4, 5], freeze=False)

        composite = CompositeSelector([sel1, sel2], mode='union')
        free_idx = composite.compile(adaptor)

        # Should have unique indices
        assert free_idx.numel() == 6
        assert set(free_idx.tolist()) == {0, 1, 2, 3, 4, 5}

    def test_intersection(self, setup):
        """Test CompositeSelector with intersection mode."""
        adaptor = setup['adaptor']

        sel1 = IndexSelector([0, 1, 2, 3, 4], freeze=False)
        sel2 = IndexSelector([3, 4, 5, 6], freeze=False)

        composite = CompositeSelector([sel1, sel2], mode='intersection')
        free_idx = composite.compile(adaptor)

        # Should have only indices in both
        assert set(free_idx.tolist()) == {3, 4}

    def test_intersection_disjoint(self, setup):
        """Test CompositeSelector intersection with disjoint sets."""
        adaptor = setup['adaptor']

        sel1 = IndexSelector([0, 1, 2], freeze=False)
        sel2 = IndexSelector([10, 11, 12], freeze=False)

        composite = CompositeSelector([sel1, sel2], mode='intersection')
        free_idx = composite.compile(adaptor)

        # Should be empty
        assert free_idx.numel() == 0

    def test_empty_selectors(self, setup):
        """Test CompositeSelector with no selectors."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        composite = CompositeSelector([], mode='union')
        free_idx = composite.compile(adaptor)

        # Should return all params
        assert free_idx.numel() == n_full

    def test_invalid_mode(self, setup):
        """Test CompositeSelector rejects invalid mode."""
        with pytest.raises(ValueError):
            CompositeSelector([], mode='invalid')


class TestMaskFromSelector:
    """Tests for mask_from_selector function."""

    def test_basic(self, setup):
        """Test mask_from_selector creates MaskedProviderAdaptor."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        selector = IndexSelector(range(10), freeze=False)
        masked = mask_from_selector(adaptor, selector)

        # num_parameters returns full count (for optimizer compatibility)
        assert masked.num_parameters() == n_full
        # n_free returns the count of free (optimizable) parameters
        assert masked.n_free == 10

    def test_with_segment_selector(self, setup):
        """Test mask_from_selector with SegmentSelector."""
        adaptor = setup['adaptor']
        base_model = setup['base_model']
        n_full = adaptor.num_parameters()
        Psm = base_model.Psm  # params per segment per output
        n_outputs = base_model.Nout_size

        selector = SegmentSelector([0, 1], freeze=False)
        masked = mask_from_selector(adaptor, selector)

        expected = 2 * Psm * n_outputs
        # num_parameters returns full count
        assert masked.num_parameters() == n_full
        # n_free returns the count of free parameters
        assert masked.n_free == expected

    def test_with_composite(self, setup):
        """Test mask_from_selector with CompositeSelector."""
        adaptor = setup['adaptor']
        n_full = adaptor.num_parameters()

        selector = CompositeSelector([
            IndexSelector([0, 1, 2], freeze=False),
            IndexSelector([10, 11, 12], freeze=False),
        ], mode='union')

        masked = mask_from_selector(adaptor, selector)
        # num_parameters returns full count
        assert masked.num_parameters() == n_full
        # n_free returns the count of free parameters
        assert masked.n_free == 6


def test_import():
    """Test that selectors can be imported."""
    from nestynet.adaptors import (
        CompositeSelector,
        IndexSelector,
        NamePatternSelector,
        OutputSelector,
        SegmentSelector,
        TypeSelector,
        mask_from_selector,
    )
    assert IndexSelector is not None
    assert SegmentSelector is not None
    assert TypeSelector is not None
    assert OutputSelector is not None
    assert NamePatternSelector is not None
    assert CompositeSelector is not None
    assert mask_from_selector is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
