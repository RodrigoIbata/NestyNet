# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Parameter Selector System for MaskedProviderAdaptor.

Selectors provide a stable, readable way to specify which parameters to
freeze or optimize. They compile to a LongTensor of free_idx when applied
to a provider.

Available selectors:
- IndexSelector: Direct index selection
- SegmentSelector: Select by segment ID
- TypeSelector: Select by parameter type ('a', 'b', 'c', 'K')
- OutputSelector: Select by output dimension
- NamePatternSelector: Regex-based selection on parameter names
- CompositeSelector: Combine multiple selectors with AND/OR logic
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Iterable, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from nestynet.adaptors.masked_adaptor import MaskedProviderAdaptor

from nestynet.adaptors._protocols import LAProvider


@runtime_checkable
class ParameterSelector(Protocol):
    """Protocol for parameter selection strategies."""

    def compile(self, provider: LAProvider) -> torch.LongTensor:
        """Return free_idx (indices to optimize) for the given provider.

        Parameters
        ----------
        provider : LAProvider
            The provider to select parameters from

        Returns
        -------
        torch.LongTensor
            Indices of parameters to optimize (not freeze)
        """
        ...


def _get_device(provider: LAProvider) -> torch.device:
    """Get device from provider."""
    device = getattr(provider, 'device', None) or getattr(provider, '_device', None)
    if device is None:
        for p in provider.parameters():
            return p.device
    return device or torch.device('cpu')


def _get_n_params(provider: LAProvider) -> int:
    """Get parameter count from provider."""
    if hasattr(provider, 'num_parameters'):
        return int(provider.num_parameters())
    return int(provider.n_params)


def _invert_selection(
    indices: torch.Tensor,
    n_params: int,
    device: torch.device,
    freeze: bool
) -> torch.LongTensor:
    """
    Given selected indices, return free_idx based on freeze flag.

    If freeze=True, the selected indices are frozen (return complement).
    If freeze=False, the selected indices are free (return as-is).
    """
    if not freeze:
        return indices.long().to(device)

    # Compute complement
    all_idx = torch.arange(n_params, device=device, dtype=torch.long)
    mask = torch.ones(n_params, dtype=torch.bool, device=device)
    mask[indices.long()] = False
    return all_idx[mask]


class IndexSelector:
    """Direct index selection.

    Parameters
    ----------
    indices : torch.LongTensor or Iterable[int]
        Parameter indices to select
    freeze : bool, default=False
        If True, freeze these indices (return complement as free_idx)
        If False, optimize these indices (return as free_idx)
    """

    def __init__(self, indices: torch.Tensor | Iterable[int], freeze: bool = False):
        if torch.is_tensor(indices):
            self.indices = indices.long()
        else:
            self.indices = torch.tensor(list(indices), dtype=torch.long)
        self.freeze = freeze

    def compile(self, provider: LAProvider) -> torch.LongTensor:
        device = _get_device(provider)
        n_params = _get_n_params(provider)
        indices = self.indices.to(device)

        # Validate
        if indices.numel() > 0:
            if indices.min() < 0 or indices.max() >= n_params:
                raise ValueError(
                    f"IndexSelector: indices must be in [0, {n_params}), "
                    f"got range [{indices.min()}, {indices.max()}]"
                )

        return _invert_selection(indices, n_params, device, self.freeze)


class SegmentSelector:
    """Select parameters by segment ID.

    Parameters
    ----------
    segment_ids : Iterable[int]
        Segment indices to select
    freeze : bool, default=True
        If True, freeze these segments (optimize the rest)
        If False, optimize these segments (freeze the rest)
    """

    def __init__(self, segment_ids: Iterable[int], freeze: bool = True):
        self.segment_ids = list(segment_ids)
        self.freeze = freeze

    def compile(self, provider: LAProvider) -> torch.LongTensor:
        base_model = getattr(provider, 'base_model', None)
        if base_model is None:
            raise ValueError(
                "SegmentSelector requires provider with base_model attribute"
            )

        device = _get_device(provider)
        n_params = _get_n_params(provider)

        Psm = base_model.Psm  # params per segment per output
        num_segments = base_model.num_segments
        num_outputs = base_model.Nout_size

        # Validate segment IDs
        for seg_id in self.segment_ids:
            if seg_id < 0 or seg_id >= num_segments:
                raise ValueError(
                    f"SegmentSelector: segment {seg_id} out of range [0, {num_segments})"
                )

        # Collect indices for selected segments
        selected_indices = []
        for seg_id in self.segment_ids:
            for out_id in range(num_outputs):
                # OSTP order: output-major, then segment
                start = out_id * num_segments * Psm + seg_id * Psm
                selected_indices.extend(range(start, start + Psm))

        if not selected_indices:
            # No segments selected
            if self.freeze:
                # Nothing frozen -> all free
                return torch.arange(n_params, device=device, dtype=torch.long)
            else:
                # Nothing to optimize -> empty
                return torch.tensor([], device=device, dtype=torch.long)

        indices = torch.tensor(selected_indices, dtype=torch.long, device=device)
        return _invert_selection(indices, n_params, device, self.freeze)


class TypeSelector:
    """Select parameters by type ('a', 'b', 'c', 'K').

    Parameters
    ----------
    param_types : Iterable[str]
        Parameter types to select. Valid: 'a', 'b', 'c', 'K'
    freeze : bool, default=True
        If True, freeze these types (optimize the rest)
        If False, optimize these types (freeze the rest)
    """

    VALID_TYPES = {'a', 'b', 'c', 'K'}

    def __init__(self, param_types: Iterable[str], freeze: bool = True):
        self.param_types = set(param_types)
        invalid = self.param_types - self.VALID_TYPES
        if invalid:
            raise ValueError(
                f"TypeSelector: invalid types {invalid}. Valid: {self.VALID_TYPES}"
            )
        self.freeze = freeze

    def compile(self, provider: LAProvider) -> torch.LongTensor:
        base_model = getattr(provider, 'base_model', None)
        if base_model is None:
            raise ValueError(
                "TypeSelector requires provider with base_model attribute"
            )

        device = _get_device(provider)
        n_params = _get_n_params(provider)

        Psm = base_model.Psm  # params per segment per output
        num_segments = base_model.num_segments
        num_outputs = base_model.Nout_size

        # Parameter sizes within each segment
        Na = getattr(base_model, 'Na', 0)
        Nb = getattr(base_model, 'Nb', 0)
        Nc = getattr(base_model, 'Nc', 0)
        NK = Psm - Na - Nb - Nc

        # Collect indices for selected types
        selected_indices = []
        for out_id in range(num_outputs):
            for seg_id in range(num_segments):
                base_off = out_id * num_segments * Psm + seg_id * Psm
                offset = 0

                if 'a' in self.param_types and Na > 0:
                    selected_indices.extend(
                        range(base_off + offset, base_off + offset + Na)
                    )
                offset += Na

                if 'b' in self.param_types and Nb > 0:
                    selected_indices.extend(
                        range(base_off + offset, base_off + offset + Nb)
                    )
                offset += Nb

                if 'c' in self.param_types and Nc > 0:
                    selected_indices.extend(
                        range(base_off + offset, base_off + offset + Nc)
                    )
                offset += Nc

                if 'K' in self.param_types and NK > 0:
                    selected_indices.extend(
                        range(base_off + offset, base_off + offset + NK)
                    )

        if not selected_indices:
            if self.freeze:
                return torch.arange(n_params, device=device, dtype=torch.long)
            else:
                return torch.tensor([], device=device, dtype=torch.long)

        indices = torch.tensor(selected_indices, dtype=torch.long, device=device)
        return _invert_selection(indices, n_params, device, self.freeze)


class OutputSelector:
    """Select parameters by output dimension.

    Parameters
    ----------
    output_ids : Iterable[int]
        Output indices to select
    freeze : bool, default=True
        If True, freeze these outputs (optimize the rest)
        If False, optimize these outputs (freeze the rest)
    """

    def __init__(self, output_ids: Iterable[int], freeze: bool = True):
        self.output_ids = list(output_ids)
        self.freeze = freeze

    def compile(self, provider: LAProvider) -> torch.LongTensor:
        base_model = getattr(provider, 'base_model', None)
        if base_model is None:
            raise ValueError(
                "OutputSelector requires provider with base_model attribute"
            )

        device = _get_device(provider)
        n_params = _get_n_params(provider)

        Psm = base_model.Psm  # params per segment per output
        num_segments = base_model.num_segments
        num_outputs = base_model.Nout_size

        # Validate output IDs
        for out_id in self.output_ids:
            if out_id < 0 or out_id >= num_outputs:
                raise ValueError(
                    f"OutputSelector: output {out_id} out of range [0, {num_outputs})"
                )

        # Collect indices for selected outputs
        selected_indices = []
        for out_id in self.output_ids:
            # In OSTP order, all parameters for output out_id
            start = out_id * num_segments * Psm
            end = start + num_segments * Psm
            selected_indices.extend(range(start, end))

        if not selected_indices:
            if self.freeze:
                return torch.arange(n_params, device=device, dtype=torch.long)
            else:
                return torch.tensor([], device=device, dtype=torch.long)

        indices = torch.tensor(selected_indices, dtype=torch.long, device=device)
        return _invert_selection(indices, n_params, device, self.freeze)


class NamePatternSelector:
    r"""Regex-based selection on parameter names.

    Parameters
    ----------
    pattern : str
        Regex pattern to match against parameter names
    freeze : bool, default=True
        If True, freeze matching parameters (optimize the rest)
        If False, optimize matching parameters (freeze the rest)

    Examples
    --------
    # Freeze all K parameters
    selector = NamePatternSelector(r'\.K_fit', freeze=True)

    # Optimize only amplitude parameters
    selector = NamePatternSelector(r'\.a_fit', freeze=False)
    """

    def __init__(self, pattern: str, freeze: bool = True):
        self.pattern = pattern
        self.regex = re.compile(pattern)
        self.freeze = freeze

    def compile(self, provider: LAProvider) -> torch.LongTensor:
        device = _get_device(provider)

        # Collect matching parameter indices
        selected_indices = []
        offset = 0

        for name, param in provider.named_parameters():
            n_elem = param.numel()
            if self.regex.search(name):
                selected_indices.extend(range(offset, offset + n_elem))
            offset += n_elem

        n_params = offset  # Total parameters

        if not selected_indices:
            if self.freeze:
                return torch.arange(n_params, device=device, dtype=torch.long)
            else:
                return torch.tensor([], device=device, dtype=torch.long)

        indices = torch.tensor(selected_indices, dtype=torch.long, device=device)
        return _invert_selection(indices, n_params, device, self.freeze)


class CompositeSelector:
    """Combine multiple selectors with AND/OR logic.

    Parameters
    ----------
    selectors : list[ParameterSelector]
        List of selectors to combine
    mode : str, default='union'
        Combination mode:
        - 'union': free_idx = union of all selectors (OR)
        - 'intersection': free_idx = intersection of all selectors (AND)

    Examples
    --------
    # Optimize segments 0-9 AND only 'a' parameters
    selector = CompositeSelector([
        SegmentSelector(range(10), freeze=False),
        TypeSelector(['a'], freeze=False),
    ], mode='intersection')

    # Freeze segments 0-4 OR output 0
    selector = CompositeSelector([
        SegmentSelector(range(5), freeze=True),
        OutputSelector([0], freeze=True),
    ], mode='union')
    """

    def __init__(
        self,
        selectors: list[ParameterSelector],
        mode: str = 'union'
    ):
        if mode not in ('union', 'intersection'):
            raise ValueError(f"mode must be 'union' or 'intersection', got {mode!r}")
        self.selectors = selectors
        self.mode = mode

    def compile(self, provider: LAProvider) -> torch.LongTensor:
        if not self.selectors:
            # No selectors -> return all params as free
            n_params = _get_n_params(provider)
            device = _get_device(provider)
            return torch.arange(n_params, device=device, dtype=torch.long)

        # Compile all selectors
        results = [selector.compile(provider) for selector in self.selectors]
        device = results[0].device

        if self.mode == 'union':
            # Union: combine all free indices
            combined = torch.cat(results)
            return torch.unique(combined)
        else:
            # Intersection: keep only indices present in all results
            if len(results) == 1:
                return results[0]

            # Start with first result
            intersection = set(results[0].tolist())

            # Intersect with each subsequent result
            for r in results[1:]:
                intersection &= set(r.tolist())

            if not intersection:
                return torch.tensor([], device=device, dtype=torch.long)

            return torch.tensor(sorted(intersection), device=device, dtype=torch.long)


# ============================================================================
# Convenience function to create MaskedProviderAdaptor from selector
# ============================================================================

def mask_from_selector(
    provider: LAProvider,
    selector: ParameterSelector,
) -> 'MaskedProviderAdaptor':
    """Create a MaskedProviderAdaptor using a selector.

    Parameters
    ----------
    provider : LAProvider
        The provider to wrap
    selector : ParameterSelector
        Selector specifying which parameters to optimize

    Returns
    -------
    MaskedProviderAdaptor
        Wrapped provider with selected parameters free
    """
    from nestynet.adaptors.masked_adaptor import MaskedProviderAdaptor
    free_idx = selector.compile(provider)
    return MaskedProviderAdaptor(provider, free_idx)
