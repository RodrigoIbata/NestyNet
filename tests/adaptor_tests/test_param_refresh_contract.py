# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from types import SimpleNamespace

import torch

from nestynet.adaptors import SegmentedAdaptor, freeze_parameters
from nestynet.adaptors.param_refresh import (
    _refresh_NestyNet_params,
    _refresh_NestyNet_params_many,
)
from nestynet.nets import NestyNet_Model
from nestynet.optimizer.registry import OptimRegistry, use_active_registry


class _RefreshModel(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.as_tensor(values, dtype=torch.float64))
        self.update_calls = 0
        self.exposure_refresh_calls = 0

    def update_model_parameters(self, theta):
        self.update_calls += 1
        with torch.no_grad():
            self.weight.copy_(theta)

    def _refresh_parameters_from_fixed(self):
        self.exposure_refresh_calls += 1


class _Provider:
    def __init__(self, base_model):
        self.base_model = base_model

    def num_parameters(self):
        return self.base_model.weight.numel()


def _finalized_registry(providers, parameters):
    registry = OptimRegistry()
    for provider in providers:
        registry.register_provider(provider)
    registry.finalize(parameters)
    return registry


def test_refresh_traversal_is_cycle_safe_and_deduplicates_shared_models():
    model = _RefreshModel([1.0, 2.0, 3.0])
    first = _Provider(model)
    second = _Provider(model)
    registry = _finalized_registry([first, second], [model.weight])

    cyclic_wrapper = SimpleNamespace(provider=first)
    cyclic_wrapper.inner = cyclic_wrapper
    leaf_wrapper = SimpleNamespace(leaf=[second, first])
    theta = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64)

    with use_active_registry(registry):
        refreshed = _refresh_NestyNet_params_many(
            [cyclic_wrapper, leaf_wrapper, first],
            theta,
        )

    assert refreshed == [model]
    assert model.update_calls == 1
    assert model.exposure_refresh_calls == 1
    torch.testing.assert_close(model.weight, theta)


def test_single_provider_refresh_accepts_its_local_tsop_vector():
    prefix_model = _RefreshModel([1.0, 2.0])
    target_model = _RefreshModel([3.0, 4.0])
    prefix = _Provider(prefix_model)
    target = _Provider(target_model)
    registry = _finalized_registry(
        [prefix, target],
        [prefix_model.weight, target_model.weight],
    )
    local_theta = torch.tensor([30.0, 40.0], dtype=torch.float64)

    with use_active_registry(registry):
        _refresh_NestyNet_params(target, local_theta)

    torch.testing.assert_close(
        prefix_model.weight,
        torch.tensor([1.0, 2.0], dtype=torch.float64),
    )
    torch.testing.assert_close(target_model.weight, local_theta)


def test_refresh_reconstructs_full_tsop_when_registry_owns_tensor_subset():
    class _SubsetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
            self.frozen = torch.nn.Parameter(
                torch.tensor([3.0, 4.0]),
                requires_grad=False,
            )
            self.last = torch.nn.Parameter(torch.tensor([5.0, 6.0]))
            self.last_update = None

        def update_model_parameters(self, theta):
            self.last_update = theta.detach().clone()

        def _refresh_parameters_from_fixed(self):
            return None

    model = _SubsetModel()
    provider = SimpleNamespace(base_model=model)
    registry = _finalized_registry([provider], [model.first, model.last])
    theta = torch.tensor([10.0, 20.0, 50.0, 60.0])

    with use_active_registry(registry):
        _refresh_NestyNet_params(provider, theta)

    torch.testing.assert_close(
        model.last_update,
        torch.tensor([10.0, 20.0, 3.0, 4.0, 50.0, 60.0]),
    )


def test_masked_refresh_keeps_frozen_tsop_coordinates():
    model = NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=1,
        Nx_size=1,
        num_segments=1,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
        seg_width=1,
    )
    base = SegmentedAdaptor(model)
    masked = freeze_parameters(base, torch.tensor([1], dtype=torch.long))
    parameters = list(model.parameters())
    original = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
    candidate = original + torch.arange(
        1,
        original.numel() + 1,
        dtype=original.dtype,
    )
    registry = _finalized_registry([masked], parameters)

    with use_active_registry(registry):
        refreshed = _refresh_NestyNet_params_many([masked, base], candidate)

    current = torch.nn.utils.parameters_to_vector(parameters).detach()
    assert refreshed == [base.base_model]
    torch.testing.assert_close(current[masked.fixed_idx], original[masked.fixed_idx])
    torch.testing.assert_close(current[masked.free_idx], candidate[masked.free_idx])
    # A mask is an enforcing override, not a redundant alias refresh. It must
    # therefore win even when an unmasked provider reaches the shared model first.
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(original, parameters)
        base.base_model.update_model_parameters(original)
        base.base_model._refresh_parameters_from_fixed()

    with use_active_registry(registry):
        refreshed = _refresh_NestyNet_params_many([base, masked], candidate)

    current = torch.nn.utils.parameters_to_vector(parameters).detach()
    assert refreshed == [base.base_model]
    torch.testing.assert_close(current[masked.fixed_idx], original[masked.fixed_idx])
    torch.testing.assert_close(current[masked.free_idx], candidate[masked.free_idx])
