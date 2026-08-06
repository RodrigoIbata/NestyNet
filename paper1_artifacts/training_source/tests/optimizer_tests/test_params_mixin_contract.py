# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Focused contracts for optimizer parameter synchronization and metrics."""

from types import SimpleNamespace

import pytest
import torch

from nestynet.optimizer.predictive_lm.params import ParamsMixin


class _ParamsHarness(ParamsMixin):
    def __init__(self):
        self.params = [torch.nn.Parameter(torch.tensor([1.0, 2.0]))]
        self.device = torch.device("cpu")
        self.state = {}


def test_copy_into_params_rejects_noncanonical_vector_shapes_before_mutation():
    harness = _ParamsHarness()
    original = harness.params[0].detach().clone()

    for candidate in (torch.zeros(3), torch.zeros(2, 1), torch.zeros(1)):
        with pytest.raises(ValueError, match="exact canonical flat vector"):
            harness._copy_into_params(harness.params, candidate)
        torch.testing.assert_close(harness.params[0], original)


def test_residual_count_uses_actual_provider_width_and_preserves_sigma():
    x = torch.arange(3.0).reshape(-1, 1)
    y = torch.zeros(3, 1)
    sigma = torch.linspace(0.5, 1.5, 3).reshape(-1, 1)

    class Provider:
        def __init__(self):
            self.seen_sigma = None

        def build_cache(self, data):
            return {"data": data}

        def residuals(self, cache, data):
            assert data is cache["data"]
            self.seen_sigma = data[2]
            return torch.zeros(y.numel() + 2)

    provider = Provider()
    module = SimpleNamespace(
        providers=[provider],
        prepared_batches=lambda *_args, **_kwargs: [(x, y, sigma)],
    )
    harness = _ParamsHarness()

    assert harness._module_residual_count(module) == y.numel() + 2
    assert provider.seen_sigma is sigma

    # The second call is served by the per-module count cache.
    provider.seen_sigma = None
    assert harness._module_residual_count(module) == y.numel() + 2
    assert provider.seen_sigma is None
