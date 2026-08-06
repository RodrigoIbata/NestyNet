# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import pytest
import torch

from nestynet.optimizer.gauss_newton_ops import _fetch_importance_weights
from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin


def test_importance_weights_broadcast_without_changing_scale():
    residual = torch.zeros(5, 3, dtype=torch.float64)
    row_weights = torch.tensor([0.05, 0.25, 1.0, 1.75, 4.0], dtype=torch.float64)
    weights, identity = _fetch_importance_weights(
        {"importance_weights": row_weights},
        residual,
        return_is_identity=True,
    )
    assert identity is False
    assert weights.shape == residual.shape
    assert torch.equal(weights, row_weights[:, None].expand_as(residual))
    assert weights.requires_grad is False

    scalar = _fetch_importance_weights(
        {"importance_weights": torch.tensor(2.5)}, residual
    )
    assert torch.equal(scalar, torch.full_like(residual, 2.5))
    ones, identity = _fetch_importance_weights({}, residual, return_is_identity=True)
    assert identity is True
    assert torch.equal(ones, torch.ones_like(residual))


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (torch.tensor([1.0, -0.1]), "strictly positive"),
        (torch.tensor([1.0, 0.0]), "strictly positive"),
        (torch.tensor([1.0, float("nan")]), "finite"),
        (torch.ones(2, 2), "does not broadcast"),
    ],
)
def test_importance_weights_reject_invalid_values(value, message):
    residual = torch.zeros(2, dtype=torch.float64)
    with pytest.raises(ValueError, match=message):
        _fetch_importance_weights({"importance_weights": value}, residual)


def test_importance_weights_reject_parameter_dependent_values():
    residual = torch.zeros(3, dtype=torch.float64)
    weights = torch.ones(3, dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="parameter-independent"):
        _fetch_importance_weights({"importance_weights": weights}, residual)


class _ComplexUQProvider:
    uses_dataloader = False

    def build_cache(self, _data):
        return {
            "importance_weights": torch.tensor([0.25, 2.0], dtype=torch.float64),
            "target_sigma": torch.tensor([2.0, 0.5], dtype=torch.float64),
        }

    @staticmethod
    def residuals(_cache, _data, track_grad=False):
        del track_grad
        return torch.tensor([1.0 + 2.0j, -3.0 + 4.0j], dtype=torch.complex128)


class _ComplexUQModule:
    weight = 1.0
    dataloader = None

    def __init__(self):
        self.providers = [_ComplexUQProvider()]

    @staticmethod
    def get_data_batch(_batch, *, device):
        del device
        return None, None, None


class _UQHarness(LinearAlgebraMixin):
    robust_loss = None
    robust_scale = "none"
    robust_c = 1.345
    robust_eps = 1e-16

    @staticmethod
    def _sync_eval_params(_modules, _parameters):
        return None

    @staticmethod
    def _distributed_provider_scale(_provider, *, uses_dataloader):
        del uses_dataloader
        return 1.0

    @staticmethod
    def _distributed_reduce_enabled():
        return False


def test_weighted_complex_uq_chisq_uses_squared_magnitudes():
    harness = _UQHarness()
    provider = _ComplexUQProvider()
    cache = provider.build_cache(None)
    residual = provider.residuals(cache, None)
    expected = (
        cache["importance_weights"]
        * (residual / cache["target_sigma"]).abs().square()
    ).sum()

    chisq, observations = harness._uq_chisq_and_nobs(
        [_ComplexUQModule()],
        torch.zeros(1, dtype=torch.complex128),
    )

    assert chisq.dtype == torch.float64
    assert observations == 2
    torch.testing.assert_close(chisq, expected)
