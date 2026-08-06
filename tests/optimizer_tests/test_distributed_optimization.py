# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import pytest
import torch

from nestynet.optimizer.gauss_newton_ops import compute_total_loss
from nestynet.optimizer.predictive_lm.core import LMCoreMixin


class _Logger:
    def __init__(self) -> None:
        self.info_messages: list[str] = []

    def info(self, msg: str) -> None:
        self.info_messages.append(str(msg))


class _DummyOpt(LMCoreMixin):
    def __init__(self, distributed_mode: str):
        self.distributed_mode = distributed_mode
        self.scale_stateless_providers = True
        self.acceptance_early_stop_enable = True
        self.state = {}
        self.logger = _Logger()
        self.robust_loss = None
        self.robust_c = 1.345
        self.vtiny = 1e-16


class _DummyProvider:
    def __init__(self, *, uses_dataloader: bool = False):
        self.uses_dataloader = bool(uses_dataloader)

    def build_cache(self, _batch):
        return {}

    def residuals(self, _cache, _xy):
        # With L2, this contributes exactly 1.0 to total loss.
        return torch.ones(4, dtype=torch.float64)


class _DummyResidualModule:
    def __init__(self, parent: _DummyOpt, *, uses_dataloader: bool = False):
        self._parent = parent
        self.providers = [_DummyProvider(uses_dataloader=uses_dataloader)]
        self.dataloader = None
        self.weight = 1.0


def _run_total_loss(
    opt: _DummyOpt,
    *,
    early_stop_above: float | None = None,
    uses_dataloader: bool = False,
) -> torch.Tensor:
    rm = _DummyResidualModule(opt, uses_dataloader=uses_dataloader)
    return compute_total_loss(
        [rm],
        dtype=torch.float64,
        device=torch.device("cpu"),
        early_stop_above=early_stop_above,
    )


def test_distributed_mode_none_forces_single_process_path(monkeypatch):
    calls = {"all_reduce": 0}

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def _fake_all_reduce(_tensor, op=None):
        _ = op
        calls["all_reduce"] += 1

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    opt = _DummyOpt(distributed_mode="none")
    total = _run_total_loss(opt, early_stop_above=None)

    assert opt._distributed_is_initialized() is False
    assert opt._distributed_reduce_enabled() is False
    assert total.item() == pytest.approx(1.0)
    assert calls["all_reduce"] == 0


def test_distributed_mode_data_uses_collectives_when_initialized(monkeypatch):
    calls = {"all_reduce": 0}

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def _fake_all_reduce(_tensor, op=None):
        _ = op
        calls["all_reduce"] += 1

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    opt = _DummyOpt(distributed_mode="data")
    total = _run_total_loss(opt, early_stop_above=0.25)

    # Early-stop must be disabled to keep collectives aligned.
    assert opt.state.get("acceptance_early_stop_disabled_distributed_noted", False) is True
    assert opt.state.get("acceptance_early_stop_hits_iter", 0) == 0
    assert total.item() == pytest.approx(1.0)
    assert calls["all_reduce"] == 1


def test_distributed_mode_data_without_dist_init_skips_collectives(monkeypatch):
    calls = {"all_reduce": 0}

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    def _fake_all_reduce(_tensor, op=None):
        _ = op
        calls["all_reduce"] += 1

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    opt = _DummyOpt(distributed_mode="data")
    total = _run_total_loss(opt, early_stop_above=0.25)

    # Dist mode is configured, but runtime is not initialized yet: no collectives.
    assert opt.state.get("distributed_mode_data_not_initialized_noted", False) is True
    # In this state we still allow early-stop because no collectives are in flight.
    assert opt.state.get("acceptance_early_stop_hits_iter", 0) == 1
    assert opt.state.get("acceptance_early_stop_disabled_distributed_noted", False) is False
    assert total.item() == pytest.approx(1.0)
    assert calls["all_reduce"] == 0


def test_stateless_provider_scaling_keeps_total_invariant_under_allreduce(monkeypatch):
    calls = {"all_reduce": 0}
    world_size = 4

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)

    def _fake_all_reduce(tensor, op=None):
        _ = op
        calls["all_reduce"] += 1
        tensor.mul_(world_size)

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    opt = _DummyOpt(distributed_mode="data")
    opt.scale_stateless_providers = True
    total = _run_total_loss(opt, uses_dataloader=False)

    assert total.item() == pytest.approx(1.0)
    assert calls["all_reduce"] == 1


def test_stateless_provider_scaling_can_be_disabled(monkeypatch):
    calls = {"all_reduce": 0}
    world_size = 4

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)

    def _fake_all_reduce(tensor, op=None):
        _ = op
        calls["all_reduce"] += 1
        tensor.mul_(world_size)

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    opt = _DummyOpt(distributed_mode="data")
    opt.scale_stateless_providers = False
    total = _run_total_loss(opt, uses_dataloader=False)

    assert total.item() == pytest.approx(float(world_size))
    assert calls["all_reduce"] == 1
