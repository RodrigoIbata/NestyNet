# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.optimizer.predictive_lm.core import LMCoreMixin


class _Logger:
    def __init__(self) -> None:
        self.info_messages: list[str] = []

    def info(self, msg: str) -> None:
        self.info_messages.append(str(msg))


class _DummyOpt(LMCoreMixin):
    def __init__(self) -> None:
        self.acceptance_early_stop_enable = True
        self.acceptance_loss_cache_enable = True
        self.acceptance_loss_cache_max_entries = 64
        self._acceptance_loss_cache = {}
        self.state = {}
        self.logger = _Logger()
        self.accum_calls = 0
        self.sync_calls = 0
        self.last_early_stop_arg = None

    def accum_f_sq(self, modules, p_vec, *, max_batches=None, early_stop_above=None):
        self.accum_calls += 1
        self.last_early_stop_arg = early_stop_above
        return torch.tensor(1.0, dtype=torch.float64)

    def _sync_eval_params(self, modules, p_vec):
        self.sync_calls += 1


def test_early_stop_bypasses_cache_when_runtime_enabled(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    opt = _DummyOpt()
    modules = [object()]
    p_vec = torch.tensor([1.0], dtype=torch.float64)

    _ = opt._accum_f_sq_cached(modules, p_vec, early_stop_above=5.0)
    _ = opt._accum_f_sq_cached(modules, p_vec, early_stop_above=5.0)

    assert opt.accum_calls == 2
    assert opt.last_early_stop_arg == 5.0
    assert opt.state.get("acceptance_loss_cache_hits_total", 0) == 0
    assert opt.state.get("acceptance_loss_cache_miss_total", 0) == 0


def test_distributed_fallback_uses_cache_and_logs_once(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    opt = _DummyOpt()
    modules = [object()]
    p_vec = torch.tensor([1.0], dtype=torch.float64)

    _ = opt._accum_f_sq_cached(modules, p_vec, early_stop_above=5.0)
    _ = opt._accum_f_sq_cached(modules, p_vec, early_stop_above=5.0)

    assert opt.accum_calls == 1
    assert opt.sync_calls == 1
    assert opt.last_early_stop_arg is None
    assert opt.state.get("acceptance_loss_cache_miss_total", 0) == 1
    assert opt.state.get("acceptance_loss_cache_hits_total", 0) == 1
    assert opt.state.get("acceptance_early_stop_disabled_distributed_noted", False) is True
    assert len(opt.logger.info_messages) == 1
