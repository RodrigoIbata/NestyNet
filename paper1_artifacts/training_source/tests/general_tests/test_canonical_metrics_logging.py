# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import json

import torch

from nestynet.nets.g_model import G_Model
from nestynet.training_utils.trainer import IncrementalTrainer


class _Wrapper(torch.nn.Module):
    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x):
        return self.base_model(x)


class _DummyOpt:
    def __init__(self, params):
        self.params = list(params)
        self.residual_modules = []
        self.state = {}
        self.lam0 = 1.0

    def state_dict(self):
        return {"dummy": 1}

    def load_state_dict(self, _state):
        return None

    def accum_f_sq(self, _modules, _p, *, max_batches=None, early_stop_above=None):
        _ = max_batches, early_stop_above
        return torch.tensor(0.0)


def _make_toy_model(num_segments: int = 3) -> G_Model:
    return G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=num_segments,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
        seg_width=3,
    )


def _make_toy_data(n: int = 128):
    x = torch.randn(n, 2, dtype=torch.float64)
    y = (1.5 * x[:, 0] - 0.75 * x[:, 1] + 0.2).unsqueeze(1)
    return x, y


def test_canonical_init_greedy_logs_delta_and_energy():
    torch.manual_seed(0)
    model = _make_toy_model(num_segments=3)
    x, y = _make_toy_data(n=96)

    info = model.canonical_init_greedy(
        x,
        y,
        segments=[0, 1, 2],
        affine_first=True,
        collect_metrics=True,
    )

    metrics = info["_canonical_metrics"]
    assert int(metrics["segment_count"]) == 3
    assert len(metrics["segments"]) == 3
    assert float(metrics["objective_post"]) <= float(metrics["objective_pre"]) + 1e-9
    assert float(metrics["delta_total"]) >= -1e-9

    for row in metrics["segments"]:
        assert "delta_s" in row
        assert "E_s" in row
        assert float(row["E_s"]) >= 0.0
        assert isinstance(row["E_s_per_output"], list)


def test_trainer_persists_canonical_metrics(tmp_path):
    torch.manual_seed(1)
    base_model = _make_toy_model(num_segments=2)
    model = _Wrapper(base_model)
    opt = _DummyOpt(model.parameters())

    ckpt = tmp_path / "toy_checkpoint.pt"
    cfg = {
        "checkpoint_path": str(ckpt),
        "load_checkpoint": False,
        "Epochs_LM": 1,
        "incremental_training": False,
        "num_segments": 2,
    }
    trainer = IncrementalTrainer(model=model, lm_optimizer=opt, config=cfg, device=torch.device("cpu"))

    x, y = _make_toy_data(n=64)
    canonical_info = base_model.canonical_init_greedy(
        x,
        y,
        segments=[0, 1],
        affine_first=True,
        collect_metrics=True,
    )
    trainer._record_canonical_metrics_event(
        phase=0,
        subphase="StandardInit",
        scope="all_active",
        segments_requested=[0, 1],
        canonical_info=canonical_info,
    )

    assert len(trainer.canonical_metrics) == 1

    metrics_path = tmp_path / "toy_checkpoint.canonical_metrics.json"
    assert metrics_path.exists()
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert int(payload["summary"]["event_count"]) == 1
    assert int(payload["summary"]["segment_count"]) == 2

    trainer._save_checkpoint()
    ckpt_payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    assert "canonical_metrics" in ckpt_payload
    assert len(ckpt_payload["canonical_metrics"]) == 1
