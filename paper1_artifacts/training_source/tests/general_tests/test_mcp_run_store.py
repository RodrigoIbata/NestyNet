# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest

from nestynet.mcp.run_store import RunStore


def test_run_store_create_update_finish(tmp_path):
    store = RunStore(tmp_path / "runs")
    rid = store.create_run(meta={"dataset": "toy.csv"})

    status0 = store.read_json(rid, "status.json")
    assert status0["run_id"] == rid
    assert status0["state"] == "running"
    assert status0["meta"]["dataset"] == "toy.csv"

    store.write_json(rid, "config.json", {"lam0": 100.0})
    store.write_json(rid, "metrics.json", {"epoch": 3, "loss": 1.23})
    store.write_text(rid, "summary.md", "# Summary\nok\n")

    status1 = store.update_status(rid, stage="training", progress=0.5, epoch=3)
    assert status1["stage"] == "training"
    assert float(status1["progress"]) == pytest.approx(0.5)
    assert int(status1["epoch"]) == 3

    status2 = store.finish_run(rid, success=True, message="done", final_loss=1.23)
    assert status2["state"] == "done"
    assert status2["message"] == "done"
    assert float(status2["final_loss"]) == pytest.approx(1.23)

    assert store.latest_run_id() == rid

    rows = store.list_runs(limit=10)
    assert len(rows) == 1
    assert rows[0]["run_id"] == rid
    assert rows[0]["state"] == "done"
    assert int(rows[0]["epoch"]) == 3


def test_run_store_rejects_bad_run_id(tmp_path):
    store = RunStore(tmp_path / "runs")
    with pytest.raises(ValueError):
        store.resolve_run_id("../bad")


def test_run_store_rejects_path_traversal_in_filename(tmp_path):
    store = RunStore(tmp_path / "runs")
    rid = store.create_run(run_id="run-1")
    with pytest.raises(ValueError, match="escapes run directory"):
        store.write_text(rid, "../escaped.txt", "hi")


def test_run_store_allows_nested_paths_within_run_dir(tmp_path):
    store = RunStore(tmp_path / "runs")
    rid = store.create_run(run_id="run-1")
    store.write_text(rid, "artifacts/summary.txt", "ok")
    got = store.read_text(rid, "artifacts/summary.txt")
    assert got == "ok"
