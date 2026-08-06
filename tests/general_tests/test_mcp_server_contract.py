# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import pytest

import nestynet.mcp.server as mcp_server
from nestynet.mcp.run_store import RunStore


def test_default_runs_root_env_override(monkeypatch, tmp_path):
    runs_root = tmp_path / "my_mcp_runs"
    monkeypatch.setenv("NESTYNET_MCP_RUNS_ROOT", str(runs_root))

    got = mcp_server._default_runs_root()
    assert got == runs_root.resolve()


def test_default_runs_root_fallback_uses_cwd(monkeypatch, tmp_path):
    monkeypatch.delenv("NESTYNET_MCP_RUNS_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)

    got = mcp_server._default_runs_root()
    assert got == (tmp_path / "results" / "mcp_runs").resolve()


def test_main_errors_cleanly_when_mcp_dependency_missing(monkeypatch):
    monkeypatch.setattr(mcp_server, "FastMCP", None, raising=False)
    monkeypatch.setattr(mcp_server, "_IMPORT_ERROR", RuntimeError("missing-mcp"), raising=False)

    with pytest.raises(SystemExit) as exc_info:
        mcp_server.main()

    msg = str(exc_info.value)
    assert "MCP server dependency missing" in msg
    assert "missing-mcp" in msg


def test_tools_use_store_when_server_available(monkeypatch, tmp_path):
    if getattr(mcp_server, "FastMCP", None) is None:
        pytest.skip("mcp dependency is unavailable in this environment")
    if not all(hasattr(mcp_server, name) for name in ("STORE", "list_runs", "get_run_status", "get_run_metrics")):
        pytest.skip("mcp tools were not bound at import time")

    store = RunStore(tmp_path / "runs")
    run_id = store.create_run(meta={"dataset": "toy.csv"})
    store.write_json(run_id, "metrics.json", {"epoch": 3, "loss": 1.23})

    monkeypatch.setattr(mcp_server, "STORE", store)

    rows = mcp_server.list_runs(limit=10)
    assert len(rows) >= 1
    assert rows[0]["run_id"] == run_id

    status = mcp_server.get_run_status(run_id)
    assert status["run_id"] == run_id
    assert status["meta"]["dataset"] == "toy.csv"

    metrics = mcp_server.get_run_metrics(run_id)
    assert int(metrics["epoch"]) == 3
    assert float(metrics["loss"]) == pytest.approx(1.23)
