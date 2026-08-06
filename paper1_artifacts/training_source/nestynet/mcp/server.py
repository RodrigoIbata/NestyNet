# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .run_store import RunStore

try:
    from mcp.server.fastmcp import FastMCP
except Exception as exc:
    FastMCP = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _default_runs_root() -> Path:
    root = os.environ.get("NESTYNET_MCP_RUNS_ROOT", "").strip()
    if root:
        return Path(root).expanduser().resolve()
    return (Path.cwd() / "results" / "mcp_runs").resolve()


if FastMCP is not None:
    mcp = FastMCP("NestyNet Runs")
    STORE = RunStore(_default_runs_root())

    def _json(v: Any) -> str:
        return json.dumps(v, indent=2, sort_keys=True)

    def _resolve(run_id: str) -> str:
        return STORE.resolve_run_id(run_id)

    @mcp.tool()
    def list_runs(limit: int = 20) -> list[dict[str, Any]]:
        """List recent runs and their current status."""
        return STORE.list_runs(limit=max(1, min(int(limit), 200)))

    @mcp.tool()
    def get_run_status(run_id: str = "latest") -> dict[str, Any]:
        """Get status.json for a run (or latest)."""
        rid = _resolve(run_id)
        data = STORE.read_json(rid, "status.json", default={}) or {}
        if not data:
            raise ValueError(f"status.json not found for run_id={rid}")
        return data

    @mcp.tool()
    def get_run_metrics(run_id: str = "latest") -> dict[str, Any]:
        """Get metrics.json for a run (or latest)."""
        rid = _resolve(run_id)
        data = STORE.read_json(rid, "metrics.json", default={}) or {}
        if not data:
            raise ValueError(f"metrics.json not found for run_id={rid}")
        return data

    @mcp.tool()
    def get_run_config(run_id: str = "latest") -> dict[str, Any]:
        """Get config.json for a run (or latest)."""
        rid = _resolve(run_id)
        data = STORE.read_json(rid, "config.json", default={}) or {}
        if not data:
            raise ValueError(f"config.json not found for run_id={rid}")
        return data

    @mcp.tool()
    def get_canonical_metrics(run_id: str = "latest") -> dict[str, Any]:
        """Get canonical_metrics.json for a run (or latest)."""
        rid = _resolve(run_id)
        data = STORE.read_json(rid, "canonical_metrics.json", default={}) or {}
        if not data:
            raise ValueError(f"canonical_metrics.json not found for run_id={rid}")
        return data

    @mcp.tool()
    def get_run_summary(run_id: str = "latest") -> str:
        """Get summary.md for a run (or latest)."""
        rid = _resolve(run_id)
        text = STORE.read_text(rid, "summary.md", default="")
        if not text:
            raise ValueError(f"summary.md not found for run_id={rid}")
        return text

    @mcp.tool()
    def get_loss_history(run_id: str = "latest") -> str:
        """Get CSV loss history for a run as plain text."""
        rid = _resolve(run_id)
        text = STORE.read_text(rid, "loss_history.csv", default="")
        if not text:
            raise ValueError(f"loss_history.csv not found for run_id={rid}")
        return text

    @mcp.resource("run://catalog")
    def run_catalog_resource() -> str:
        return _json({"runs_root": str(STORE.root), "runs": STORE.list_runs(limit=50)})

    @mcp.resource("run://latest/status")
    def run_latest_status_resource() -> str:
        return _json(get_run_status("latest"))

    @mcp.resource("run://latest/metrics")
    def run_latest_metrics_resource() -> str:
        return _json(get_run_metrics("latest"))

    @mcp.resource("run://latest/config")
    def run_latest_config_resource() -> str:
        return _json(get_run_config("latest"))

    @mcp.resource("run://latest/canonical_metrics")
    def run_latest_canonical_metrics_resource() -> str:
        return _json(get_canonical_metrics("latest"))

    @mcp.resource("run://latest/summary")
    def run_latest_summary_resource() -> str:
        return get_run_summary("latest")

    @mcp.resource("run://{run_id}/status")
    def run_status_resource(run_id: str) -> str:
        return _json(get_run_status(run_id))

    @mcp.resource("run://{run_id}/metrics")
    def run_metrics_resource(run_id: str) -> str:
        return _json(get_run_metrics(run_id))

    @mcp.resource("run://{run_id}/config")
    def run_config_resource(run_id: str) -> str:
        return _json(get_run_config(run_id))

    @mcp.resource("run://{run_id}/canonical_metrics")
    def run_canonical_metrics_resource(run_id: str) -> str:
        return _json(get_canonical_metrics(run_id))

    @mcp.resource("run://{run_id}/summary")
    def run_summary_resource(run_id: str) -> str:
        return get_run_summary(run_id)


def main() -> None:
    if FastMCP is None:
        raise SystemExit(
            "MCP server dependency missing. Install with: pip install 'mcp>=1.0'. "
            f"Import error: {_IMPORT_ERROR!r}"
        )
    mcp.run()


if __name__ == "__main__":
    main()
