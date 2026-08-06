# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import dataclasses
import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def to_jsonable(obj: Any) -> Any:
    """Convert common Python/torch/dataclass objects into JSON-safe values."""
    if dataclasses.is_dataclass(obj):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj

    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return to_jsonable(item())
        except Exception:
            pass

    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        try:
            return to_jsonable(tolist())
        except Exception:
            pass

    return str(obj)


class RunStore:
    """
    Filesystem-backed run artifact store for GUI + MCP integration.

    Layout:
      root/
        latest.json
        <run_id>/
          status.json
          config.json
          metrics.json
          summary.md
          loss_history.csv
          model.pt
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def make_run_id(self, prefix: str = "run") -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        token = secrets.token_hex(3)
        return f"{prefix}-{stamp}-{token}"

    def run_dir(self, run_id: str) -> Path:
        self._validate_run_id(run_id)
        return self.root / run_id

    def artifact_path(self, run_id: str, filename: str) -> Path:
        run_dir = self.run_dir(run_id).resolve()
        rel = Path(str(filename))
        if str(filename).strip() == "":
            raise ValueError("filename must be non-empty")
        if rel.is_absolute():
            raise ValueError(f"filename must be relative, got absolute path: {filename!r}")
        path = (run_dir / rel).resolve()
        try:
            path.relative_to(run_dir)
        except ValueError as exc:
            raise ValueError(f"filename escapes run directory: {filename!r}") from exc
        return path

    def create_run(self, *, meta: dict[str, Any] | None = None, run_id: str | None = None) -> str:
        rid = run_id or self.make_run_id()
        run_dir = self.run_dir(rid)
        run_dir.mkdir(parents=True, exist_ok=True)
        now = utc_now_iso()
        status = {
            "run_id": rid,
            "state": "running",
            "created_at": now,
            "updated_at": now,
            "stage": "created",
            "message": "Run created",
            "progress": 0.0,
            "meta": to_jsonable(meta or {}),
        }
        self.write_json(rid, "status.json", status)
        self.set_latest(rid)
        return rid

    def set_latest(self, run_id: str) -> None:
        self._validate_run_id(run_id)
        payload = {"run_id": run_id, "updated_at": utc_now_iso()}
        self._atomic_write_json(self.root / "latest.json", payload)

    def latest_run_id(self) -> str:
        path = self.root / "latest.json"
        data = self._read_json(path)
        rid = str(data.get("run_id", "")).strip()
        self._validate_run_id(rid)
        return rid

    def resolve_run_id(self, run_id: str | None) -> str:
        rid = (run_id or "latest").strip()
        if rid == "latest":
            return self.latest_run_id()
        self._validate_run_id(rid)
        return rid

    def update_status(self, run_id: str, **fields: Any) -> dict[str, Any]:
        rid = self.resolve_run_id(run_id)
        path = self.artifact_path(rid, "status.json")
        data = self._read_json(path)
        data.update(to_jsonable(fields))
        data["run_id"] = rid
        data["updated_at"] = utc_now_iso()
        self._atomic_write_json(path, data)
        return data

    def finish_run(self, run_id: str, *, success: bool, message: str | None = None, **fields: Any) -> dict[str, Any]:
        state = "done" if success else "failed"
        update = dict(fields)
        update["state"] = state
        update["ended_at"] = utc_now_iso()
        update["stage"] = "complete"
        if message is not None:
            update["message"] = str(message)
        return self.update_status(run_id, **update)

    def write_json(self, run_id: str, filename: str, payload: Any) -> None:
        rid = self.resolve_run_id(run_id)
        path = self.artifact_path(rid, filename)
        self._atomic_write_json(path, to_jsonable(payload))

    def write_text(self, run_id: str, filename: str, text: str) -> None:
        rid = self.resolve_run_id(run_id)
        path = self.artifact_path(rid, filename)
        self._atomic_write_text(path, text)

    def read_json(self, run_id: str, filename: str, default: Any = None) -> Any:
        rid = self.resolve_run_id(run_id)
        path = self.artifact_path(rid, filename)
        try:
            return self._read_json(path)
        except Exception:
            return default

    def read_text(self, run_id: str, filename: str, default: str = "") -> str:
        rid = self.resolve_run_id(run_id)
        path = self.artifact_path(rid, filename)
        try:
            return path.read_text(encoding="utf-8")
        except Exception:
            return default

    def list_runs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, int(limit))
        rows: list[dict[str, Any]] = []
        for run_dir in sorted(
            (p for p in self.root.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            rid = run_dir.name
            if not _RUN_ID_RE.match(rid):
                continue
            status = self.read_json(rid, "status.json", default={}) or {}
            metrics = self.read_json(rid, "metrics.json", default={}) or {}
            rows.append(
                {
                    "run_id": rid,
                    "state": status.get("state"),
                    "stage": status.get("stage"),
                    "updated_at": status.get("updated_at"),
                    "created_at": status.get("created_at"),
                    "message": status.get("message"),
                    "progress": status.get("progress"),
                    "epoch": metrics.get("epoch"),
                    "loss": metrics.get("loss"),
                    "val_loss": metrics.get("val_loss"),
                }
            )
            if len(rows) >= limit:
                break
        return rows

    def _validate_run_id(self, run_id: str) -> None:
        if not run_id:
            raise ValueError("run_id must be non-empty")
        if not _RUN_ID_RE.match(run_id):
            raise ValueError(f"invalid run_id: {run_id!r}")

    def _atomic_write_text(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)

    def _atomic_write_json(self, path: Path, payload: Any) -> None:
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        self._atomic_write_text(path, text)

    def _read_json(self, path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))
