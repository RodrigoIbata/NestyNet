# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np

OFFICIAL_ROOT_ENV = "PINNACLE_OFFICIAL_ROOT"


def _dedupe_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for path in paths:
        try:
            resolved = path.expanduser().resolve()
        except FileNotFoundError:
            resolved = path.expanduser().absolute()
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append(resolved)
    return out


def official_root_candidates() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[2]
    env_path = os.environ.get(OFFICIAL_ROOT_ENV, "").strip()
    raw: list[Path] = []
    if env_path:
        raw.append(Path(env_path))
    raw.extend(
        [
            Path("/tmp/PINNacle_official"),
            repo_root.parent / "PINNacle",
            repo_root.parent / "PINNacle_official",
            repo_root / "_external" / "PINNacle",
            repo_root / "_external" / "PINNacle_official",
        ]
    )
    return _dedupe_paths(raw)


def find_official_pinnacle_root() -> Path | None:
    for candidate in official_root_candidates():
        if (candidate / "benchmark.py").is_file() and (candidate / "src" / "pde").is_dir():
            return candidate
    return None


def official_path(*parts: str) -> Path | None:
    root = find_official_pinnacle_root()
    if root is None:
        return None
    path = root.joinpath(*parts)
    return path if path.exists() else None


def official_ref_path(filename: str) -> Path | None:
    return official_path("ref", filename)


def load_official_ref_array(filename: str) -> np.ndarray:
    path = official_ref_path(filename)
    if path is None:
        raise FileNotFoundError(
            f"Could not locate official PINNacle ref asset {filename!r}. "
            f"Set {OFFICIAL_ROOT_ENV} or clone the official repo to /tmp/PINNacle_official."
        )
    return np.loadtxt(path, comments="%").astype(np.float32)


def parse_comsol_time_header(path: str | Path) -> np.ndarray:
    ref_path = Path(path)
    pattern = re.compile(r"t=([-+0-9.eE]+)")
    with ref_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("%") or "t=" not in line:
                continue
            matches = [float(token) for token in pattern.findall(line)]
            if matches:
                return np.asarray(matches, dtype=np.float32)
    raise ValueError(f"Could not parse COMSOL time header from {ref_path}")


def load_official_comsol_time_table(filename: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = official_ref_path(filename)
    if path is None:
        raise FileNotFoundError(
            f"Could not locate official PINNacle ref asset {filename!r}. "
            f"Set {OFFICIAL_ROOT_ENV} or clone the official repo to /tmp/PINNacle_official."
        )
    data = np.loadtxt(path, comments="%").astype(np.float32)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Expected a COMSOL time table with at least 2 columns in {path}")
    times = parse_comsol_time_header(path)
    values = data[:, 1:]
    if values.shape[1] != times.shape[0]:
        raise ValueError(
            f"Time header length {times.shape[0]} does not match value columns {values.shape[1]} for {path}"
        )
    return data[:, :1], times, values


def load_official_comsol_grid_table(
    filename: str,
    *,
    spatial_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = official_ref_path(filename)
    if path is None:
        raise FileNotFoundError(
            f"Could not locate official PINNacle ref asset {filename!r}. "
            f"Set {OFFICIAL_ROOT_ENV} or clone the official repo to /tmp/PINNacle_official."
        )
    data = np.loadtxt(path, comments="%").astype(np.float32)
    if data.ndim != 2 or data.shape[1] <= int(spatial_dim):
        raise ValueError(
            f"Expected a COMSOL grid table with at least {int(spatial_dim) + 1} columns in {path}"
        )
    times = parse_comsol_time_header(path)
    coords = data[:, :spatial_dim]
    values = data[:, spatial_dim:]
    if values.shape[1] != times.shape[0]:
        raise ValueError(
            f"Time header length {times.shape[0]} does not match value columns {values.shape[1]} for {path}"
        )
    return coords, times, values


def official_repo_status() -> dict[str, object]:
    root = find_official_pinnacle_root()
    return {
        "root": None if root is None else str(root),
        "env_var": OFFICIAL_ROOT_ENV,
        "candidates": [str(path) for path in official_root_candidates()],
        "available": root is not None,
    }
