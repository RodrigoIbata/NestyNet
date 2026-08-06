# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PKG = ROOT / "nestynet"


def _is_local_nestynet_module(mod) -> bool:
    try:
        src = Path(getattr(mod, "__file__", "")).resolve()
    except Exception:
        return False
    return src.is_file() and str(src).startswith(str(LOCAL_PKG))


def _load_local_nestynet() -> None:
    """Ensure tests import nestynet from this workspace, not another editable install."""
    root_s = str(ROOT)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)

    existing = sys.modules.get("nestynet")
    if existing is not None and _is_local_nestynet_module(existing):
        return

    # Purge previously-imported external nestynet modules, then load local package explicitly.
    for name in list(sys.modules):
        if name == "nestynet" or name.startswith("nestynet."):
            sys.modules.pop(name, None)

    spec = importlib.util.spec_from_file_location(
        "nestynet",
        LOCAL_PKG / "__init__.py",
        submodule_search_locations=[str(LOCAL_PKG)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not build import spec for local nestynet package at {LOCAL_PKG}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["nestynet"] = module
    spec.loader.exec_module(module)

    if not _is_local_nestynet_module(module):
        src = getattr(module, "__file__", "<unknown>")
        raise RuntimeError(
            f"Tests must use local nestynet from {LOCAL_PKG}; resolved module path is {src}"
        )


_load_local_nestynet()
