# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path

from nestynet.optimizer.config import LMConfig

ROOT = Path(__file__).resolve().parents[2]


def _optimizer_runtime_copy_names() -> set[str]:
    tree = ast.parse((ROOT / "nestynet/optimizer/predictive_lm/main.py").read_text(encoding="utf-8"))
    copied: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        if not isinstance(node.target, ast.Name) or node.target.id != "name":
            continue
        if not isinstance(node.iter, ast.Tuple):
            continue
        has_runtime_setattr = False
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            if not isinstance(child.func, ast.Name) or child.func.id != "setattr":
                continue
            args = child.args
            if (
                len(args) == 3
                and isinstance(args[0], ast.Name)
                and args[0].id == "self"
                and isinstance(args[1], ast.Name)
                and args[1].id == "name"
                and isinstance(args[2], ast.Subscript)
                and isinstance(args[2].value, ast.Name)
                and args[2].value.id == "opts"
            ):
                has_runtime_setattr = True
                break
        if not has_runtime_setattr:
            continue
        for elt in node.iter.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                copied.add(elt.value)
    return copied


def test_all_lmconfig_spla_fields_are_copied_to_optimizer_runtime():
    config_spla_fields = {field.name for field in fields(LMConfig) if field.name.startswith("spla_")}
    copied = _optimizer_runtime_copy_names()

    assert config_spla_fields - copied == set()
