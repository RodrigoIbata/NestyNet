# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from dataclasses import dataclass

from benchmark_registry import CASE_SPECS, CaseSpec, case_lookup


@dataclass(frozen=True)
class PolishSpec:
    case_name: str
    adam_prefix_epochs: int
    adam_continue_epochs: int
    lm_polish_epochs: int
    env_overrides: dict[str, str] | None = None


POLISH_SPECS: tuple[PolishSpec, ...] = (
    PolishSpec("Burgers1d", adam_prefix_epochs=200, adam_continue_epochs=200, lm_polish_epochs=120),
    PolishSpec(
        "PNd",
        adam_prefix_epochs=200,
        adam_continue_epochs=200,
        lm_polish_epochs=200,
        env_overrides={
            "PINNACLE_POISSON_ND_MODEL_SCALE": "0.18",
        },
    ),
    PolishSpec("Poisson2d-C", adam_prefix_epochs=300, adam_continue_epochs=300, lm_polish_epochs=150),
    PolishSpec("Heat2d-MS", adam_prefix_epochs=300, adam_continue_epochs=300, lm_polish_epochs=150),
    PolishSpec("Heat2d-VC", adam_prefix_epochs=300, adam_continue_epochs=300, lm_polish_epochs=150),
    PolishSpec("HNd", adam_prefix_epochs=300, adam_continue_epochs=300, lm_polish_epochs=150),
    PolishSpec("KS", adam_prefix_epochs=120, adam_continue_epochs=120, lm_polish_epochs=120),
    PolishSpec("Wave1d-C", adam_prefix_epochs=250, adam_continue_epochs=250, lm_polish_epochs=125),
)


def polish_lookup() -> dict[str, PolishSpec]:
    return {spec.case_name: spec for spec in POLISH_SPECS}


def resolve_polish_specs(requested: list[str] | None) -> list[tuple[CaseSpec, PolishSpec]]:
    if not requested or any(item.lower() == "all" for item in requested):
        wanted = [spec.case_name for spec in POLISH_SPECS]
    else:
        lookup = case_lookup()
        wanted = []
        seen: set[str] = set()
        for item in requested:
            key = "".join(ch for ch in item.lower() if ch.isalnum())
            if key not in lookup:
                valid = ", ".join(spec.case_name for spec in CASE_SPECS)
                raise KeyError(f"Unknown PINNacle case {item!r}. Valid cases: {valid}")
            case_name = lookup[key].case_name
            if case_name in seen:
                continue
            seen.add(case_name)
            wanted.append(case_name)

    reg = polish_lookup()
    pairs: list[tuple[CaseSpec, PolishSpec]] = []
    unsupported: list[str] = []
    spec_map = {spec.case_name: spec for spec in CASE_SPECS}
    for case_name in wanted:
        polish = reg.get(case_name)
        if polish is None:
            unsupported.append(case_name)
            continue
        pairs.append((spec_map[case_name], polish))
    if unsupported:
        supported = ", ".join(spec.case_name for spec in POLISH_SPECS)
        raise KeyError(
            f"Cases do not yet expose the strict Adam-continue vs Adam->LM protocol: {', '.join(unsupported)}. "
            f"Currently supported: {supported}"
        )
    return pairs
