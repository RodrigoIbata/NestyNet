# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AblationVariant:
    variant_id: str
    label: str
    description: str
    suffix_env_overrides: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AblationStudy:
    study_id: str
    label: str
    description: str
    default_cases: tuple[str, ...]
    variants: tuple[AblationVariant, ...]
    blocked_reason: str | None = None

    @property
    def runnable(self) -> bool:
        return self.blocked_reason is None


BASELINE = AblationVariant(
    variant_id="baseline",
    label="Baseline",
    description="Current benchmark configuration with no extra overrides.",
)


STUDIES: tuple[AblationStudy, ...] = (
    AblationStudy(
        study_id="segmentation",
        label="Segment Count",
        description=(
            "Measure how much segmented structure matters by collapsing to one segment "
            "or increasing segment count on representative scalar benchmark cases."
        ),
        default_cases=("Burgers1d", "Poisson2d-C", "Heat2d-MS", "Wave1d-C", "PNd"),
        variants=(
            BASELINE,
            AblationVariant(
                variant_id="single_segment",
                label="1 Segment",
                description="Force a single segment to remove most segmented-structure capacity.",
                suffix_env_overrides={"NUM_SEGMENTS": "1"},
            ),
            AblationVariant(
                variant_id="many_segments",
                label="20 Segments",
                description="Increase segment count above the current default.",
                suffix_env_overrides={"NUM_SEGMENTS": "20"},
            ),
        ),
    ),
    AblationStudy(
        study_id="collocation",
        label="Collocation Density",
        description=(
            "Measure sensitivity to collocation and boundary sampling density on representative "
            "scalar benchmark cases."
        ),
        default_cases=("Burgers1d", "Poisson2d-C", "Heat2d-MS", "Wave1d-C", "PNd"),
        variants=(
            BASELINE,
            AblationVariant(
                variant_id="low_collocation",
                label="Low Collocation",
                description="Reduce interior and boundary sampling counts below the baseline.",
                suffix_env_overrides={"COLL": "256", "N_BC": "128", "N_IC": "128", "N_VAL": "256"},
            ),
            AblationVariant(
                variant_id="high_collocation",
                label="High Collocation",
                description="Increase interior and boundary sampling counts above the baseline.",
                suffix_env_overrides={"COLL": "4096", "N_BC": "2048", "N_IC": "2048", "N_VAL": "4096"},
            ),
        ),
    ),
    AblationStudy(
        study_id="warmup",
        label="Warmup",
        description=(
            "Measure the effect of warmup pretraining on the subset of PINNacle scripts that "
            "currently expose a warmup schedule."
        ),
        default_cases=("Burgers1d", "Burgers2d", "GS", "KS"),
        variants=(
            BASELINE,
            AblationVariant(
                variant_id="no_warmup",
                label="No Warmup",
                description="Disable warmup pretraining completely.",
                suffix_env_overrides={"WARMUP_EPOCHS": "0"},
            ),
        ),
    ),
    AblationStudy(
        study_id="provider_path",
        label="Analytic vs Autograd Provider Path",
        description=(
            "Compare the native analytic PDE path against the full-parameter autograd fallback "
            "path on the same benchmark definitions."
        ),
        default_cases=("Burgers2d", "GS", "NS2d-C"),
        variants=(BASELINE,),
        blocked_reason=(
            "Not yet runnable as a fair within-case ablation: the codebase does not currently "
            "provide both analytic and autograd implementations for the same coupled-system cases."
        ),
    ),
)


def study_lookup() -> dict[str, AblationStudy]:
    return {study.study_id: study for study in STUDIES}


def resolve_studies(requested: list[str] | None, *, include_blocked: bool = False) -> list[AblationStudy]:
    if not requested or any(item == "all" for item in requested):
        return [study for study in STUDIES if include_blocked or study.runnable]
    lookup = study_lookup()
    out: list[AblationStudy] = []
    seen: set[str] = set()
    for item in requested:
        if item not in lookup:
            valid = ", ".join(study.study_id for study in STUDIES)
            raise KeyError(f"Unknown ablation study {item!r}. Valid studies: {valid}")
        study = lookup[item]
        if not include_blocked and not study.runnable:
            continue
        if study.study_id in seen:
            continue
        seen.add(study.study_id)
        out.append(study)
    return out


def resolve_variants(study: AblationStudy, requested: list[str] | None) -> list[AblationVariant]:
    if not requested or any(item == "all" for item in requested):
        return list(study.variants)
    lookup = {variant.variant_id: variant for variant in study.variants}
    out: list[AblationVariant] = []
    seen: set[str] = set()
    for item in requested:
        if item not in lookup:
            valid = ", ".join(variant.variant_id for variant in study.variants)
            raise KeyError(f"Unknown ablation variant {item!r} for study {study.study_id!r}. Valid variants: {valid}")
        variant = lookup[item]
        if variant.variant_id in seen:
            continue
        seen.add(variant.variant_id)
        out.append(variant)
    return out
