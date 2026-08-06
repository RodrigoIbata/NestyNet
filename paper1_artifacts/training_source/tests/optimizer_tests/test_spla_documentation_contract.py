# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _read_internal_planning_doc(relative: str) -> str:
    path = ROOT / relative
    if not path.is_file() and (ROOT / "paper1_artifacts").is_dir():
        pytest.skip(f"optional internal planning document not included: {relative}")
    return path.read_text(encoding="utf-8")


def test_spla_user_guide_declares_claim_categories():
    text = _read("docs/source/user_guide/spla.rst")

    for phrase in (
        "Claim categories",
        "Theorem-backed SPLA",
        "Dense-oracle validation",
        "Exact-B baseline",
        "Heuristic or fallback",
        "Unsupported",
        "dense_oracle_*",
        "spla_certified_label_ok",
        "--campaign-report auto",
    ):
        assert phrase in text

    for route in (
        "certified_block_base",
        "exact_block_base",
        "dense_oracle_*",
        "analytic_collision_balancing",
        "analytic_collision_recycled_balancing",
        "generic_ritz_balancing",
        "generic_ritz_balancing_retry",
        "heuristic_block_base_fallback",
        "cost_skipped_block_base",
        "geometry_preflight_plain_pcg",
    ):
        assert route in text


def test_pr_j_campaign_artifact_records_promotion_rule():
    text = _read_internal_planning_doc("docs/planning/spla_benchmark_campaign.md")

    for phrase in (
        "SPLA Benchmark Campaign Contract",
        "--frozen-lm-assertions strict",
        "--campaign-report auto",
        "Current Strict Smoke",
        "Promotion Rule",
        "wall-clock SPLA speed claim",
    ):
        assert phrase in text

    for fixture in (
        "exact_coincident",
        "near_coincident",
        "opposed_mirror",
        "broad_ritz",
        "high_damping_release",
    ):
        assert fixture in text


def test_pr_plan_marks_lettered_j_implemented():
    text = _read_internal_planning_doc("docs/planning/spla_hinge_coarse_pr_plan.md")

    assert "Status of lettered J: implemented" in text
    assert "docs/planning/spla_benchmark_campaign.md" in text
    assert "theorem-backed SPLA rows" in text
    assert "dense-oracle validation rows" in text
    assert "heuristic/fallback" in text
