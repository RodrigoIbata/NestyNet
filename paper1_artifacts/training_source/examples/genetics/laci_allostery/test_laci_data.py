# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Focused tests for the self-contained LacI example."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fit_laci import heldout_dose_mask, observed_genetic_algebra
from laci_data import (
    FEATURE_COLUMNS,
    build_encoder,
    condition_summary,
    coordinate_to_dose,
    dose_to_coordinate,
    mutation_components,
    mutation_label,
    prepare_laci_table,
    profile_frame,
    split_by_validation_doses,
)


def source_rows() -> pd.DataFrame:
    rows = []
    labels = (
        ("wt", "WT"),
        ("Q21A", "DNA"),
        ("Q294K", "IND"),
        ("Q21A-Q294K", "DBL"),
    )
    for dose in (0.0, 10.0, 100.0):
        for mutant, mutation_class in labels:
            for replicate in range(2):
                rows.append(
                    {
                        "mutant": mutant,
                        "operator": "O2",
                        "IPTGuM": dose,
                        "repressors": 260.0,
                        "fold_change": 0.1 * replicate + dose / 1000.0,
                        "class": mutation_class,
                    }
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("wt", ("WT", "WT")),
        ("Q21A", ("Q21A", "WT")),
        ("Q294K", ("WT", "Q294K")),
        ("Q21A-Q294K", ("Q21A", "Q294K")),
        ("Q294K-Q21A", ("Q21A", "Q294K")),
    ],
)
def test_mutation_factorization_round_trip(label, expected):
    assert mutation_components(label) == expected
    assert mutation_label(*expected) in {"wt", "Q21A", "Q294K", "Q21A-Q294K"}


def test_prepare_split_and_encode_without_replicate_leakage():
    prepared = prepare_laci_table(source_rows())
    train, validation = split_by_validation_doses(prepared, (10.0,))

    assert set(train["IPTGuM"]) == {0.0, 100.0}
    assert set(validation["IPTGuM"]) == {10.0}
    assert len(validation) == 8
    assert set(validation["mutant"]) == {
        "wt",
        "Q21A",
        "Q294K",
        "Q21A-Q294K",
    }

    encoder = build_encoder()
    encoded_train = encoder.fit_transform(train.loc[:, FEATURE_COLUMNS])
    encoded_validation = encoder.transform(validation.loc[:, FEATURE_COLUMNS])
    assert encoded_train.shape == (16, 11)
    assert encoded_validation.shape == (8, 11)
    assert encoder.continuous_columns_ == (
        "log10_1p_IPTG",
        "log10_repressors",
    )
    assert np.isfinite(encoded_train).all()
    assert np.isfinite(encoded_validation).all()


def test_dose_coordinate_and_profile_frame():
    dose = np.asarray([0.0, 0.1, 10.0, 5000.0])
    coordinate = dose_to_coordinate(dose)
    np.testing.assert_allclose(coordinate_to_dose(coordinate), dose)

    profile = profile_frame(
        coordinate,
        dna_mutation="Q21A",
        inducer_mutation="Q294K",
    )
    assert tuple(profile.columns) == FEATURE_COLUMNS
    assert profile["dna_mutation"].eq("Q21A").all()
    assert profile["inducer_mutation"].eq("Q294K").all()

    np.testing.assert_array_equal(
        heldout_dose_mask(dose, (0.1, 10.0)),
        [False, True, True, False],
    )


def test_condition_summary_preserves_replicate_statistics():
    prepared = prepare_laci_table(source_rows())
    summary = condition_summary(prepared)
    assert len(summary) == 12
    assert summary["n_replicates"].eq(2).all()
    np.testing.assert_allclose(summary["observed_std"], np.sqrt(0.005))
    np.testing.assert_allclose(summary["observed_sem"], 0.05)


def test_observed_genetic_algebra_recovers_known_interaction():
    frame = source_rows()
    effects = {
        "wt": 0.0,
        "Q21A": 0.2,
        "Q294K": 0.3,
        "Q21A-Q294K": 0.7,
    }
    frame["fold_change"] += frame["mutant"].map(effects)
    algebra = observed_genetic_algebra(prepare_laci_table(frame))

    np.testing.assert_allclose(algebra["dna_contrast"], 0.2)
    np.testing.assert_allclose(algebra["inducer_contrast"], 0.3)
    np.testing.assert_allclose(algebra["epistasis"], 0.2)


def test_rejects_unknown_mutation_and_empty_validation_split():
    with pytest.raises(ValueError, match="Unrecognized"):
        mutation_components("NOT-A-LACI-MUTATION")

    prepared = prepare_laci_table(source_rows())
    with pytest.raises(ValueError, match="not present"):
        split_by_validation_doses(prepared, (999.0,))
