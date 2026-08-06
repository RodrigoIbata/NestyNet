# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Data preparation helpers for the LacI mixed-input example."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DATA_FILENAME = "Chure2019_compiled_data.csv"
DATA_URL = "https://www.rpgroup.caltech.edu/mwc_mutants/data/Chure2019_compiled_data.csv"
DATA_SHA256 = "de302285617851b53f6cd403b6b3ce5ce1ad446b66dd06d8390214e8ea49cfb2"

DOSE_SCALE_UM = 0.1
DEFAULT_VALIDATION_DOSES_UM = (10.0, 75.0, 500.0)

OPERATORS = ("O1", "O2", "O3")
DNA_MUTATIONS = ("WT", "Q21A", "Q21M", "Y20I")
INDUCER_MUTATIONS = ("WT", "F164T", "Q294K", "Q294R", "Q294V")

FEATURE_COLUMNS = (
    "log10_1p_IPTG",
    "log10_repressors",
    "operator",
    "dna_mutation",
    "inducer_mutation",
)
REQUIRED_SOURCE_COLUMNS = {
    "mutant",
    "operator",
    "IPTGuM",
    "repressors",
    "fold_change",
    "class",
}


def dose_to_coordinate(dose_um):
    """Map non-negative IPTG concentration to the smooth model coordinate."""
    dose = np.asarray(dose_um, dtype=float)
    if np.any(~np.isfinite(dose)) or np.any(dose < 0.0):
        raise ValueError("IPTG concentrations must be finite and non-negative.")
    return np.log10(1.0 + dose / DOSE_SCALE_UM)


def coordinate_to_dose(coordinate):
    """Invert :func:`dose_to_coordinate`."""
    value = np.asarray(coordinate, dtype=float)
    if np.any(~np.isfinite(value)) or np.any(value < 0.0):
        raise ValueError("Dose coordinates must be finite and non-negative.")
    return DOSE_SCALE_UM * (np.power(10.0, value) - 1.0)


def mutation_components(mutant: str) -> tuple[str, str]:
    """Return (DNA-domain mutation, inducer-domain mutation)."""
    label = str(mutant).strip()
    if label.lower() in {"wt", "wild_type", "wild-type"}:
        return "WT", "WT"

    parts = tuple(label.split("-"))
    if len(parts) == 1:
        if label in DNA_MUTATIONS[1:]:
            return label, "WT"
        if label in INDUCER_MUTATIONS[1:]:
            return "WT", label
    elif len(parts) == 2:
        dna = next((part for part in parts if part in DNA_MUTATIONS[1:]), None)
        inducer = next((part for part in parts if part in INDUCER_MUTATIONS[1:]), None)
        if dna is not None and inducer is not None:
            return dna, inducer
    raise ValueError(f"Unrecognized LacI mutation label {mutant!r}.")


def mutation_label(dna_mutation: str, inducer_mutation: str) -> str:
    """Reconstruct the upstream mutation label from factorized domains."""
    if dna_mutation == "WT" and inducer_mutation == "WT":
        return "wt"
    if dna_mutation == "WT":
        return str(inducer_mutation)
    if inducer_mutation == "WT":
        return str(dna_mutation)
    return f"{dna_mutation}-{inducer_mutation}"


def load_compiled_data(path: str | Path) -> pd.DataFrame:
    """Read and validate the authors' replicate-level compiled CSV."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run fetch_data.py before fitting the example.")
    frame = pd.read_csv(path, comment="#")
    missing = sorted(REQUIRED_SOURCE_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return prepare_laci_table(frame)


def prepare_laci_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate source rows, factorize mutations, and add model coordinates."""
    missing = sorted(REQUIRED_SOURCE_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    out = frame.copy()
    out["mutant"] = out["mutant"].astype(str).str.strip()
    out["operator"] = out["operator"].astype(str).str.strip()
    out["class"] = out["class"].astype(str).str.strip()
    for column in ("IPTGuM", "repressors", "fold_change"):
        out[column] = pd.to_numeric(out[column], errors="raise")

    numeric = out[["IPTGuM", "repressors", "fold_change"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("The LacI table contains non-finite numeric values.")
    if (out["IPTGuM"] < 0.0).any():
        raise ValueError("IPTG concentrations must be non-negative.")
    if (out["repressors"] <= 0.0).any():
        raise ValueError("Repressor abundance must be positive.")

    unknown_operators = sorted(set(out["operator"]).difference(OPERATORS))
    if unknown_operators:
        raise ValueError(f"Unknown operator levels: {unknown_operators}")

    components = [mutation_components(value) for value in out["mutant"]]
    out["dna_mutation"] = [pair[0] for pair in components]
    out["inducer_mutation"] = [pair[1] for pair in components]
    out["log10_1p_IPTG"] = dose_to_coordinate(out["IPTGuM"].to_numpy())
    out["log10_repressors"] = np.log10(out["repressors"].to_numpy(dtype=float))
    return out


def split_by_validation_doses(
    frame: pd.DataFrame,
    validation_doses_um: Iterable[float] = DEFAULT_VALIDATION_DOSES_UM,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out complete dose conditions, including every replicate."""
    doses = np.asarray(tuple(validation_doses_um), dtype=float)
    if doses.ndim != 1 or len(doses) == 0:
        raise ValueError("At least one validation dose is required.")
    if np.any(~np.isfinite(doses)) or np.any(doses < 0.0):
        raise ValueError("Validation doses must be finite and non-negative.")

    measured = frame["IPTGuM"].to_numpy(dtype=float)
    missing = [
        float(dose)
        for dose in doses
        if not np.isclose(measured, dose, rtol=0.0, atol=1.0e-12).any()
    ]
    if missing:
        raise ValueError(f"Validation doses are not present in the data: {missing}")
    mask = np.isclose(measured[:, None], doses[None, :], rtol=0.0, atol=1.0e-12).any(axis=1)
    train = frame.loc[~mask].copy().reset_index(drop=True)
    validation = frame.loc[mask].copy().reset_index(drop=True)
    if train.empty or validation.empty:
        raise ValueError("The dose split produced an empty training or validation partition.")
    return train, validation


def build_encoder():
    """Construct the fixed scientific schema for all train/validation splits."""
    # Keep data fetching and parsing usable before an editable NestyNet install.
    from nestynet.tabular import MixedFeatureEncoder

    return MixedFeatureEncoder(
        feature_types={
            "log10_1p_IPTG": "continuous",
            "log10_repressors": "continuous",
            "operator": "categorical",
            "dna_mutation": "categorical",
            "inducer_mutation": "categorical",
        },
        categories={
            "operator": OPERATORS,
            "dna_mutation": DNA_MUTATIONS,
            "inducer_mutation": INDUCER_MUTATIONS,
        },
        categorical_encoding="effect",
        infer_unlisted=False,
    )


def profile_frame(
    dose_coordinate,
    *,
    operator: str = "O2",
    repressors: float = 260.0,
    dna_mutation: str = "WT",
    inducer_mutation: str = "WT",
) -> pd.DataFrame:
    """Build raw feature rows for a smooth counterfactual induction profile."""
    coordinate = np.asarray(dose_coordinate, dtype=float)
    if coordinate.ndim == 0:
        coordinate = coordinate.reshape(1)
    if coordinate.ndim != 1 or np.any(~np.isfinite(coordinate)):
        raise ValueError("dose_coordinate must be a finite one-dimensional array.")
    if repressors <= 0.0:
        raise ValueError("repressors must be positive.")
    return pd.DataFrame(
        {
            "log10_1p_IPTG": coordinate,
            "log10_repressors": np.full(coordinate.shape, np.log10(repressors)),
            "operator": np.full(coordinate.shape, operator, dtype=object),
            "dna_mutation": np.full(coordinate.shape, dna_mutation, dtype=object),
            "inducer_mutation": np.full(coordinate.shape, inducer_mutation, dtype=object),
        },
        columns=FEATURE_COLUMNS,
    )


def condition_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize biological replicates without using it as the fit target."""
    group_columns = [
        "mutant",
        "operator",
        "repressors",
        "IPTGuM",
        "dna_mutation",
        "inducer_mutation",
        "log10_1p_IPTG",
        "log10_repressors",
    ]
    summary = (
        frame.groupby(group_columns, observed=True, sort=True)["fold_change"]
        .agg(observed_mean="mean", observed_std="std", n_replicates="size")
        .reset_index()
    )
    summary["observed_sem"] = (summary["observed_std"] / np.sqrt(summary["n_replicates"])).fillna(
        0.0
    )
    return summary


__all__ = [
    "DATA_FILENAME",
    "DATA_SHA256",
    "DATA_URL",
    "DEFAULT_VALIDATION_DOSES_UM",
    "DNA_MUTATIONS",
    "FEATURE_COLUMNS",
    "INDUCER_MUTATIONS",
    "OPERATORS",
    "build_encoder",
    "condition_summary",
    "coordinate_to_dose",
    "dose_to_coordinate",
    "load_compiled_data",
    "mutation_components",
    "mutation_label",
    "prepare_laci_table",
    "profile_frame",
    "split_by_validation_doses",
]
