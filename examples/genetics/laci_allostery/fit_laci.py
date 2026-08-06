# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Fit a mixed-input NestyNet surrogate to real LacI mutation measurements."""

# ruff: noqa: E402 -- allow direct execution from any working directory.

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXAMPLE_DIR.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from laci_data import (
    DATA_FILENAME,
    DEFAULT_VALIDATION_DOSES_UM,
    FEATURE_COLUMNS,
    build_encoder,
    condition_summary,
    dose_to_coordinate,
    load_compiled_data,
    profile_frame,
    split_by_validation_doses,
)

import nestynet
from nestynet.default_setup import dtype, initialize_environment

DEFAULT_DATA_FILE = EXAMPLE_DIR / "data" / DATA_FILENAME
DEFAULT_OUTPUT_DIR = EXAMPLE_DIR / "results"
DISPLAY_PROFILES = (
    ("WT", "WT", "wild type", "#4C566A"),
    ("Q21A", "WT", "Q21A (DNA)", "#D08770"),
    ("WT", "Q294K", "Q294K (inducer)", "#5E81AC"),
    ("Q21A", "Q294K", "Q21A–Q294K", "#A3BE8C"),
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def build_optimizer(model, adaptor, train_loader, val_loader, device, epochs):
    def factory(dataloader):
        def make(_optimizer):
            return nestynet.optimizer.ResidualsModule(
                providers=[adaptor], dataloader=dataloader, device=device
            )

        return make

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=epochs + 2,
        lam0=10.0,
        verbose=False,
        iter_check=max(epochs + 1, 1000),
        chisq_tol=1.0e-14,
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_quadratic_extrapolation=True,
        linalg_invariant_checks_enable=False,
        strategy_quality_gate_enable=False,
        use_backtracking=False,
    )
    return nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [factory(train_loader)],
        residual_module_factories_val=[factory(val_loader)],
        cfg=cfg,
    )


def make_dataset(frame, encoder, *, fit_encoder: bool):
    features = frame.loc[:, FEATURE_COLUMNS]
    target = frame["fold_change"].to_numpy(dtype=float).reshape(-1, 1)
    return nestynet.PhysDataset(
        X_data=features,
        y_data=target,
        mode="all",
        use_cache=False,
        feature_encoder=encoder,
        fit_feature_encoder=fit_encoder,
    )


def predict_rows(surrogate, frame: pd.DataFrame) -> np.ndarray:
    return surrogate.predict(frame.loc[:, FEATURE_COLUMNS])[:, 0]


def regression_metrics(observed, predicted) -> dict[str, float]:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = predicted - observed
    ss_res = float(np.sum(residual * residual))
    centered = observed - float(np.mean(observed))
    ss_tot = float(np.sum(centered * centered))
    return {
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0,
    }


def evaluated_condition_summary(surrogate, frame: pd.DataFrame) -> pd.DataFrame:
    summary = condition_summary(frame)
    summary["prediction"] = predict_rows(surrogate, summary)
    summary["residual"] = summary["prediction"] - summary["observed_mean"]
    return summary


def _profile_summary(
    frame: pd.DataFrame,
    *,
    dna_mutation: str,
    inducer_mutation: str,
    operator: str = "O2",
    repressors: float = 260.0,
) -> pd.DataFrame:
    summary = condition_summary(frame)
    mask = (
        summary["operator"].eq(operator)
        & np.isclose(summary["repressors"], repressors)
        & summary["dna_mutation"].eq(dna_mutation)
        & summary["inducer_mutation"].eq(inducer_mutation)
    )
    return summary.loc[mask].sort_values("IPTGuM").reset_index(drop=True)


def observed_genetic_algebra(
    frame: pd.DataFrame,
    *,
    dna_mutation: str = "Q21A",
    inducer_mutation: str = "Q294K",
) -> pd.DataFrame:
    """Matched observed contrasts and epistasis at O2 and 260 repressors."""
    curves = {}
    for dna, inducer in (
        ("WT", "WT"),
        (dna_mutation, "WT"),
        ("WT", inducer_mutation),
        (dna_mutation, inducer_mutation),
    ):
        curve = _profile_summary(frame, dna_mutation=dna, inducer_mutation=inducer).set_index(
            "IPTGuM"
        )
        curves[(dna, inducer)] = curve

    common_doses = curves[("WT", "WT")].index
    for curve in curves.values():
        common_doses = common_doses.intersection(curve.index)
    if common_doses.empty:
        raise ValueError("No matched doses exist for the four epistasis profiles.")

    def values(key, column):
        return curves[key].loc[common_doses, column].to_numpy(dtype=float)

    mean_00 = values(("WT", "WT"), "observed_mean")
    mean_d0 = values((dna_mutation, "WT"), "observed_mean")
    mean_0i = values(("WT", inducer_mutation), "observed_mean")
    mean_di = values((dna_mutation, inducer_mutation), "observed_mean")
    sem_00 = values(("WT", "WT"), "observed_sem")
    sem_d0 = values((dna_mutation, "WT"), "observed_sem")
    sem_0i = values(("WT", inducer_mutation), "observed_sem")
    sem_di = values((dna_mutation, inducer_mutation), "observed_sem")

    return pd.DataFrame(
        {
            "IPTGuM": common_doses.to_numpy(dtype=float),
            "log10_1p_IPTG": dose_to_coordinate(common_doses.to_numpy(dtype=float)),
            "dna_contrast": mean_d0 - mean_00,
            "dna_contrast_sem": np.sqrt(sem_d0**2 + sem_00**2),
            "inducer_contrast": mean_0i - mean_00,
            "inducer_contrast_sem": np.sqrt(sem_0i**2 + sem_00**2),
            "epistasis": mean_di - mean_d0 - mean_0i + mean_00,
            "epistasis_sem": np.sqrt(sem_di**2 + sem_d0**2 + sem_0i**2 + sem_00**2),
        }
    )


def _gradient_matrix(surrogate, frame: pd.DataFrame) -> np.ndarray:
    gradient = surrogate.continuous_gradient(frame)
    if gradient.ndim == 3 and gradient.shape[1] == 1:
        return gradient[:, 0, :]
    if gradient.ndim == 2:
        return gradient
    raise ValueError(f"Unexpected gradient shape {gradient.shape}.")


def heldout_dose_mask(dose_values, validation_doses_um) -> np.ndarray:
    dose = np.asarray(dose_values, dtype=float)
    validation = np.asarray(validation_doses_um, dtype=float)
    return np.isclose(dose[:, None], validation[None, :], rtol=0.0, atol=1.0e-12).any(axis=1)


def predicted_genetic_curves(surrogate, coordinate: np.ndarray) -> pd.DataFrame:
    baseline = profile_frame(coordinate)
    double = baseline.copy()
    double["dna_mutation"] = "Q21A"
    double["inducer_mutation"] = "Q294K"

    pred_00 = surrogate.predict(baseline)[:, 0]
    dna_contrast = surrogate.contrast(baseline, "dna_mutation", "WT", "Q21A")[:, 0]
    inducer_contrast = surrogate.contrast(baseline, "inducer_mutation", "WT", "Q294K")[:, 0]
    pred_di = surrogate.predict(double)[:, 0]
    pred_d0 = pred_00 + dna_contrast
    pred_0i = pred_00 + inducer_contrast
    return pd.DataFrame(
        {
            "log10_1p_IPTG": coordinate,
            "wt": pred_00,
            "dna_contrast": dna_contrast,
            "inducer_contrast": inducer_contrast,
            "epistasis": pred_di - pred_d0 - pred_0i + pred_00,
        }
    )


def make_figure(
    surrogate,
    full_data: pd.DataFrame,
    validation_doses_um,
    output_file: Path,
) -> None:
    import matplotlib.pyplot as plt

    max_coordinate = float(dose_to_coordinate(full_data["IPTGuM"].max()))
    coordinate = np.linspace(0.0, max_coordinate, 360)
    genetic = predicted_genetic_curves(surrogate, coordinate)
    observed_algebra = observed_genetic_algebra(full_data)
    validation_doses = np.asarray(validation_doses_um, dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    ax_profiles, ax_sensitivity, ax_contrasts, ax_epistasis = axes.flat

    for dna, inducer, label, color in DISPLAY_PROFILES:
        probe = profile_frame(coordinate, dna_mutation=dna, inducer_mutation=inducer)
        prediction = surrogate.predict(probe)[:, 0]
        ax_profiles.plot(coordinate, prediction, color=color, lw=2.2, label=label)

        observed = _profile_summary(full_data, dna_mutation=dna, inducer_mutation=inducer)
        held_out = heldout_dose_mask(observed["IPTGuM"], validation_doses)
        fit_points = observed.loc[~held_out]
        test_points = observed.loc[held_out]
        ax_profiles.errorbar(
            fit_points["log10_1p_IPTG"],
            fit_points["observed_mean"],
            yerr=fit_points["observed_sem"],
            fmt="o",
            ms=3.7,
            color=color,
            alpha=0.78,
            capsize=1.5,
        )
        ax_profiles.errorbar(
            test_points["log10_1p_IPTG"],
            test_points["observed_mean"],
            yerr=test_points["observed_sem"],
            fmt="D",
            ms=4.8,
            markerfacecolor="white",
            markeredgecolor=color,
            color=color,
            capsize=1.5,
        )

        gradient = _gradient_matrix(surrogate, probe)
        dose_column = surrogate.encoder.continuous_columns_.index("log10_1p_IPTG")
        ax_sensitivity.plot(coordinate, gradient[:, dose_column], color=color, lw=2.2, label=label)

    ax_profiles.set_title("A  Genotype-dependent induction profiles", loc="left")
    ax_profiles.set_ylabel("fold-change in expression")
    ax_profiles.legend(frameon=False, fontsize=8, ncol=2)

    ax_sensitivity.axhline(0.0, color="0.75", lw=0.8)
    ax_sensitivity.set_title("B  Exact analytic dose sensitivity", loc="left")
    ax_sensitivity.set_ylabel("d(fold-change) / d log10(1 + IPTG / 0.1 µM)")

    ax_contrasts.plot(
        coordinate,
        genetic["dna_contrast"],
        color="#D08770",
        lw=2.2,
        label="Q21A − WT",
    )
    ax_contrasts.plot(
        coordinate,
        genetic["inducer_contrast"],
        color="#5E81AC",
        lw=2.2,
        label="Q294K − WT",
    )
    algebra_held_out = heldout_dose_mask(observed_algebra["IPTGuM"], validation_doses)
    for value_column, sem_column, color in (
        ("dna_contrast", "dna_contrast_sem", "#D08770"),
        ("inducer_contrast", "inducer_contrast_sem", "#5E81AC"),
    ):
        for mask, marker, marker_face in (
            (~algebra_held_out, "o", color),
            (algebra_held_out, "D", "white"),
        ):
            points = observed_algebra.loc[mask]
            ax_contrasts.errorbar(
                points["log10_1p_IPTG"],
                points[value_column],
                yerr=points[sem_column],
                fmt=marker,
                ms=4.2,
                markerfacecolor=marker_face,
                markeredgecolor=color,
                color=color,
                alpha=0.82,
                capsize=1.5,
            )
    ax_contrasts.axhline(0.0, color="0.75", lw=0.8)
    ax_contrasts.set_title("C  Finite single-mutation contrasts", loc="left")
    ax_contrasts.set_ylabel("change in fold-change")
    ax_contrasts.legend(frameon=False, fontsize=8)

    ax_epistasis.plot(
        coordinate,
        genetic["epistasis"],
        color="#B48EAD",
        lw=2.3,
        label="NestyNet interaction",
    )
    for mask, marker, marker_face, label in (
        (~algebra_held_out, "o", "#B48EAD", "replicate means"),
        (algebra_held_out, "D", "white", None),
    ):
        points = observed_algebra.loc[mask]
        ax_epistasis.errorbar(
            points["log10_1p_IPTG"],
            points["epistasis"],
            yerr=points["epistasis_sem"],
            fmt=marker,
            ms=4.4,
            markerfacecolor=marker_face,
            markeredgecolor="#B48EAD",
            color="#B48EAD",
            alpha=0.82,
            capsize=1.5,
            label=label,
        )
    ax_epistasis.axhline(0.0, color="0.6", lw=0.8)
    ax_epistasis.set_title("D  Q21A × Q294K phenotype epistasis", loc="left")
    ax_epistasis.set_ylabel("double − DNA − inducer + WT")
    ax_epistasis.legend(frameon=False, fontsize=8)

    tick_doses = np.asarray([0.0, 0.1, 1.0, 10.0, 100.0, 1000.0, 5000.0])
    tick_coordinate = dose_to_coordinate(tick_doses)
    for ax in axes.flat:
        ax.set_xlim(0.0, max_coordinate)
        ax.set_xticks(tick_coordinate)
        ax.set_xticklabels(["0", "0.1", "1", "10", "100", "1000", "5000"])
        ax.grid(alpha=0.16)
    for ax in axes[1, :]:
        ax.set_xlabel("IPTG (µM; displayed on log1p coordinate)")

    fig.suptitle(
        "A NestyNet genotype–environment response surface for LacI (O2, 260 repressors/cell)",
        fontsize=14,
    )
    fig.text(
        0.5,
        0.012,
        "Observed means: circles = training doses; open diamonds = held-out doses",
        ha="center",
        fontsize=8.5,
        color="0.35",
    )
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.96))
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=180)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=positive_int, default=80)
    parser.add_argument("--segments", type=positive_int, default=18)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--validation-doses",
        type=float,
        nargs="+",
        default=list(DEFAULT_VALIDATION_DOSES_UM),
        metavar="UM",
        help="complete IPTG conditions held out from training",
    )
    parser.add_argument("--no-figure", action="store_true", help="skip the four-panel PNG")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    initialize_environment(seed=args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    full_data = load_compiled_data(args.data_file)
    train_data, validation_data = split_by_validation_doses(full_data, args.validation_doses)
    encoder = build_encoder()
    train_dataset = make_dataset(train_data, encoder, fit_encoder=True)
    validation_dataset = make_dataset(validation_data, encoder, fit_encoder=False)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=len(train_dataset),
        shuffle=False,
        drop_last=False,
    )
    validation_loader = torch.utils.data.DataLoader(
        validation_dataset,
        batch_size=len(validation_dataset),
        shuffle=False,
        drop_last=False,
    )

    model = nestynet.NestyNet_Model(
        "G_Model",
        1,
        train_dataset.Nxvars,
        args.segments,
        0.05,
        dtype,
        device,
        seg_width=1,
    ).to(device=device, dtype=dtype)
    adaptor = nestynet.adaptors.SegmentedAdaptor(
        model, segments=torch.arange(args.segments, device=device)
    )
    optimizer = build_optimizer(
        model,
        adaptor,
        train_loader,
        validation_loader,
        device,
        args.epochs,
    )

    n_parameters = sum(parameter.numel() for parameter in model.parameters())
    print("LacI mixed-column encoding:\n" + encoder.summary().to_string(index=False))
    print(
        f"\nrows: train={len(train_data)}, validation={len(validation_data)}, "
        f"encoded inputs={encoder.n_features_out_}, parameters={n_parameters}"
    )
    print(f"held-out IPTG doses (µM): {list(map(float, args.validation_doses))}")

    nestynet.training_utils.canonical_initialize_model(
        adaptor,
        optimizer,
        dataloader=train_loader,
        device=device,
        config={
            "canonical_init_affine_first": True,
            "canonical_init_ridge": 1.0e-6,
            "canonical_init_bias_mode": "quantile",
            "canonical_init_orthogonalize": True,
        },
    )

    started = time.perf_counter()
    steps_completed = 0
    report_every = max(1, args.epochs // 5)
    for step in range(1, args.epochs + 1):
        loss, _ = optimizer.step()
        steps_completed = step
        if step == 1 or step == args.epochs or step % report_every == 0:
            print(f"step={step:3d} train_mse={float(loss):.6e} lambda={optimizer.state['lam']:.3e}")
        if optimizer.state.get("halt", False):
            print("optimizer requested an early halt")
            break
    elapsed = time.perf_counter() - started

    surrogate = nestynet.TabularSurrogate(adaptor, encoder, device=device, dtype=dtype)
    train_prediction = predict_rows(surrogate, train_data)
    validation_prediction = predict_rows(surrogate, validation_data)
    train_metrics = regression_metrics(train_data["fold_change"], train_prediction)
    validation_metrics = regression_metrics(validation_data["fold_change"], validation_prediction)
    heldout_conditions = evaluated_condition_summary(surrogate, validation_data)
    condition_metrics = regression_metrics(
        heldout_conditions["observed_mean"],
        heldout_conditions["prediction"],
    )

    metrics = {
        "dataset": {
            "source_rows": int(len(full_data)),
            "training_rows": int(len(train_data)),
            "validation_rows": int(len(validation_data)),
            "validation_conditions": int(len(heldout_conditions)),
            "heldout_IPTG_uM": list(map(float, args.validation_doses)),
        },
        "model": {
            "segments": int(args.segments),
            "encoded_inputs": int(encoder.n_features_out_),
            "parameters": int(n_parameters),
            "continuous_derivative_columns": list(encoder.continuous_columns_),
        },
        "fit": {
            "steps_completed": int(steps_completed),
            "elapsed_seconds": float(elapsed),
            "train_replicate_metrics": train_metrics,
            "heldout_replicate_metrics": validation_metrics,
            "heldout_condition_mean_metrics": condition_metrics,
        },
    }

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "metrics.json"
    prediction_file = output_dir / "heldout_predictions.csv"
    metrics_file.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    heldout_conditions.to_csv(prediction_file, index=False)

    print(f"\nfit completed in {elapsed:.3f} s on {device}")
    print(
        "held-out replicate RMSE="
        f"{validation_metrics['rmse']:.5f}; "
        "held-out condition-mean RMSE="
        f"{condition_metrics['rmse']:.5f}"
    )
    print(f"saved {metrics_file}")
    print(f"saved {prediction_file}")
    if not args.no_figure:
        figure_file = output_dir / "laci_nestynet.png"
        make_figure(
            surrogate,
            full_data,
            args.validation_doses,
            figure_file,
        )
        print(f"saved {figure_file}")
    return metrics


if __name__ == "__main__":
    main()
