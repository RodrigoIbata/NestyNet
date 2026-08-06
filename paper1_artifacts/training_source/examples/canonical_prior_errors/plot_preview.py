# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Create preview plots for partial or complete noisy canonical-prior benchmark results.

This script is intended for quick inspection while a long benchmark is still in
progress. It reads the benchmark ``rows.jsonl`` file, keeps the latest row per
``(dataset_stem, variant)``, and generates a small set of plots based on the
best validation-data loss reported so far.

By default no accuracy floor is applied. A plotting-only floor can be supplied
later via ``--loss-floor`` if the very best fits make the preview hard to read.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_TMP_CACHE_ROOT = Path(tempfile.gettempdir()) / "nestynet_plot_preview_cache"
_TMP_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_TMP_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_TMP_CACHE_ROOT / "xdg"))

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


VARIANT_ORDER = [
    "single_plain",
    "single_canonical_prior_decay",
    "single_canonical_prior_decay_whiten",
    "dual_plain",
    "dual_canonical_prior_decay",
    "dual_canonical_prior_decay_whiten",
]

VARIANT_LABELS = {
    "single_plain": "Single",
    "single_canonical_prior_decay": "Single + Canonical + Prior Decay",
    "single_canonical_prior_decay_whiten": "Single + Canonical + Prior Decay + Whitening",
    "dual_plain": "Dual",
    "dual_canonical_prior_decay": "Dual + Canonical + Prior Decay",
    "dual_canonical_prior_decay_whiten": "Dual + Canonical + Prior Decay + Whitening",
}

VARIANT_COLORS = {
    "single_plain": "#1f77b4",
    "single_canonical_prior_decay": "#bcbd22",
    "single_canonical_prior_decay_whiten": "#2ca02c",
    "dual_plain": "#d62728",
    "dual_canonical_prior_decay": "#17becf",
    "dual_canonical_prior_decay_whiten": "#9467bd",
}

IMPROVEMENT_COLUMNS = [
    ("single_canonical_prior_decay", "single_plain", "Single prior-decay / single"),
    ("single_canonical_prior_decay_whiten", "single_canonical_prior_decay", "Single whiten / single prior-decay"),
    ("single_canonical_prior_decay_whiten", "single_plain", "Single whiten / single"),
    ("dual_canonical_prior_decay", "dual_plain", "Dual prior-decay / dual"),
    ("dual_canonical_prior_decay_whiten", "dual_canonical_prior_decay", "Dual whiten / dual prior-decay"),
    ("dual_canonical_prior_decay_whiten", "dual_plain", "Dual whiten / dual"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        type=Path,
        default=None,
        help="Benchmark rows.jsonl file to visualize.",
    )
    parser.add_argument(
        "--workers-root",
        type=Path,
        default=None,
        help="Optional root directory containing per-dataset worker outputs from the parallel runner.",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default="aifeynman_canonical_prior_errors_benchmark",
        help="Output stem used when reading worker rows files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "examples" / "canonical_prior_errors" / "results" / "preview",
        help="Directory for generated plots and preview tables.",
    )
    parser.add_argument(
        "--loss-floor",
        type=float,
        default=None,
        help="Optional plotting-only floor applied to best losses before plotting.",
    )
    parser.add_argument(
        "--min-positive-loss",
        type=float,
        default=1.0e-300,
        help="Safety floor for log plots when recorded loss is non-positive.",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Keep running and refresh the preview whenever the underlying rows change.",
    )
    parser.add_argument(
        "--watch-interval",
        type=float,
        default=30.0,
        help="Polling interval in seconds for --watch mode.",
    )
    parser.add_argument(
        "--watch-max-refreshes",
        type=int,
        default=None,
        help="Optional cap on the number of successful refreshes in --watch mode.",
    )
    return parser.parse_args()


def load_latest_rows(rows_path: Path) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    with rows_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (str(row.get("dataset_stem")), str(row.get("variant")))
            latest[key] = row
    rows = list(latest.values())
    rows.sort(key=lambda row: (int(row.get("pb_num", 10**9)), str(row.get("dataset_stem", "")), str(row.get("variant", ""))))
    return rows


def load_latest_rows_from_workers(workers_root: Path, *, output_stem: str) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(workers_root.glob(f"*/{output_stem}.rows.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                key = (str(row.get("dataset_stem")), str(row.get("variant")))
                latest[key] = row
    rows = list(latest.values())
    rows.sort(key=lambda row: (int(row.get("pb_num", 10**9)), str(row.get("dataset_stem", "")), str(row.get("variant", ""))))
    return rows


def resolve_rows_source(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.rows is not None:
        return load_latest_rows(args.rows)
    if args.workers_root is not None:
        return load_latest_rows_from_workers(args.workers_root, output_stem=str(args.output_stem))

    default_candidates = (
        REPO_ROOT / "examples" / "canonical_prior_errors" / "results_0.01" / "aifeynman_canonical_prior_errors_benchmark.rows.jsonl",
        REPO_ROOT / "examples" / "canonical_prior_errors" / "results" / "aifeynman_canonical_prior_errors_benchmark.rows.jsonl",
    )
    for default_rows in default_candidates:
        if default_rows.exists():
            return load_latest_rows(default_rows)

    default_worker_roots = (
        REPO_ROOT / "examples" / "canonical_prior_errors" / "results_0.01" / "workers",
        REPO_ROOT / "examples" / "canonical_prior_errors" / "results_parallel" / "workers",
    )
    for default_workers in default_worker_roots:
        if default_workers.exists():
            return load_latest_rows_from_workers(default_workers, output_stem=str(args.output_stem))

    raise FileNotFoundError("Could not find a rows.jsonl file or workers root to visualize.")


def rows_signature(rows: list[dict[str, Any]]) -> tuple[Any, ...]:
    sig: list[tuple[Any, ...]] = []
    for row in rows:
        sig.append(
            (
                str(row.get("dataset_stem", "")),
                str(row.get("variant", "")),
                row.get("status"),
                row.get("best_iter"),
                row.get("final_iter"),
                row.get("best_val_data_mean_loss"),
                row.get("final_val_data_mean_loss"),
                row.get("runtime_sec"),
            )
        )
    return tuple(sig)


def coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value_f = float(value)
    except Exception:
        return None
    if not math.isfinite(value_f):
        return None
    return value_f


def display_loss(value: float | None, *, loss_floor: float | None, min_positive_loss: float) -> float | None:
    if value is None:
        return None
    out = max(float(value), float(min_positive_loss))
    if loss_floor is not None:
        out = max(out, float(loss_floor))
    return out


def group_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    datasets: dict[str, dict[str, Any]] = {}
    for row in rows:
        stem = str(row.get("dataset_stem"))
        rec = datasets.setdefault(
            stem,
            {
                "pb_id": row.get("pb_id"),
                "pb_num": int(row.get("pb_num", 10**9)),
                "dataset_stem": stem,
                "variants": {},
            },
        )
        rec["variants"][str(row.get("variant"))] = row
    return sorted(datasets.values(), key=lambda rec: (int(rec["pb_num"]), str(rec["dataset_stem"])))


def complete_datasets(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [ds for ds in datasets if all(variant in ds["variants"] for variant in VARIANT_ORDER)]


def build_preview_table(
    datasets: list[dict[str, Any]],
    *,
    loss_floor: float | None,
    min_positive_loss: float,
) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for ds in datasets:
        row: dict[str, Any] = {
            "pb_id": ds["pb_id"],
            "pb_num": ds["pb_num"],
            "dataset_stem": ds["dataset_stem"],
        }
        best_variant = None
        best_loss = None
        for variant in VARIANT_ORDER:
            entry = ds["variants"].get(variant)
            best_val = coerce_float(None if entry is None else entry.get("best_val_data_mean_loss"))
            disp = display_loss(best_val, loss_floor=loss_floor, min_positive_loss=min_positive_loss)
            row[f"{variant}_best_val_data_mean_loss"] = "" if best_val is None else best_val
            row[f"{variant}_best_iter"] = "" if entry is None else entry.get("best_iter", "")
            row[f"{variant}_runtime_sec"] = "" if entry is None else entry.get("runtime_sec", "")
            if disp is not None and (best_loss is None or disp < best_loss):
                best_loss = disp
                best_variant = variant
        row["best_variant_plotted"] = "" if best_variant is None else best_variant
        row["best_val_data_mean_loss_plotted"] = "" if best_loss is None else best_loss
        table.append(row)
    return table


def plot_best_losses(
    datasets: list[dict[str, Any]],
    *,
    loss_floor: float | None,
    min_positive_loss: float,
    output_path: Path,
) -> None:
    x = np.arange(len(datasets), dtype=float)
    labels = [str(ds["pb_id"]) for ds in datasets]

    fig, ax = plt.subplots(figsize=(max(10.0, 1.1 * len(datasets)), 6.0))
    for variant in VARIANT_ORDER:
        y_vals = []
        for ds in datasets:
            entry = ds["variants"].get(variant)
            best_val = coerce_float(None if entry is None else entry.get("best_val_data_mean_loss"))
            y_vals.append(display_loss(best_val, loss_floor=loss_floor, min_positive_loss=min_positive_loss))
        y = np.array([np.nan if val is None else float(val) for val in y_vals], dtype=float)
        if np.all(np.isnan(y)):
            continue
        ax.plot(
            x,
            y,
            marker="o",
            linewidth=1.8,
            markersize=5.5,
            label=VARIANT_LABELS[variant],
            color=VARIANT_COLORS[variant],
        )

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Best validation-data loss")
    title = "Benchmark Preview: Best Validation Loss by Dataset"
    if loss_floor is not None:
        title += f" (plot floor={loss_floor:.1e})"
    ax.set_title(title)
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_improvement_heatmap(
    datasets: list[dict[str, Any]],
    *,
    min_positive_loss: float,
    output_path: Path,
) -> None:
    n_rows = len(datasets)
    n_cols = len(IMPROVEMENT_COLUMNS)
    data = np.full((n_rows, n_cols), np.nan, dtype=float)

    for i, ds in enumerate(datasets):
        variants = ds["variants"]
        for j, (candidate, baseline, _label) in enumerate(IMPROVEMENT_COLUMNS):
            cand = coerce_float(None if variants.get(candidate) is None else variants[candidate].get("best_val_data_mean_loss"))
            base = coerce_float(None if variants.get(baseline) is None else variants[baseline].get("best_val_data_mean_loss"))
            if cand is None or base is None:
                continue
            cand = max(cand, min_positive_loss)
            base = max(base, min_positive_loss)
            data[i, j] = math.log10(cand / base)

    fig_h = max(4.0, 0.55 * max(1, n_rows) + 1.4)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#e6e6e6")
    vmax = np.nanmax(np.abs(data)) if np.isfinite(data).any() else 1.0
    vmax = max(vmax, 0.25)
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([label for *_rest, label in IMPROVEMENT_COLUMNS], rotation=20, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([str(ds["pb_id"]) for ds in datasets])
    ax.set_title("log10(candidate / baseline) for Best Validation Loss")

    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            if not math.isfinite(val):
                continue
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8, color="black")

    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("log10 ratio")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_variant_distribution(
    rows: list[dict[str, Any]],
    *,
    loss_floor: float | None,
    min_positive_loss: float,
    output_path: Path,
) -> None:
    values: list[list[float]] = []
    labels: list[str] = []
    colors: list[str] = []

    for variant in VARIANT_ORDER:
        series: list[float] = []
        for row in rows:
            if row.get("variant") != variant:
                continue
            best_val = coerce_float(row.get("best_val_data_mean_loss"))
            disp = display_loss(best_val, loss_floor=loss_floor, min_positive_loss=min_positive_loss)
            if disp is not None:
                series.append(math.log10(disp))
        if not series:
            continue
        values.append(series)
        labels.append(VARIANT_LABELS[variant])
        colors.append(VARIANT_COLORS[variant])

    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    if values:
        bp = ax.boxplot(values, patch_artist=True, widths=0.65, showfliers=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(1.5)
    ax.set_xticks(np.arange(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("log10(best validation-data loss)")
    ax.set_title("Distribution Across Completed Runs")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _dataset_variant_losses(ds: dict[str, Any], *, min_positive_loss: float) -> list[tuple[str, float]]:
    losses: list[tuple[str, float]] = []
    for variant in VARIANT_ORDER:
        row = ds["variants"].get(variant)
        val = coerce_float(None if row is None else row.get("best_val_data_mean_loss"))
        if val is None:
            continue
        losses.append((variant, max(val, min_positive_loss)))
    return losses


def win_fractions(datasets: list[dict[str, Any]], *, min_positive_loss: float) -> dict[str, float]:
    wins = {variant: 0.0 for variant in VARIANT_ORDER}
    for ds in datasets:
        losses = _dataset_variant_losses(ds, min_positive_loss=min_positive_loss)
        if not losses:
            continue
        best = min(val for _variant, val in losses)
        winners = [variant for variant, val in losses if val == best]
        share = 1.0 / float(len(winners))
        for variant in winners:
            wins[variant] += share
    return wins


def mean_ranks(datasets: list[dict[str, Any]], *, min_positive_loss: float) -> dict[str, float]:
    sums = {variant: 0.0 for variant in VARIANT_ORDER}
    counts = {variant: 0 for variant in VARIANT_ORDER}
    for ds in datasets:
        losses = sorted(_dataset_variant_losses(ds, min_positive_loss=min_positive_loss), key=lambda item: (item[1], item[0]))
        for rank, (variant, _val) in enumerate(losses, start=1):
            sums[variant] += float(rank)
            counts[variant] += 1
    out: dict[str, float] = {}
    for variant in VARIANT_ORDER:
        out[variant] = float("nan") if counts[variant] == 0 else (sums[variant] / float(counts[variant]))
    return out


def plot_win_counts(
    datasets: list[dict[str, Any]],
    *,
    min_positive_loss: float,
    output_path: Path,
) -> None:
    wins = win_fractions(datasets, min_positive_loss=min_positive_loss)
    labels = [VARIANT_LABELS[v] for v in VARIANT_ORDER]
    values = [wins[v] for v in VARIANT_ORDER]
    colors = [VARIANT_COLORS[v] for v in VARIANT_ORDER]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(np.arange(len(VARIANT_ORDER)), values, color=colors, alpha=0.8)
    ax.set_xticks(np.arange(len(VARIANT_ORDER)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Win count")
    ax.set_title("Best-Variant Wins on Fully Completed Datasets")
    ax.grid(True, axis="y", alpha=0.25)
    for i, val in enumerate(values):
        ax.text(i, val, f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_mean_rank(
    datasets: list[dict[str, Any]],
    *,
    min_positive_loss: float,
    output_path: Path,
) -> None:
    ranks = mean_ranks(datasets, min_positive_loss=min_positive_loss)
    labels = [VARIANT_LABELS[v] for v in VARIANT_ORDER]
    values = [ranks[v] for v in VARIANT_ORDER]
    colors = [VARIANT_COLORS[v] for v in VARIANT_ORDER]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(np.arange(len(VARIANT_ORDER)), values, color=colors, alpha=0.8)
    ax.set_xticks(np.arange(len(VARIANT_ORDER)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Mean rank")
    ax.set_title("Mean Rank on Fully Completed Datasets")
    ax.invert_yaxis()
    ax.grid(True, axis="y", alpha=0.25)
    for i, val in enumerate(values):
        if math.isfinite(val):
            ax.text(i, val, f"{val:.2f}", ha="center", va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_pairwise_ratio_traces(
    datasets: list[dict[str, Any]],
    *,
    min_positive_loss: float,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(len(IMPROVEMENT_COLUMNS), 1, figsize=(12.0, 9.5), sharex=True)
    if len(IMPROVEMENT_COLUMNS) == 1:
        axes = [axes]

    x = np.arange(len(datasets), dtype=float)
    labels = [str(ds["pb_id"]) for ds in datasets]
    for ax, (candidate, baseline, label) in zip(axes, IMPROVEMENT_COLUMNS):
        y_vals = []
        for ds in datasets:
            cand_row = ds["variants"].get(candidate)
            base_row = ds["variants"].get(baseline)
            cand = coerce_float(None if cand_row is None else cand_row.get("best_val_data_mean_loss"))
            base = coerce_float(None if base_row is None else base_row.get("best_val_data_mean_loss"))
            if cand is None or base is None:
                y_vals.append(np.nan)
                continue
            y_vals.append(math.log10(max(cand, min_positive_loss) / max(base, min_positive_loss)))
        y = np.array(y_vals, dtype=float)
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.7)
        ax.plot(x, y, marker="o", linewidth=1.5, markersize=4.5, color=VARIANT_COLORS[candidate])
        ax.set_ylabel("log10 ratio")
        ax.set_title(label)
        ax.grid(True, axis="y", alpha=0.25)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=45, ha="right")
    axes[-1].set_xlabel("Dataset")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_runtime_vs_loss(
    rows: list[dict[str, Any]],
    *,
    loss_floor: float | None,
    min_positive_loss: float,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for variant in VARIANT_ORDER:
        xs = []
        ys = []
        for row in rows:
            if row.get("variant") != variant:
                continue
            runtime = coerce_float(row.get("runtime_sec"))
            best_val = coerce_float(row.get("best_val_data_mean_loss"))
            disp = display_loss(best_val, loss_floor=loss_floor, min_positive_loss=min_positive_loss)
            if runtime is None or disp is None:
                continue
            xs.append(max(runtime, 1.0e-9))
            ys.append(disp)
        if not xs:
            continue
        ax.scatter(xs, ys, s=45, alpha=0.75, label=VARIANT_LABELS[variant], color=VARIANT_COLORS[variant])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Runtime [s]")
    ax.set_ylabel("Best validation-data loss")
    ax.set_title("Runtime vs Best Validation Loss")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def summarize(rows: list[dict[str, Any]], datasets: list[dict[str, Any]], *, min_positive_loss: float) -> list[str]:
    out: list[str] = []
    out.append(f"rows loaded: {len(rows)}")
    out.append(f"datasets with at least one completed row: {len(datasets)}")
    full = complete_datasets(datasets)
    out.append(f"datasets with all {len(VARIANT_ORDER)} variants complete: {len(full)}")

    counts = {variant: 0 for variant in VARIANT_ORDER}
    for row in rows:
        variant = str(row.get("variant"))
        if variant in counts:
            counts[variant] += 1
    out.append("completed rows by variant:")
    for variant in VARIANT_ORDER:
        out.append(f"  {variant}: {counts[variant]}")

    out.append("geometric-mean best-loss by variant:")
    for variant in VARIANT_ORDER:
        vals = []
        for row in rows:
            if row.get("variant") != variant:
                continue
            best_val = coerce_float(row.get("best_val_data_mean_loss"))
            if best_val is not None:
                vals.append(max(best_val, min_positive_loss))
        if vals:
            gm = math.exp(sum(math.log(v) for v in vals) / len(vals))
            out.append(f"  {variant}: {gm:.6e} over {len(vals)} row(s)")
        else:
            out.append(f"  {variant}: n/a")

    out.append("pairwise geometric-mean ratios (candidate / baseline):")
    for candidate, baseline, label in IMPROVEMENT_COLUMNS:
        ratios = []
        for ds in datasets:
            cand_row = ds["variants"].get(candidate)
            base_row = ds["variants"].get(baseline)
            cand = coerce_float(None if cand_row is None else cand_row.get("best_val_data_mean_loss"))
            base = coerce_float(None if base_row is None else base_row.get("best_val_data_mean_loss"))
            if cand is None or base is None:
                continue
            ratios.append(max(cand, min_positive_loss) / max(base, min_positive_loss))
        if ratios:
            gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
            out.append(f"  {label}: {gm:.6e} over {len(ratios)} dataset(s)")
        else:
            out.append(f"  {label}: n/a")

    if full:
        out.append("win counts on fully completed datasets:")
        wins = win_fractions(full, min_positive_loss=min_positive_loss)
        for variant in VARIANT_ORDER:
            out.append(f"  {variant}: {wins[variant]:.2f}")

        out.append("mean rank on fully completed datasets:")
        ranks = mean_ranks(full, min_positive_loss=min_positive_loss)
        for variant in VARIANT_ORDER:
            out.append(f"  {variant}: {ranks[variant]:.3f}")

    return out


def write_preview_table(table: list[dict[str, Any]], path: Path) -> None:
    if not table:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(table[0].keys())
    import csv

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in table:
            writer.writerow(row)


def render_preview(args: argparse.Namespace, rows: list[dict[str, Any]]) -> list[str]:
    datasets = group_rows(rows)
    full_datasets = complete_datasets(datasets)

    preview_table = build_preview_table(
        datasets,
        loss_floor=args.loss_floor,
        min_positive_loss=float(args.min_positive_loss),
    )
    table_path = args.output_dir / "preview_table.csv"
    summary_path = args.output_dir / "preview_summary.txt"
    write_preview_table(preview_table, table_path)

    plot_best_losses(
        datasets,
        loss_floor=args.loss_floor,
        min_positive_loss=float(args.min_positive_loss),
        output_path=args.output_dir / "preview_best_losses.png",
    )
    plot_improvement_heatmap(
        datasets,
        min_positive_loss=float(args.min_positive_loss),
        output_path=args.output_dir / "preview_improvement_heatmap.png",
    )
    plot_variant_distribution(
        rows,
        loss_floor=args.loss_floor,
        min_positive_loss=float(args.min_positive_loss),
        output_path=args.output_dir / "preview_variant_distribution.png",
    )
    plot_runtime_vs_loss(
        rows,
        loss_floor=args.loss_floor,
        min_positive_loss=float(args.min_positive_loss),
        output_path=args.output_dir / "preview_runtime_vs_loss.png",
    )
    if full_datasets:
        plot_win_counts(
            full_datasets,
            min_positive_loss=float(args.min_positive_loss),
            output_path=args.output_dir / "preview_win_counts.png",
        )
        plot_mean_rank(
            full_datasets,
            min_positive_loss=float(args.min_positive_loss),
            output_path=args.output_dir / "preview_mean_rank.png",
        )
        plot_pairwise_ratio_traces(
            full_datasets,
            min_positive_loss=float(args.min_positive_loss),
            output_path=args.output_dir / "preview_pairwise_ratios.png",
        )

    summary_lines = summarize(rows, datasets, min_positive_loss=float(args.min_positive_loss))
    summary_text = "\n".join(summary_lines) + "\n"
    summary_path.write_text(summary_text, encoding="utf-8")
    return summary_lines


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    refreshes = 0
    prev_sig = None

    while True:
        rows = resolve_rows_source(args)
        sig = rows_signature(rows)
        if sig != prev_sig:
            summary_lines = render_preview(args, rows)
            summary_text = "\n".join(summary_lines) + "\n"
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if args.watch:
                print(f"[refresh {refreshes + 1}] {stamp}")
            print(summary_text, end="")
            print(f"[done] plots: {args.output_dir}")
            prev_sig = sig
            refreshes += 1
            if args.watch and args.watch_max_refreshes is not None and refreshes >= int(args.watch_max_refreshes):
                return 0

        if not args.watch:
            return 0
        time.sleep(max(0.1, float(args.watch_interval)))


if __name__ == "__main__":
    raise SystemExit(main())
