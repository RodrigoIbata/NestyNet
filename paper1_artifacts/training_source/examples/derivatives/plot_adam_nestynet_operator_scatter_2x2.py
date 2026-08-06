# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Create an operator-focused 2x2 paper scatter plot comparing Adam-family MLPs vs NestyNet errors.

Panels:
  - directional derivative     v·∇f
  - mixed partials             ∂²f/∂x_i∂x_j
  - directional curvature      vᵀHv
  - Laplacian                  Δf

Input:
  CSV created by build_adam_nestynet_operator_metrics.py

Notes:
  - Directional-derivative, directional-curvature, and Laplacian panels have
    one scalar metric per equation.
  - The mixed-partial panel aggregates off-diagonal Hessian entries within each
    equation by taking the per-model median over all i<j pairs before plotting.
    This keeps long equations from dominating the figure statistics.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

PANELS = (
    ("directional_derivative", r"Directional Derivative  $v\cdot\nabla f$"),
    ("mixed_partial", r"Mixed Partials  $\partial_i\partial_j f$"),
    ("directional_curvature", r"Directional Curvature  $v^\top H v$"),
    ("laplacian", r"Laplacian  $\nabla^2 f$"),
)

METRIC_CHOICES = [
    "error",
    "relative_l2",
    "mae",
    "max_error",
    "fractional_mae",
    "fractional_median",
    "fractional_p90",
    "fractional_max",
]

METRIC_LABEL = {
    "error": "Absolute Error (MAE)",
    "relative_l2": "Relative L2 Error",
    "mae": "MAE",
    "max_error": "Max Abs Error",
    "fractional_mae": "Fractional MAE",
    "fractional_median": "Median Fractional Error",
    "fractional_p90": "P90 Fractional Error",
    "fractional_max": "Max Fractional Error",
}

BASELINE_MODELS = (
    ("adam", "Adam", "o"),
    ("adam_lbfgs", "L-BFGS", "^"),
)
DEFAULT_HIGHLIGHT_EQUATIONS = ()


def _extract_eq_num(equation: str) -> int:
    m = re.match(r"pb(\d+)_", str(equation))
    if not m:
        return -1
    return int(m.group(1))


def _extract_eq_stem(equation: str) -> str:
    m = re.match(r"(pb\d+)", str(equation).strip().lower())
    if m:
        return m.group(1)
    return str(equation).strip().lower().split("_", 1)[0]


def _normalize_blocked_equations(values: Optional[list[str]]) -> set[str]:
    blocked: set[str] = set()
    for value in values or []:
        raw = str(value).strip().lower()
        if not raw:
            continue
        for token in re.split(r"[\s,]+", raw):
            if token:
                blocked.add(token)
    return blocked


def _normalize_highlight_equations(values: Optional[list[str]]) -> set[int]:
    highlighted: set[int] = set()
    for value in values or []:
        raw = str(value).strip().lower()
        if not raw:
            continue
        for token in re.split(r"[\s,]+", raw):
            if not token:
                continue
            match = re.fullmatch(r"(?:pb)?0*(\d+)", token)
            if match:
                highlighted.add(int(match.group(1)))
    return highlighted


def _highlight_mask(eq_num: np.ndarray, highlighted: set[int]) -> np.ndarray:
    if not highlighted:
        return np.zeros(eq_num.shape, dtype=bool)
    finite = np.isfinite(eq_num)
    eq_int = np.zeros(eq_num.shape, dtype=np.int64)
    eq_int[finite] = eq_num[finite].astype(np.int64)
    return finite & np.isin(eq_int, list(highlighted))


def _coerce_bool_series(values: pd.Series) -> pd.Series:
    def _to_bool(v: object) -> bool:
        if pd.isna(v):
            return False
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, float, np.integer, np.floating)):
            return float(v) != 0.0
        s = str(v).strip().lower()
        if s in {"1", "true", "t", "yes", "y"}:
            return True
        if s in {"0", "false", "f", "no", "n", ""}:
            return False
        return False

    return values.map(_to_bool)


def _metric_choice_to_column(metric: str) -> str:
    return "mae" if metric == "error" else metric


def _panel_metric(metric_kind: str, probe_metric: str, curvature_metric: str) -> Tuple[str, str]:
    metric = probe_metric if metric_kind == "directional_derivative" else curvature_metric
    return metric, _metric_choice_to_column(metric)


def _infer_ndim_from_variable(variable: object) -> int:
    mx = -1
    for part in str(variable).split(":"):
        token = part.strip()
        if token.startswith("x") and token[1:].isdigit():
            mx = max(mx, int(token[1:]))
    return mx + 1


def _ensure_ndim(df: pd.DataFrame) -> pd.DataFrame:
    if "ndim" in df.columns:
        return df

    mixed = df[df["metric_kind"] == "mixed_partial"].copy()
    if mixed.empty:
        return df

    eq_ndim = (
        mixed.groupby("equation")["variable"]
        .agg(lambda s: max((_infer_ndim_from_variable(v) for v in s), default=-1))
        .rename("ndim")
    )
    if eq_ndim.empty or int(eq_ndim.max()) < 0:
        return df

    out = df.copy()
    out = out.merge(eq_ndim, on="equation", how="left")
    return out


def _prepare_panel_data(
    df: pd.DataFrame,
    metric_kind: str,
    metric_col: str,
    min_error: float,
    aggregate_by_equation: Optional[str] = None,
) -> Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    panel = df[df["metric_kind"] == metric_kind].copy()
    if panel.empty:
        return None

    if "eq_num" not in panel.columns:
        panel["eq_num"] = panel["equation"].map(_extract_eq_num)

    if aggregate_by_equation is None:
        pivot = panel.pivot_table(
            values=metric_col,
            index=["equation", "variable", "eq_num"],
            columns="model_type",
            aggfunc="mean",
        ).reset_index()
    elif aggregate_by_equation == "median":
        aggregated = (
            panel.groupby(["equation", "eq_num", "model_type"], as_index=False)[metric_col]
            .median()
        )
        pivot = aggregated.pivot_table(
            values=metric_col,
            index=["equation", "eq_num"],
            columns="model_type",
            aggfunc="mean",
        ).reset_index()
    else:
        raise ValueError(f"Unsupported aggregate_by_equation mode: {aggregate_by_equation}")

    if "nestynet" not in pivot.columns:
        return None

    pivot = pivot.replace([np.inf, -np.inf], np.nan)
    prepared = {}
    for model_type, _, _ in BASELINE_MODELS:
        if model_type not in pivot.columns:
            continue
        model_pivot = pivot.dropna(subset=[model_type, "nestynet"])
        if model_pivot.empty:
            continue
        x_model = np.maximum(model_pivot[model_type].to_numpy(dtype=np.float64), float(min_error))
        y_nestynet = np.maximum(model_pivot["nestynet"].to_numpy(dtype=np.float64), float(min_error))
        eq_num = model_pivot["eq_num"].to_numpy(dtype=np.float64)
        prepared[model_type] = (x_model, y_nestynet, eq_num)
    return prepared or None


def _panel_stats(x_model: np.ndarray, y_nestynet: np.ndarray) -> Dict[str, float]:
    ratio = x_model / np.maximum(y_nestynet, 1e-30)
    return {
        "n": int(x_model.size),
        "median_ratio": float(np.median(ratio)),
        "nestynet_better_pct": float(100.0 * np.mean(y_nestynet < x_model)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot Adam-family MLP vs NestyNet operator-focused 2x2 scatter panels."
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default=str((Path(__file__).resolve().parent / "results" / "adam_vs_nestynet_operator_metrics.csv")),
        help="Metrics CSV produced by build_adam_nestynet_operator_metrics.py",
    )
    parser.add_argument(
        "--output_png",
        type=str,
        default=str((Path(__file__).resolve().parent / "adam_vs_nestynet_operator_scatter_2x2.pdf")),
        help="Output PDF path.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="relative_l2",
        choices=METRIC_CHOICES,
        help="Metric to use for the directional-derivative panel (default: relative_l2).",
    )
    parser.add_argument(
        "--curvature_metric",
        type=str,
        default="mae",
        choices=METRIC_CHOICES,
        help="Metric to use for mixed partials, directional curvature, and Laplacian (default: mae).",
    )
    parser.add_argument(
        "--min_error",
        type=float,
        default=1e-14,
        help="Floor applied before log-scale plotting.",
    )
    parser.add_argument(
        "--min_dim",
        type=int,
        default=None,
        help="Optional minimum input dimension to keep.",
    )
    parser.add_argument(
        "--max_dim",
        type=int,
        default=None,
        help="Optional maximum input dimension to keep.",
    )
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument(
        "--block_equations",
        nargs="*",
        default=[],
        help="Optional equation IDs to exclude (e.g., pb088 pb119). Defaults to none.",
    )
    parser.add_argument(
        "--highlight_equations",
        nargs="*",
        default=[str(eq) for eq in DEFAULT_HIGHLIGHT_EQUATIONS],
        help="Equation numbers to draw larger, e.g. 88 pb098. Pass no values to disable.",
    )
    parser.add_argument(
        "--highlight_size_scale",
        type=float,
        default=3.0,
        help="Area scale factor for highlighted markers.",
    )
    parser.add_argument(
        "--reference_accept_col",
        type=str,
        default="ref_comparison_accept",
        help="CSV column marking whether a reference should be included in the comparison.",
    )
    parser.add_argument(
        "--filter_failed_reference_stagea",
        dest="filter_failed_reference_stagea",
        action="store_true",
        default=True,
        help="Filter out rows where reference Stage-A fit failed (default: enabled).",
    )
    parser.add_argument(
        "--no_filter_failed_reference_stagea",
        dest="filter_failed_reference_stagea",
        action="store_false",
        help="Disable filtering by reference Stage-A acceptance.",
    )

    args = parser.parse_args()
    required_metric_cols = {
        _panel_metric(metric_kind, args.metric, args.curvature_metric)[1]
        for metric_kind, _ in PANELS
    }

    input_csv = Path(args.input_csv).resolve()
    output_png = Path(args.output_png).resolve()
    output_png.parent.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        raise FileNotFoundError(f"input_csv not found: {input_csv}")

    df = pd.read_csv(input_csv)
    df = _ensure_ndim(df)
    required = {"equation", "model_type", "metric_kind", "variable", *required_metric_cols}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    if "eq_num" not in df.columns:
        df["eq_num"] = df["equation"].map(_extract_eq_num)

    highlighted = _normalize_highlight_equations(args.highlight_equations)
    highlight_size_scale = max(float(args.highlight_size_scale), 1.0)

    blocked = _normalize_blocked_equations(args.block_equations)
    if blocked:
        eq_stems = df["equation"].map(_extract_eq_stem)
        keep_mask = ~eq_stems.isin(blocked)
        removed = int((~keep_mask).sum())
        if removed > 0:
            df = df.loc[keep_mask].copy()
        print(f"Blocked equations: {', '.join(sorted(blocked))} | Removed rows: {removed}")

    if args.filter_failed_reference_stagea:
        col = str(args.reference_accept_col)
        if col not in df.columns:
            if col == "ref_comparison_accept" and "ref_stagea_accept" in df.columns:
                col = "ref_stagea_accept"
                print("Reference comparison filter not found; falling back to ref_stagea_accept.")
            else:
                print(f"Reference comparison filter requested, but column '{col}' not found. Skipping this filter.")
                col = None
        if col is not None:
            keep_mask = _coerce_bool_series(df[col])
            removed = int((~keep_mask).sum())
            if removed > 0:
                df = df.loc[keep_mask].copy()
            kept_eq = int(df["equation"].nunique()) if "equation" in df.columns else -1
            print(
                f"Reference comparison filter: kept '{col}=True' | Removed rows: {removed} | "
                f"Remaining equations: {kept_eq}"
            )

    if highlighted:
        available_highlights = sorted(
            int(eq)
            for eq in set(df["eq_num"].dropna().astype(int).tolist())
            if eq in highlighted
        )
        print(
            "Highlighted equations: "
            f"{', '.join(f'pb{eq:03d}' for eq in sorted(highlighted))} | "
            f"present after filters: {', '.join(f'pb{eq:03d}' for eq in available_highlights) or 'none'} | "
            f"size scale: {highlight_size_scale:g}x"
        )

    if args.min_dim is not None or args.max_dim is not None:
        if "ndim" not in df.columns:
            raise ValueError("Dimension filter requested, but 'ndim' is unavailable in the CSV.")
        keep_mask = pd.Series(True, index=df.index)
        if args.min_dim is not None:
            keep_mask &= df["ndim"] >= int(args.min_dim)
        if args.max_dim is not None:
            keep_mask &= df["ndim"] <= int(args.max_dim)
        removed = int((~keep_mask).sum())
        if removed > 0:
            df = df.loc[keep_mask].copy()
        kept_eq = int(df["equation"].nunique()) if "equation" in df.columns else -1
        print(
            f"Dimension filter: min_dim={args.min_dim}, max_dim={args.max_dim} | "
            f"Removed rows: {removed} | Remaining equations: {kept_eq}"
        )

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.0), constrained_layout=True)
    axes_flat = axes.ravel()
    shared_scatter = None
    eq_norm = None
    eq_num_values = df["eq_num"].to_numpy(dtype=np.float64)
    finite_eq_num = eq_num_values[np.isfinite(eq_num_values)]
    if finite_eq_num.size > 0:
        eq_vmin = float(np.min(finite_eq_num))
        eq_vmax = float(np.max(finite_eq_num))
        if eq_vmax <= eq_vmin:
            eq_vmax = eq_vmin + 1.0
        eq_norm = Normalize(vmin=eq_vmin, vmax=eq_vmax)

    for ax, (metric_kind, label) in zip(axes_flat, PANELS):
        panel_metric, panel_metric_col = _panel_metric(metric_kind, args.metric, args.curvature_metric)
        aggregate_mode = "median" if metric_kind == "mixed_partial" else None
        prepared = _prepare_panel_data(
            df,
            metric_kind,
            panel_metric_col,
            args.min_error,
            aggregate_by_equation=aggregate_mode,
        )
        ax.set_title(label, fontsize=15)
        metric_label = METRIC_LABEL.get(panel_metric, panel_metric)
        ax.set_xlabel(f"MLP {metric_label}", fontsize=10)
        ax.set_ylabel(f"NestyNet {metric_label}", fontsize=10)

        if prepared is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            ax.grid(True, alpha=0.2)
            continue

        if not prepared:
            ax.text(0.5, 0.5, "No valid pairs", transform=ax.transAxes, ha="center", va="center")
            ax.grid(True, alpha=0.2)
            continue

        all_values = []
        stats_lines = []
        for model_type, label_name, marker in BASELINE_MODELS:
            model_data = prepared.get(model_type)
            if model_data is None:
                continue
            x_model, y_nestynet, eq_num = model_data
            all_values.extend([x_model, y_nestynet])
            base_size = 30 if model_type == "adam" else 36
            is_highlight = _highlight_mask(eq_num, highlighted)
            marker_sizes = np.full(eq_num.shape, float(base_size), dtype=np.float64)
            marker_sizes[is_highlight] *= highlight_size_scale
            marker_linewidths = np.full(eq_num.shape, 0.25, dtype=np.float64)
            marker_linewidths[is_highlight] = 0.9
            sc = ax.scatter(
                x_model,
                y_nestynet,
                c=eq_num,
                cmap="viridis",
                norm=eq_norm,
                marker=marker,
                alpha=0.75,
                s=marker_sizes,
                edgecolors="black",
                linewidths=marker_linewidths,
            )
            if shared_scatter is None:
                shared_scatter = sc
            s = _panel_stats(x_model, y_nestynet)
            stats_lines.append(
                f"{label_name}: N={s['n']}, med {s['median_ratio']:.2f}x, "
                f"NN better {s['nestynet_better_pct']:.1f}%"
            )

        if not all_values:
            ax.text(0.5, 0.5, "No valid pairs", transform=ax.transAxes, ha="center", va="center")
            ax.grid(True, alpha=0.2)
            continue

        all_concat = np.concatenate(all_values)
        lo = float(np.min(all_concat))
        hi = float(np.max(all_concat))
        if hi <= lo:
            hi = lo * 10.0

        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.1, alpha=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        # decade-only gridlines (no non-decade minor lines) on every panel
        ax.grid(True, which="major", alpha=0.25)

        txt = "\n".join(stats_lines)
        ax.text(
            0.02,
            0.98,
            txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )

    marker_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="none",
            markerfacecolor="0.65",
            markeredgecolor="black",
            markersize=7,
            linestyle="None",
            label=label,
        )
        for _, label, marker in BASELINE_MODELS
    ]
    axes_flat[0].legend(handles=marker_handles, loc="lower right", fontsize=9, frameon=True)

    if shared_scatter is not None:
        cbar = fig.colorbar(shared_scatter, ax=axes_flat.tolist(), fraction=0.03, pad=0.02)
        cbar.set_label("Equation Number (pb###)", fontsize=10)

    fig.savefig(output_png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot: {output_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
