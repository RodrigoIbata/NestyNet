# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Print the dimension-stratified Adam-vs-NestyNet improvement for each operator panel
(directional derivative, mixed partials, directional curvature, Laplacian).

The script reuses the helpers from ``plot_adam_nestynet_operator_scatter_2x2`` so that
the per-slice ``median Adam/NestyNet`` numbers reproduce the figure inset exactly when
the same filters are applied (default: block ``pb088``, require ``ref_stagea_accept``,
clamp values to ``--min_error`` before taking the ratio).

Default slices match the paper paragraph: 2D, 3D, 4D, aggregated 2-4D, and ≥5D.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_adam_nestynet_operator_scatter_2x2 import (  # noqa: E402
    METRIC_CHOICES,
    PANELS,
    _coerce_bool_series,
    _ensure_ndim,
    _extract_eq_num,
    _extract_eq_stem,
    _normalize_blocked_equations,
    _panel_metric,
    _panel_stats,
    _prepare_panel_data,
)

Slice = Tuple[str, Optional[int], Optional[int]]


def _parse_slices(spec: List[str]) -> List[Slice]:
    """
    Parse slice specs like '2', '2-4', '5+', '5-', or 'all' into (label, lo, hi) tuples.
    lo and hi are inclusive; None means open-ended on that side.
    """
    out: List[Slice] = []
    for raw in spec:
        token = str(raw).strip()
        if not token:
            continue
        if token.lower() == "all":
            out.append(("All", None, None))
            continue
        m_range = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", token)
        m_open_high = re.fullmatch(r"\s*(\d+)\s*[+]\s*", token) or re.fullmatch(r"\s*(\d+)\s*-\s*", token)
        m_open_low = re.fullmatch(r"\s*-\s*(\d+)\s*", token)
        m_exact = re.fullmatch(r"\s*(\d+)\s*", token)
        if m_range:
            lo, hi = int(m_range.group(1)), int(m_range.group(2))
            label = f"{lo}D" if lo == hi else f"{lo}-{hi}D"
            out.append((label, lo, hi))
        elif m_open_high:
            lo = int(m_open_high.group(1))
            out.append((f"≥{lo}D", lo, None))
        elif m_open_low:
            hi = int(m_open_low.group(1))
            out.append((f"≤{hi}D", None, hi))
        elif m_exact:
            v = int(m_exact.group(1))
            out.append((f"{v}D", v, v))
        else:
            raise ValueError(f"Could not parse slice spec: {token!r}")
    return out


def _apply_common_filters(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if "eq_num" not in df.columns:
        df["eq_num"] = df["equation"].map(_extract_eq_num)

    blocked = _normalize_blocked_equations(args.block_equations)
    if blocked:
        eq_stems = df["equation"].map(_extract_eq_stem)
        keep = ~eq_stems.isin(blocked)
        removed = int((~keep).sum())
        df = df.loc[keep].copy()
        print(f"Blocked equations: {', '.join(sorted(blocked))} | Removed rows: {removed}")

    if args.filter_failed_reference_stagea:
        col = str(args.reference_accept_col)
        if col not in df.columns:
            print(f"Reference Stage-A filter requested, but column '{col}' not found. Skipping.")
        else:
            keep = _coerce_bool_series(df[col])
            removed = int((~keep).sum())
            df = df.loc[keep].copy()
            kept_eq = int(df["equation"].nunique())
            print(
                f"Reference Stage-A filter: kept '{col}=True' | Removed rows: {removed} | "
                f"Remaining equations: {kept_eq}"
            )
    return df


def _slice_df(df: pd.DataFrame, lo: Optional[int], hi: Optional[int]) -> pd.DataFrame:
    if "ndim" not in df.columns:
        raise ValueError("Column 'ndim' is unavailable; nothing to stratify by.")
    mask = pd.Series(True, index=df.index)
    if lo is not None:
        mask &= df["ndim"] >= int(lo)
    if hi is not None:
        mask &= df["ndim"] <= int(hi)
    return df.loc[mask].copy()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dimension-stratified Adam/NestyNet improvement for operator panels."
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default=str((SCRIPT_DIR / "results" / "adam_vs_nestynet_operator_metrics.csv")),
        help="Metrics CSV produced by build_adam_nestynet_operator_metrics.py.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="relative_l2",
        choices=METRIC_CHOICES,
        help="Metric for the directional-derivative panel (matches plotter default).",
    )
    parser.add_argument(
        "--curvature_metric",
        type=str,
        default="mae",
        choices=METRIC_CHOICES,
        help="Metric for mixed-partial / directional-curvature / Laplacian panels.",
    )
    parser.add_argument(
        "--min_error",
        type=float,
        default=1e-14,
        help="Floor applied to per-row errors before computing the ratio (matches plotter).",
    )
    parser.add_argument(
        "--slices",
        nargs="*",
        default=["all", "2", "3", "4", "2-4", "5+"],
        help="Dimension slices to report (e.g. 'all', '2', '2-4', '5+'). Inclusive bounds.",
    )
    parser.add_argument(
        "--block_equations",
        nargs="*",
        default=["pb088"],
        help="Equation IDs to exclude (matches plotter default).",
    )
    parser.add_argument(
        "--reference_accept_col",
        type=str,
        default="ref_stagea_accept",
        help="CSV column marking reference Stage-A acceptance.",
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
        help="Disable Stage-A acceptance filtering.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Optional path to write the breakdown as a CSV (long format).",
    )

    args = parser.parse_args()
    slices = _parse_slices(args.slices)

    input_csv = Path(args.input_csv).resolve()
    if not input_csv.exists():
        raise FileNotFoundError(f"input_csv not found: {input_csv}")

    df = pd.read_csv(input_csv)
    df = _ensure_ndim(df)

    required_cols = {"equation", "model_type", "metric_kind", "variable"}
    panel_metric_cols = {
        _panel_metric(metric_kind, args.metric, args.curvature_metric)[1]
        for metric_kind, _ in PANELS
    }
    missing = [c for c in (required_cols | panel_metric_cols) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    df = _apply_common_filters(df, args)

    rows: List[dict] = []
    for metric_kind, panel_label in PANELS:
        panel_metric_name, panel_metric_col = _panel_metric(
            metric_kind, args.metric, args.curvature_metric
        )
        aggregate_mode = "median" if metric_kind == "mixed_partial" else None

        print()
        print(f"=== {panel_label} | metric={panel_metric_name} (col='{panel_metric_col}') ===")
        print(f"{'slice/baseline':<16}{'N':>6}    {'median baseline/NestyNet':>26}    {'NestyNet better':>16}")

        for label, lo, hi in slices:
            sub = _slice_df(df, lo, hi)
            prepared = _prepare_panel_data(
                sub,
                metric_kind,
                panel_metric_col,
                args.min_error,
                aggregate_by_equation=aggregate_mode,
            )
            if not prepared:
                print(f"{label:<16}{0:>6}    {'(no data)':>26}    {'-':>16}")
                rows.append({
                    "panel": metric_kind, "metric": panel_metric_name, "baseline": None,
                    "slice": label, "n": 0, "median_ratio": np.nan,
                    "nestynet_better_pct": np.nan,
                })
                continue
            # _prepare_panel_data returns {model_type: (x_model, y_nestynet, eq_num)};
            # report each baseline (Adam and L-BFGS) against NestyNet.
            for baseline, tag in (("adam", "Adam"), ("adam_lbfgs", "L-BFGS")):
                if baseline not in prepared:
                    continue
                x_model, y_nestynet, _ = prepared[baseline]
                s = _panel_stats(x_model, y_nestynet)
                print(
                    f"{label + '/' + tag:<16}{s['n']:>6}    {s['median_ratio']:>25.2f}x    "
                    f"{s['nestynet_better_pct']:>15.1f}%"
                )
                rows.append({
                    "panel": metric_kind,
                    "metric": panel_metric_name,
                    "baseline": baseline,
                    "slice": label,
                    "n": s["n"],
                    "median_ratio": s["median_ratio"],
                    "nestynet_better_pct": s["nestynet_better_pct"],
                })

    if args.output_csv:
        out_path = Path(args.output_csv).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print()
        print(f"Wrote breakdown CSV: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
