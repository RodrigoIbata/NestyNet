# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Plot the derivative-gap collapse figure.

Panel (a): measured gradient error ||grad e|| against the interpolation
(Gagliardo--Nirenberg) prediction sqrt(||e|| * ||hess e||), log-log, one point
per (equation, model family). If the interpolation law is tight, all points
collapse onto the diagonal regardless of model family or error magnitude.

Panel (b): distribution of the ratio ||grad e|| / sqrt(||e|| * ||hess e||)
per model family, quantifying the tightness of the law.

Input:
  CSV created by build_derivative_gap_metrics.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

# (model_type, legend label, marker, color); colors validated for CVD safety.
MODEL_STYLES = (
    ("adam", "Adam MLP", "o", "#0072B2"),
    ("adam_lbfgs", "L-BFGS MLP", "^", "#E69F00"),
    ("nestynet", "NestyNet", "s", "#B41E2D"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot the derivative-gap collapse figure.")
    parser.add_argument(
        "--input_csv",
        type=str,
        default=str((SCRIPT_DIR / "results" / "derivative_gap_metrics.csv").resolve()),
    )
    parser.add_argument(
        "--output_pdf",
        type=str,
        default=str((SCRIPT_DIR / "results" / "derivative_gap_collapse.pdf").resolve()),
    )
    parser.add_argument(
        "--output_png",
        type=str,
        default=str((SCRIPT_DIR / "results" / "derivative_gap_collapse.png").resolve()),
    )
    parser.add_argument(
        "--filter_failed_reference_stagea",
        action="store_true",
        default=False,
        help="Keep only equations with ref_comparison_accept=True (paper convention).",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if args.filter_failed_reference_stagea and "ref_comparison_accept" in df.columns:
        df = df[df["ref_comparison_accept"] == True]  # noqa: E712

    ok = (
        np.isfinite(df["value_err_rms"]) & (df["value_err_rms"] > 0)
        & np.isfinite(df["grad_err_rms"]) & (df["grad_err_rms"] > 0)
        & np.isfinite(df["hess_err_rms"]) & (df["hess_err_rms"] > 0)
    )
    dropped = int((~ok).sum())
    if dropped:
        print(f"Dropped {dropped} rows with non-finite or zero norms.")
    df = df[ok].copy()

    df["gn_bound"] = np.sqrt(df["value_err_rms"] * df["hess_err_rms"])
    df["ratio"] = df["grad_err_rms"] / df["gn_bound"]

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(11.0, 4.6),
        gridspec_kw={"width_ratios": [1.25, 1.0]},
        constrained_layout=True,
    )

    # --- Panel (a): collapse scatter ---
    lo = min(df["gn_bound"].min(), df["grad_err_rms"].min()) / 3.0
    hi = max(df["gn_bound"].max(), df["grad_err_rms"].max()) * 3.0
    diag = np.array([lo, hi])
    ax_a.plot(diag, diag, ls="--", lw=1.0, color="0.35", zorder=1)
    ax_a.fill_between(diag, diag / 2.0, diag * 2.0, color="0.85", alpha=0.45, zorder=0, lw=0)

    for model_type, label, marker, color in MODEL_STYLES:
        g = df[df["model_type"] == model_type]
        ax_a.scatter(
            g["gn_bound"],
            g["grad_err_rms"],
            s=26,
            marker=marker,
            facecolors=color,
            edgecolors="white",
            linewidths=0.4,
            alpha=0.80,
            zorder=3,
            label=label,
        )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.set_xlabel(
        r"interpolation prediction  "
        r"$\left(\Vert e\Vert_{L^2}\,|e|_{H^2}\right)^{1/2}$",
        fontsize=13,
    )
    ax_a.set_ylabel(r"measured gradient error  $\Vert\nabla e\Vert_{L^2}$", fontsize=13)
    ax_a.set_title("(a)  Derivative-gap collapse", fontsize=15)
    ax_a.grid(True, which="major", ls=":", lw=0.5, color="0.85")
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper left", fontsize=10, framealpha=0.9)
    ax_a.text(
        0.97,
        0.04,
        f"{df['equation'].nunique()} equations $\\times$ 3 model families\n"
        "dashed: $y=x$;  band: factor 2",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="0.25",
    )

    # --- Panel (b): ratio distribution ---
    bins = np.linspace(0.4, 1.4, 26)
    for model_type, label, _marker, color in MODEL_STYLES:
        g = df[df["model_type"] == model_type]
        ax_b.hist(
            g["ratio"],
            bins=bins,
            histtype="step",
            lw=1.8,
            color=color,
            label=f"{label}  (median {g['ratio'].median():.2f})",
        )
    ax_b.axvline(1.0, ls="--", lw=1.0, color="0.35")
    ax_b.set_xlabel(
        r"tightness ratio  "
        r"$\rho_e = \Vert\nabla e\Vert_{L^2}\,/\,\left(\Vert e\Vert_{L^2}\,|e|_{H^2}\right)^{1/2}$",
        fontsize=13,
    )
    ax_b.set_ylabel("equations", fontsize=13)
    ax_b.set_title("(b)  Tightness of the interpolation law", fontsize=15)
    ax_b.grid(True, which="major", ls=":", lw=0.5, color="0.85")
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper left", fontsize=9, framealpha=0.9)

    for out in (args.output_pdf, args.output_png):
        if out:
            fig.savefig(out, dpi=200, bbox_inches="tight")
            print(f"Saved: {out}")

    # Console summary
    for model_type, label, _m, _c in MODEL_STYLES:
        g = df[df["model_type"] == model_type]
        q = np.percentile(g["ratio"], [5, 50, 95])
        span = g["grad_err_rms"].max() / g["grad_err_rms"].min()
        print(
            f"{label:12s} n={len(g):3d}  ratio 5/50/95%: {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}"
            f"  | grad-err dynamic range: 10^{np.log10(span):.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
