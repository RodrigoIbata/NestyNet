# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Head-to-head comparison of a hard-normalized tilted G_Model against P_Model.

The target is a smooth 2D crescent-with-clump density on a bounded box.  We fit
the same regression target with two positive density models:

1. ``NormalizedTiltAdaptor(SegmentedAdaptor(G_Model))``
2. ``SegmentedAdaptor(P_Model)``

This is deliberately a shape-comparison example, so both arms are trained with
full-batch Predictive LM on the same grid-sampled target.  The tilted-G arm is
normalized exactly on a fixed quadrature cloud over the box, while the P_Model
arm uses its native globally-normalized quasi-GMM parameterization.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

MPL_CACHE_DIR = Path(__file__).resolve().parent / ".mpl-cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.default_setup import dtype, initialize_environment

prng_global = initialize_environment(seed=42)
torch.set_default_dtype(torch.float64)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare a hard-normalized tilted G_Model against P_Model on a 2D density fit."
    )
    parser.add_argument("--segments", type=int, default=12, help="Number of segments/components in each arm.")
    parser.add_argument("--epochs", type=int, default=120, help="Maximum LM epochs for each arm.")
    parser.add_argument("--train-grid", type=int, default=28, help="Training grid resolution per axis.")
    parser.add_argument("--val-grid", type=int, default=56, help="Validation/plot grid resolution per axis.")
    parser.add_argument("--norm-grid", type=int, default=44, help="Quadrature grid resolution per axis for the tilted-G normalizer.")
    parser.add_argument("--box-half", type=float, default=2.4, help="Half-width of the square fitting box.")
    parser.add_argument("--model-scale", type=float, default=0.1, help="Initial model parameter scale.")
    parser.add_argument("--show", action="store_true", help="Display the figure after saving.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().with_suffix(".pdf")),
        help="Output figure path.",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default=str(Path(__file__).resolve().with_suffix(".json")),
        help="Output JSON summary path.",
    )
    return parser.parse_args()


def cell_centered_grid(n: int, box_half: float, *, device: torch.device):
    dx = 2.0 * box_half / float(n)
    xs = torch.linspace(-box_half + 0.5 * dx, box_half - 0.5 * dx, n, dtype=dtype, device=device)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1).contiguous()
    weights = torch.full((pts.shape[0],), dx * dx, dtype=dtype, device=device)
    return pts, weights, xs.cpu().numpy()


def raw_crescent_density(xy: torch.Tensor) -> torch.Tensor:
    x = xy[:, 0]
    y = xy[:, 1]

    r = torch.sqrt((x + 0.65) ** 2 + y * y + 1.0e-12)
    crescent = torch.exp(-0.5 * ((r - 1.15) / 0.16) ** 2) * torch.sigmoid(9.0 * (x + 0.1))
    clump = 0.18 * torch.exp(-0.5 * (((x - 1.10) / 0.22) ** 2 + ((y + 0.55) / 0.18) ** 2))
    return (crescent + clump + 1.0e-15).unsqueeze(-1)


def normalized_target_density(xy: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
    return raw_crescent_density(xy) / z_ref


def make_target_reference(norm_grid: int, box_half: float):
    ref_x, ref_w, _ = cell_centered_grid(norm_grid, box_half, device=device)
    z_ref = torch.sum(ref_w[:, None] * raw_crescent_density(ref_x), dim=0)
    return ref_x, ref_w, z_ref


def make_regression_loader(x: torch.Tensor, y: torch.Tensor):
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=len(ds), shuffle=False, drop_last=False)


def configure_g_model_uniform(model: torch.nn.Module):
    inner = getattr(model, model.model_attr_name)
    inner.set_active_segments(torch.arange(inner.num_segments, device=device))
    with torch.no_grad():
        if inner.a_fit is not None:
            inner.a_fit.zero_()
        for p in inner.a_pieces_fixed:
            p.zero_()


def configure_p_model_grid(model: torch.nn.Module, box_half: float):
    inner = getattr(model, model.model_attr_name)
    seg = int(inner.num_segments)
    nx = int(inner.Nx_size)
    cols = int(math.ceil(math.sqrt(seg)))
    rows = int(math.ceil(seg / cols))
    xs = torch.linspace(-0.75 * box_half, 0.75 * box_half, cols, dtype=dtype, device=device)
    ys = torch.linspace(-0.75 * box_half, 0.75 * box_half, rows, dtype=dtype, device=device)
    centers = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1).reshape(-1, nx)[:seg]

    tri = torch.tril_indices(nx, nx, offset=0, device=device)
    with torch.no_grad():
        for i, bp in enumerate(inner.b_pieces_fixed):
            bp.copy_(centers[i].reshape_as(bp))
        for i, kp in enumerate(inner.K_pieces_fixed):
            kp.zero_()
            flat = kp.view(-1)
            row = i // cols
            col = i % cols
            sx = 0.55 + 0.18 * (float(col) / max(cols - 1, 1))
            sy = 0.55 + 0.18 * (float(row) / max(rows - 1, 1))
            sign_x = -1.0 if (i % 2) else 1.0
            sign_y = -1.0 if ((row + col) % 2) else 1.0
            shear = 0.22 * math.sin(0.9 * (i + 1)) * (-1.0 if (col % 2) else 1.0)
            for j in range(flat.numel()):
                a = int(tri[0, j])
                b = int(tri[1, j])
                if a == b == 0:
                    flat[j] = sign_x * (1.0 / sx)
                elif a == b == 1:
                    flat[j] = sign_y * (1.0 / sy)
                elif a == 1 and b == 0:
                    flat[j] = shear / max(sx, sy)


def make_tilt_provider(model: torch.nn.Module, norm_points: torch.Tensor, norm_weights: torch.Tensor):
    seg = torch.arange(model.base_model.num_segments, device=device)
    seg_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=seg, block_size_target=None)
    return nestynet.adaptors.NormalizedTiltAdaptor(
        seg_adapt,
        norm_points=norm_points,
        norm_weights=norm_weights,
        mass_target=1.0,
        full_block=True,
    )


def make_p_model_provider(model: torch.nn.Module):
    seg = torch.arange(model.base_model.num_segments, device=device)
    return nestynet.adaptors.SegmentedAdaptor(model, segments=seg, block_size_target=None)


def fit_arm(name: str, model: torch.nn.Module, provider_factory, train_loader, val_loader, epochs: int):
    def train_factory(_):
        provider = provider_factory()
        return nestynet.optimizer.ResidualsModule([provider], train_loader, device)

    def val_factory(_):
        provider = provider_factory()
        return nestynet.optimizer.ResidualsModule([provider], val_loader, device)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        max_iter=epochs,
        verbose=False,
        log_file=f"{name}_optimizer.log",
    )
    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        model.parameters(),
        [train_factory],
        cfg=cfg,
        residual_module_factories_val=[val_factory],
    )

    hist_train = []
    hist_val = []
    halt_epoch = None

    for epoch in range(epochs):
        loss_train, loss_val = opt.step()
        hist_train.append(float(loss_train))
        hist_val.append(float(loss_val) if loss_val is not None else float("nan"))
        if opt.state.get("halt", False):
            halt_epoch = epoch
            break

    return {
        "train_loss": hist_train,
        "val_loss": hist_val,
        "halt_epoch": halt_epoch,
        "epochs_run": len(hist_train),
    }


def evaluate_provider(provider, x: torch.Tensor) -> torch.Tensor:
    provider.eval()
    with torch.no_grad():
        return provider(x).reshape(-1, 1).detach()


def summarize_arm(name: str, provider, x_val, y_val, w_val, loss_hist):
    pred = evaluate_provider(provider, x_val)
    diff = pred - y_val
    rmse = torch.sqrt(torch.mean(diff * diff)).item()
    mae = torch.mean(diff.abs()).item()
    box_mass = torch.sum(w_val[:, None] * pred).item()
    out = {
        "name": name,
        "rmse": rmse,
        "mae": mae,
        "box_mass": box_mass,
        "epochs_run": int(loss_hist["epochs_run"]),
        "halt_epoch": loss_hist["halt_epoch"],
        "final_train_loss": float(loss_hist["train_loss"][-1]),
        "final_val_loss": float(loss_hist["val_loss"][-1]),
        "pred": pred,
    }
    if hasattr(provider, "build_cache"):
        y_zero = torch.zeros_like(y_val)
        cache = provider.build_cache((x_val, y_zero)) if "NormalizedTiltAdaptor" in type(provider).__name__ else provider.build_cache((x_val, y_zero))
        if "norm_effective_sample_size" in cache:
            ess = torch.as_tensor(cache["norm_effective_sample_size"]).reshape(-1)
            out["norm_effective_sample_size_mean"] = float(ess.mean())
            out["norm_effective_sample_size_min"] = float(ess.min())
    return out


def plot_results(output_path: Path, xs_plot, target, tilt, gmm, tilt_metrics, gmm_metrics, histories):
    n = len(xs_plot)
    target_img = target.reshape(n, n)
    tilt_img = tilt.reshape(n, n)
    gmm_img = gmm.reshape(n, n)
    err_tilt = np.abs(tilt_img - target_img)
    err_gmm = np.abs(gmm_img - target_img)

    vmax = float(max(target_img.max(), tilt_img.max(), gmm_img.max()))
    emax = float(max(err_tilt.max(), err_gmm.max()))
    extent = [xs_plot[0], xs_plot[-1], xs_plot[0], xs_plot[-1]]

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.0), constrained_layout=True)

    panels = [
        (axes[0, 0], target_img, "Target Density", vmax),
        (axes[0, 1], tilt_img, f"Tilted G  RMSE={tilt_metrics['rmse']:.3e}", vmax),
        (axes[0, 2], gmm_img, f"P_Model  RMSE={gmm_metrics['rmse']:.3e}", vmax),
        (axes[1, 0], err_tilt, f"|Tilted G - Target|  mass={tilt_metrics['box_mass']:.4f}", emax),
        (axes[1, 1], err_gmm, f"|P_Model - Target|  mass={gmm_metrics['box_mass']:.4f}", emax),
    ]

    for ax, img, title, vmax_local in panels:
        im = ax.imshow(img, origin="lower", extent=extent, cmap="viridis", aspect="equal", vmin=0.0, vmax=vmax_local)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.85)

    ax = axes[1, 2]
    ax.semilogy(histories["tilted_g"]["train_loss"], label="Tilted G train", lw=2.0)
    ax.semilogy(histories["tilted_g"]["val_loss"], label="Tilted G val", lw=1.5, ls="--")
    ax.semilogy(histories["p_model"]["train_loss"], label="P_Model train", lw=2.0)
    ax.semilogy(histories["p_model"]["val_loss"], label="P_Model val", lw=1.5, ls="--")
    ax.set_title("LM Loss Histories")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.suptitle("Normalized Tilted G_Model vs P_Model on a Curved 2D Density", fontsize=14)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    return fig


def print_summary(tilt_metrics, gmm_metrics):
    print("\nHead-to-head summary")
    print("--------------------")
    for metrics in (tilt_metrics, gmm_metrics):
        print(
            f"{metrics['name']}: "
            f"rmse={metrics['rmse']:.4e}  "
            f"mae={metrics['mae']:.4e}  "
            f"box_mass={metrics['box_mass']:.6f}  "
            f"epochs={metrics['epochs_run']}"
        )
        if "norm_effective_sample_size_mean" in metrics:
            print(
                f"    ESS mean={metrics['norm_effective_sample_size_mean']:.2f}  "
                f"ESS min={metrics['norm_effective_sample_size_min']:.2f}"
            )


def main():
    args = parse_args()

    _, _, z_ref = make_target_reference(max(args.val_grid, args.norm_grid, 96), args.box_half)

    x_train, w_train, _ = cell_centered_grid(args.train_grid, args.box_half, device=device)
    x_val, w_val, xs_plot = cell_centered_grid(args.val_grid, args.box_half, device=device)
    x_norm, w_norm, _ = cell_centered_grid(args.norm_grid, args.box_half, device=device)

    y_train = normalized_target_density(x_train, z_ref)
    y_val = normalized_target_density(x_val, z_ref)

    train_loader = make_regression_loader(x_train, y_train)
    val_loader = make_regression_loader(x_val, y_val)

    model_tilt = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, args.segments, args.model_scale, dtype, device
    ).to(device).to(dtype)
    configure_g_model_uniform(model_tilt)

    model_gmm = nestynet.nets.NestyNet_Model(
        "P_Model", 1, 2, args.segments, args.model_scale, dtype, device
    ).to(device).to(dtype)
    configure_p_model_grid(model_gmm, args.box_half)

    histories = {}
    histories["tilted_g"] = fit_arm(
        "tilted_g",
        model_tilt,
        lambda: make_tilt_provider(model_tilt, x_norm, w_norm),
        train_loader,
        val_loader,
        args.epochs,
    )
    histories["p_model"] = fit_arm(
        "p_model",
        model_gmm,
        lambda: make_p_model_provider(model_gmm),
        train_loader,
        val_loader,
        args.epochs,
    )

    tilt_provider = make_tilt_provider(model_tilt, x_norm, w_norm)
    gmm_provider = make_p_model_provider(model_gmm)

    tilt_metrics = summarize_arm("tilted_g", tilt_provider, x_val, y_val, w_val, histories["tilted_g"])
    gmm_metrics = summarize_arm("p_model", gmm_provider, x_val, y_val, w_val, histories["p_model"])

    target_np = y_val.reshape(args.val_grid, args.val_grid).detach().cpu().numpy()
    tilt_np = tilt_metrics.pop("pred").reshape(args.val_grid, args.val_grid).detach().cpu().numpy()
    gmm_np = gmm_metrics.pop("pred").reshape(args.val_grid, args.val_grid).detach().cpu().numpy()

    output_path = Path(args.output).resolve()
    summary_path = Path(args.summary).resolve()

    fig = plot_results(output_path, xs_plot, target_np, tilt_np, gmm_np, tilt_metrics, gmm_metrics, histories)

    payload = {
        "config": {
            "segments": args.segments,
            "epochs": args.epochs,
            "train_grid": args.train_grid,
            "val_grid": args.val_grid,
            "norm_grid": args.norm_grid,
            "box_half": args.box_half,
            "model_scale": args.model_scale,
        },
        "target_box_mass_val_grid": float(torch.sum(w_val[:, None] * y_val)),
        "tilted_g": tilt_metrics,
        "p_model": gmm_metrics,
        "histories": histories,
        "figure": str(output_path),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print_summary(tilt_metrics, gmm_metrics)
    print(f"\nSaved figure to {output_path}")
    print(f"Saved summary to {summary_path}")

    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
