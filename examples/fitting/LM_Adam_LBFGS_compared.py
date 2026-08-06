# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Compare Adam, LBFGS, and Predictive LM on the same DualSegmentedAdaptor model.

The model architecture matches examples/fitting/fit_dual.py:

    x -> model1 (Nx -> Nx+2) -> model2 (Nx+2 -> Ny) -> y

For a fair optimizer comparison, each method starts from the exact same
initialised dual model and is trained against the same full-batch objective.
The script saves a PDF and a JSON cache of the optimizer histories so the plot
can be regenerated later with ``--plot-only``.
"""

import argparse
import json
import math
import os
import sys
import timeit
from pathlib import Path

MPL_CACHE_DIR = Path(__file__).resolve().parent / ".mpl-cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)


# region Set up the choices for this run:
run_Adam = True
run_LBFGS = True
run_LM = True

Epochs_Adam = 10000
Epochs_LBFGS = 10000
Epochs_LM = 10000

# Data choices:
filepath = "data/pb029_I_30_3_data.csv"
requested_batch_size = 5000
ndata_select = requested_batch_size * 1
ndata_select_val = requested_batch_size * 1

# Model and parameter choices
model_base_name = "G_Model"
block_size_target = None
shuffle_parameters = False

Gmodel_scale = 0.1
num_segments = 20

# Optimizer parameters
adam_lr = 1.0e-3
adam_weight_decay = 0.0

lbfgs_lr = 1.0
lbfgs_max_iter = 20
lbfgs_history_size = 10

iter_info = 100

pdf_output_path = Path(__file__).resolve().with_suffix(".pdf")
results_output_path = Path(__file__).resolve().with_suffix(".json")
# endregion


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _now():
    """Wall-clock timestamp, synchronising the GPU first so timing is honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return timeit.default_timer()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare Adam, LBFGS, and Predictive LM on the same DualSegmentedAdaptor model."
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip optimization and regenerate the publication plot from the saved JSON histories.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(pdf_output_path),
        help="Output PDF path.",
    )
    parser.add_argument(
        "--results",
        type=str,
        default=str(results_output_path),
        help="JSON path used to save/load optimizer histories.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot window after saving.",
    )
    return parser.parse_args()


def resolve_data_path(raw_path):
    candidates = [
        Path(raw_path),
        Path(__file__).resolve().parent / raw_path,
        Path(__file__).resolve().parents[2] / raw_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find data file. Checked: {checked}")


def make_dataloaders(data_path):
    _x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(str(data_path))
    nyvars = int(y_data.shape[1])

    print("Number of x variables:", nxvars)
    print("Number of y variables:", nyvars)
    print("Number of variables output by non-linear function:", nyvars)

    dataset_train = nestynet.dataloader.PhysDataset(
        str(data_path),
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )
    dataset_val = nestynet.dataloader.PhysDataset(
        str(data_path),
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )

    if len(dataset_train) == 0 or len(dataset_val) == 0:
        raise RuntimeError("Training and validation datasets must both be non-empty.")

    if requested_batch_size < len(dataset_train):
        print(
            f"Requested batch_size={requested_batch_size}, "
            f"but using full-batch train={len(dataset_train)} for a fair optimizer comparison."
        )

    train_loader = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=len(dataset_train),
        shuffle=False,
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=len(dataset_val),
        shuffle=False,
        drop_last=False,
    )

    print("Device:", device)
    print("Data type:", dtype)
    print("Size of datasets: training:", len(dataset_train), "validation:", len(dataset_val))

    return nxvars, nyvars, train_loader, val_loader


def create_dual_adaptor(nxvars, nyvars):
    nout_mid = nxvars + 2

    model1 = nestynet.nets.NestyNet_Model(
        model_base_name,
        nout_mid,
        nxvars,
        num_segments,
        Gmodel_scale,
        dtype,
        device,
        seg_width=1,
    ).to(device).to(dtype)

    model2 = nestynet.nets.NestyNet_Model(
        model_base_name,
        nyvars,
        nout_mid,
        num_segments,
        Gmodel_scale,
        dtype,
        device,
    ).to(device).to(dtype)

    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
        model1,
        segments=torch.arange(num_segments),
        block_size_target=None,
        shuffle_parameters=shuffle_parameters,
    )
    # Only the final stage uses parameter batching, matching fit_dual.py.
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
        model2,
        segments=torch.arange(num_segments),
        block_size_target=block_size_target,
        shuffle_parameters=shuffle_parameters,
    )

    adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2).to(device)
    adapt.to(dtype)
    return adapt


def clone_state_dict(module):
    out = {}
    for key, value in module.state_dict().items():
        if torch.is_tensor(value):
            out[key] = value.detach().cpu().clone()
        else:
            out[key] = value
    return out


def unpack_batch(batch):
    x_batch, y_batch, *_ = batch
    return x_batch.to(device), y_batch.to(device)


def forward_mse_tensor(adapt, dataloader):
    total_squared_error = None
    total_elements = 0

    for batch in dataloader:
        x_batch, y_batch = unpack_batch(batch)
        y_pred = adapt(x_batch)
        batch_squared_error = (y_pred - y_batch).abs().pow(2).sum()
        total_squared_error = (
            batch_squared_error
            if total_squared_error is None
            else total_squared_error + batch_squared_error
        )
        total_elements += int(y_batch.numel())

    if total_squared_error is None or total_elements == 0:
        raise RuntimeError("Cannot compute MSE on an empty dataloader.")

    return total_squared_error / total_elements


def compute_forward_mse(adapt, dataloader):
    was_training = adapt.training
    adapt.eval()
    with torch.no_grad():
        mse = float(forward_mse_tensor(adapt, dataloader).item())
    if was_training:
        adapt.train()
    return mse


def initialise_history(label, adapt, train_loader, val_loader, reference_train_mse, reference_val_mse):
    train_mse0 = compute_forward_mse(adapt, train_loader)
    val_mse0 = compute_forward_mse(adapt, val_loader)

    if not math.isclose(train_mse0, reference_train_mse, rel_tol=1e-10, abs_tol=1e-10):
        raise RuntimeError(
            f"{label} does not match the reference initial training MSE: "
            f"{train_mse0:.6e} vs {reference_train_mse:.6e}"
        )
    if not math.isclose(val_mse0, reference_val_mse, rel_tol=1e-10, abs_tol=1e-10):
        raise RuntimeError(
            f"{label} does not match the reference initial validation MSE: "
            f"{val_mse0:.6e} vs {reference_val_mse:.6e}"
        )

    return {
        "epochs": [0],
        "train_mse": [train_mse0],
        "val_mse": [val_mse0],
        "times": [0.0],
    }


def maybe_log_progress(label, epoch, max_epochs, train_mse, val_mse, start_time):
    if epoch == 1 or epoch == max_epochs or epoch % iter_info == 0:
        elapsed_hours = (timeit.default_timer() - start_time) / 3600.0
        print(
            f"{label:>5} epoch [{epoch}/{max_epochs}], "
            f"train mse: {train_mse:.6e}, val mse: {val_mse:.6e}, "
            f"elapsed time: {elapsed_hours:.4f} h"
        )


def make_result(label, history, elapsed_seconds):
    val_mse = history["val_mse"]
    best_idx = min(range(len(val_mse)), key=val_mse.__getitem__)
    return {
        "label": label,
        "history": history,
        "elapsed_seconds": elapsed_seconds,
        "best_val_mse": val_mse[best_idx],
        "best_val_epoch": history["epochs"][best_idx],
        "final_train_mse": history["train_mse"][-1],
        "final_val_mse": val_mse[-1],
        "epochs_run": history["epochs"][-1],
    }


def build_metadata(data_path):
    return {
        "data_path": str(data_path),
        "data_name": data_path.name,
        "num_segments": int(num_segments),
        "model": "DualSegmentedAdaptor",
        "objective": "full-batch forward MSE",
        "epochs": {
            "Adam": int(Epochs_Adam),
            "LBFGS": int(Epochs_LBFGS),
            "LM": int(Epochs_LM),
        },
    }


def save_results_json(results, results_path, metadata):
    payload = {
        "metadata": metadata,
        "results": results,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Saved optimizer histories to {results_path}")


def load_results_json(results_path):
    if not results_path.exists():
        raise FileNotFoundError(
            f"No saved results found at {results_path}. "
            "Run the script once without --plot-only to generate them."
        )

    with results_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict) or "results" not in payload:
        raise RuntimeError(f"Results file {results_path} is not in the expected JSON format.")

    metadata = payload.get("metadata", {})
    raw_results = payload["results"]
    if not isinstance(raw_results, list) or not raw_results:
        raise RuntimeError(f"Results file {results_path} does not contain any optimizer histories.")

    results = []
    for index, result in enumerate(raw_results):
        if not isinstance(result, dict) or "history" not in result:
            raise RuntimeError(f"Malformed result entry at index {index} in {results_path}.")
        label = result.get("label", f"Method {index + 1}")
        elapsed_seconds = float(result.get("elapsed_seconds", float("nan")))
        results.append(make_result(label, result["history"], elapsed_seconds))

    return metadata, results


def run_adam(nxvars, nyvars, train_loader, val_loader, initial_state, reference_train_mse, reference_val_mse):
    adapt = create_dual_adaptor(nxvars, nyvars)
    adapt.load_state_dict(initial_state)
    optimizer = torch.optim.Adam(adapt.parameters(), lr=adam_lr, weight_decay=adam_weight_decay)

    history = initialise_history("Adam", adapt, train_loader, val_loader, reference_train_mse, reference_val_mse)
    start_time = timeit.default_timer()
    opt_seconds = 0.0

    for epoch in range(1, Epochs_Adam + 1):
        adapt.train()
        step_start = _now()
        optimizer.zero_grad()
        loss = forward_mse_tensor(adapt, train_loader)
        loss.backward()
        optimizer.step()
        opt_seconds += _now() - step_start

        train_mse = compute_forward_mse(adapt, train_loader)
        val_mse = compute_forward_mse(adapt, val_loader)
        history["epochs"].append(epoch)
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["times"].append(opt_seconds)
        maybe_log_progress("Adam", epoch, Epochs_Adam, train_mse, val_mse, start_time)

    return make_result("Adam", history, opt_seconds)


def run_lbfgs(nxvars, nyvars, train_loader, val_loader, initial_state, reference_train_mse, reference_val_mse):
    adapt = create_dual_adaptor(nxvars, nyvars)
    adapt.load_state_dict(initial_state)
    optimizer = torch.optim.LBFGS(
        adapt.parameters(),
        lr=lbfgs_lr,
        max_iter=lbfgs_max_iter,
        history_size=lbfgs_history_size,
        line_search_fn="strong_wolfe",
    )

    history = initialise_history("LBFGS", adapt, train_loader, val_loader, reference_train_mse, reference_val_mse)
    start_time = timeit.default_timer()
    opt_seconds = 0.0

    for epoch in range(1, Epochs_LBFGS + 1):
        adapt.train()

        def closure():
            optimizer.zero_grad()
            loss = forward_mse_tensor(adapt, train_loader)
            loss.backward()
            return loss

        step_start = _now()
        optimizer.step(closure)
        opt_seconds += _now() - step_start

        train_mse = compute_forward_mse(adapt, train_loader)
        val_mse = compute_forward_mse(adapt, val_loader)
        history["epochs"].append(epoch)
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["times"].append(opt_seconds)
        maybe_log_progress("LBFGS", epoch, Epochs_LBFGS, train_mse, val_mse, start_time)

    return make_result("LBFGS", history, opt_seconds)


def run_lm(nxvars, nyvars, train_loader, val_loader, initial_state, reference_train_mse, reference_val_mse):
    adapt = create_dual_adaptor(nxvars, nyvars)
    adapt.load_state_dict(initial_state)

    history = initialise_history("LM", adapt, train_loader, val_loader, reference_train_mse, reference_val_mse)

    def train_factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[adapt],
            dataloader=train_loader,
            device=device,
        )

    def val_factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[adapt],
            dataloader=val_loader,
            device=device,
        )

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        max_iter=Epochs_LM,
        iter_info=iter_info,
        chisq_tol=1e-20,  # effectively disable the early convergence halt so LM runs all epochs
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(adapt.parameters()),
        [train_factory],
        residual_module_factories_val=[val_factory],
        cfg=cfg,
    )

    start_time = timeit.default_timer()
    opt_seconds = 0.0

    for epoch in range(1, Epochs_LM + 1):
        step_start = _now()
        optimizer.step()
        opt_seconds += _now() - step_start

        train_mse = compute_forward_mse(adapt, train_loader)
        val_mse = compute_forward_mse(adapt, val_loader)

        history["epochs"].append(epoch)
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["times"].append(opt_seconds)
        maybe_log_progress("LM", epoch, Epochs_LM, train_mse, val_mse, start_time)

        if optimizer.state["halt"]:
            print(f"LM halted at epoch {epoch}")
            break

    return make_result("LM", history, opt_seconds)


def print_summary(results):
    print("\n" + "=" * 88)
    print("DualSegmentedAdaptor optimizer comparison")
    print("=" * 88)
    print(
        f"{'Method':<10} {'Epochs':>8} {'Best val MSE':>18} {'Best epoch':>12} "
        f"{'Final val MSE':>18} {'Elapsed (s)':>14}"
    )
    print("-" * 88)
    for result in results:
        print(
            f"{result['label']:<10} {result['epochs_run']:>8d} "
            f"{result['best_val_mse']:>18.6e} {result['best_val_epoch']:>12d} "
            f"{result['final_val_mse']:>18.6e} {result['elapsed_seconds']:>14.2f}"
        )


def resolve_times(history, result, epochs):
    """Per-step wall-clock seconds for the time panel.

    Uses the recorded per-step ``times`` when present.  For older caches that
    only stored a single total ``elapsed_seconds`` it falls back to a linear
    interpolation, which is approximate (it assumes a uniform per-step cost);
    re-running the script without ``--plot-only`` records exact per-step times.
    """
    times = history.get("times")
    if times is not None and len(times) == len(epochs):
        return list(times)
    total = float(result.get("elapsed_seconds", float("nan")))
    if not math.isfinite(total) or not epochs:
        return [float(e) for e in epochs]
    last = epochs[-1] if epochs[-1] else 1
    return [total * (e / last) for e in epochs]


def save_comparison_plot(results, output_path, metadata, *, show_plot=False):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    label_fontsize = 15
    tick_fontsize = 15
    legend_fontsize = 14
    formula_fontsize = 18
    formula_text = (
        r"$\frac{x_0 \sin^2\left(\frac{x_2 x_1}{2}\right)}"
        r"{\sin^2\left(\frac{x_1}{2}\right)}$"
    )

    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not colors:
        colors = list(plt.get_cmap("tab10").colors)

    method_handles = []
    finite_y = []
    for idx, result in enumerate(results):
        history = result["history"]
        color = colors[idx % len(colors)]
        epochs = history["epochs"]
        train = history["train_mse"]
        val = history["val_mse"]
        finite_y.extend(v for v in train + val if v > 0)

        ax.plot(epochs, train, color=color, linestyle=":", linewidth=2.1, alpha=0.95)
        ax.plot(epochs, val, color=color, linestyle="-", linewidth=2.2, alpha=0.95)

        # Total optimizer wall-clock time, annotated in the legend label.
        secs = resolve_times(history, result, epochs)[-1]
        method_handles.append(
            Line2D([0], [0], color=color, linestyle="-", linewidth=2.2,
                   label=f"{result['label']} ({secs:.0f}\\,s)".replace("\\,", " "))
        )

    style_handles = [
        Line2D([0], [0], color="black", linestyle=":", linewidth=2.1, label="Training"),
        Line2D([0], [0], color="black", linestyle="-", linewidth=2.2, label="Validation"),
    ]
    legend_handles = method_handles + style_handles

    ax.set_xlabel("Optimizer step", fontsize=label_fontsize)
    ax.set_ylabel("MSE", fontsize=label_fontsize)
    ax.set_yscale("log")
    ax.tick_params(axis="both", which="major", labelsize=tick_fontsize)
    ax.tick_params(axis="both", which="minor", labelsize=tick_fontsize - 1)
    ax.grid(True, which="both", alpha=0.22)
    ax.set_box_aspect(1)
    if finite_y:
        ax.set_ylim(bottom=0.5 * min(finite_y), top=2.0 * max(finite_y))

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        title="method (total wall-clock)",
        title_fontsize=legend_fontsize - 2,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="black",
        facecolor="white",
        fontsize=legend_fontsize,
        borderpad=0.6,
        labelspacing=0.45,
        handlelength=2.5,
    )

    ax.text(0.155, 0.94, formula_text, transform=ax.transAxes,
            ha="left", va="top", fontsize=formula_fontsize)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved comparison plot to {output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    args = parse_args()
    output_path = Path(args.output).expanduser().resolve()
    results_path = Path(args.results).expanduser().resolve()

    if args.plot_only:
        metadata, results = load_results_json(results_path)
        print_summary(results)
        save_comparison_plot(results, output_path, metadata, show_plot=args.show)
        raise SystemExit(0)

    data_path = resolve_data_path(filepath)
    print(f"Loading data from: {data_path}")

    nxvars, nyvars, train_loader, val_loader = make_dataloaders(data_path)

    reference_adapt = create_dual_adaptor(nxvars, nyvars)
    initial_state = clone_state_dict(reference_adapt)
    reference_train_mse = compute_forward_mse(reference_adapt, train_loader)
    reference_val_mse = compute_forward_mse(reference_adapt, val_loader)
    print(
        "Shared initial MSE:",
        f"train={reference_train_mse:.6e},",
        f"validation={reference_val_mse:.6e}",
    )

    results = []
    if run_Adam:
        results.append(
            run_adam(
                nxvars,
                nyvars,
                train_loader,
                val_loader,
                initial_state,
                reference_train_mse,
                reference_val_mse,
            )
        )
    if run_LBFGS:
        results.append(
            run_lbfgs(
                nxvars,
                nyvars,
                train_loader,
                val_loader,
                initial_state,
                reference_train_mse,
                reference_val_mse,
            )
        )
    if run_LM:
        results.append(
            run_lm(
                nxvars,
                nyvars,
                train_loader,
                val_loader,
                initial_state,
                reference_train_mse,
                reference_val_mse,
            )
        )

    if not results:
        raise RuntimeError("At least one optimizer must be enabled.")

    metadata = build_metadata(data_path)
    save_results_json(results, results_path, metadata)
    print_summary(results)
    save_comparison_plot(results, output_path, metadata, show_plot=args.show)
