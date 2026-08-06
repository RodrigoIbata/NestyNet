# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Fit a table containing continuous, binary, categorical, and discrete columns.

This example uses ``MixedFeatureEncoder`` through ``PhysDataset``.  Continuous
columns are standardized, a bool is encoded as one centered binary feature, a
nominal material column uses effect coding, and the ordered layer count uses a
thermometer basis.  After fitting, ``TabularSurrogate`` maps analytic gradients
back to the original continuous units and evaluates finite counterfactual
contrasts for the discrete columns.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import pandas as pd
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment

MATERIALS = ("silicate", "carbon", "ice")
MATERIAL_PARAMS = {
    "silicate": (1.10, -0.35, 1.80, 0.10),
    "carbon": (0.75, 0.25, 2.40, -0.18),
    "ice": (1.35, 0.55, 1.35, 0.28),
}
LAYER_EFFECT = np.asarray([-0.24, 0.02, 0.18, 0.43])


def make_table(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.uniform(-1.5, 1.5, n),
            "temperature": rng.uniform(-1.0, 1.0, n),
            "material": rng.choice(MATERIALS, n),
            "coated": rng.integers(0, 2, n).astype(bool),
            "layers": rng.integers(1, 5, n),
        }
    )


def _material_arrays(frame: pd.DataFrame):
    pars = np.asarray([MATERIAL_PARAMS[m] for m in frame["material"]], dtype=float)
    return pars[:, 0], pars[:, 1], pars[:, 2], pars[:, 3]


def response(frame: pd.DataFrame) -> np.ndarray:
    x = frame["x"].to_numpy(dtype=float)
    t = frame["temperature"].to_numpy(dtype=float)
    coated = frame["coated"].to_numpy(dtype=bool).astype(float)
    layers = frame["layers"].to_numpy(dtype=int)
    amp, center, steepness, offset = _material_arrays(frame)
    y = (
        offset
        + 0.18 * x
        + amp * np.tanh(steepness * (x - center))
        + 0.22 * t
        + 0.09 * t * t
        + LAYER_EFFECT[layers - 1]
        + 0.05 * (layers - 2.5) * x
        + coated * (0.32 - 0.24 * np.tanh(1.4 * (x + 0.15)) + 0.08 * t)
    )
    return y[:, None]


def response_gradient(frame: pd.DataFrame) -> np.ndarray:
    x = frame["x"].to_numpy(dtype=float)
    t = frame["temperature"].to_numpy(dtype=float)
    coated = frame["coated"].to_numpy(dtype=bool).astype(float)
    layers = frame["layers"].to_numpy(dtype=int)
    amp, center, steepness, _ = _material_arrays(frame)
    dx = (
        0.18
        + amp * steepness / np.cosh(steepness * (x - center)) ** 2
        + 0.05 * (layers - 2.5)
        - coated * 0.24 * 1.4 / np.cosh(1.4 * (x + 0.15)) ** 2
    )
    dt = 0.22 + 0.18 * t + 0.08 * coated
    return np.stack([dx, dt], axis=1)


def replace_column(frame: pd.DataFrame, column: str, value) -> pd.DataFrame:
    out = frame.copy()
    out[column] = value
    return out


def build_optimizer(model, adaptor, train_loader, val_loader, device, epochs):
    def factory(dataloader):
        def make(_optim):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--segments", type=int, default=16)
    parser.add_argument("--train-size", type=int, default=800)
    parser.add_argument("--validation-size", type=int, default=300)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--plot-file", type=str, default=None)
    args = parser.parse_args()

    initialize_environment(seed=7)
    torch.set_num_threads(max(1, int(args.threads)))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    n_total = int(args.train_size + args.validation_size)
    raw = make_table(n_total, seed=11)
    y = response(raw)

    encoder = nestynet.MixedFeatureEncoder(
        feature_types={
            "x": "continuous",
            "temperature": "continuous",
            "material": "categorical",
            "coated": "binary",
            "layers": "thermometer",
        },
        categories={
            "material": MATERIALS,
            "coated": (False, True),
            "layers": (1, 2, 3, 4),
        },
        categorical_encoding="effect",
    )

    dataset_train = nestynet.PhysDataset(
        X_data=raw,
        y_data=y,
        mode="train",
        ndata_select=args.train_size,
        ndata_select_val=args.validation_size,
        split_policy="random",
        split_seed=17,
        use_cache=False,
        feature_encoder=encoder,
        fit_feature_encoder=True,
    )
    dataset_val = nestynet.PhysDataset(
        X_data=raw,
        y_data=y,
        mode="validation",
        ndata_select=args.train_size,
        ndata_select_val=args.validation_size,
        split_policy="random",
        split_seed=17,
        use_cache=False,
        feature_encoder=encoder,
    )
    train_loader = torch.utils.data.DataLoader(
        dataset_train, batch_size=len(dataset_train), shuffle=False, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(
        dataset_val, batch_size=len(dataset_val), shuffle=False, drop_last=False
    )

    model = nestynet.NestyNet_Model(
        "G_Model",
        1,
        dataset_train.Nxvars,
        args.segments,
        0.05,
        dtype,
        device,
        seg_width=1,
    ).to(device=device, dtype=dtype)
    adaptor = nestynet.adaptors.SegmentedAdaptor(
        model, segments=torch.arange(args.segments, device=device)
    )
    optimizer = build_optimizer(model, adaptor, train_loader, val_loader, device, args.epochs)

    print("Mixed-column encoding:\n" + encoder.summary().to_string(index=False))
    print(
        f"\nraw inputs={encoder.n_features_in_}, encoded inputs={encoder.n_features_out_}, "
        f"model parameters={sum(p.numel() for p in model.parameters())}"
    )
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

    start = time.perf_counter()
    for epoch in range(args.epochs + 1):
        loss, _ = optimizer.step()
        if epoch == 0 or epoch == args.epochs or epoch % 20 == 0:
            print(f"epoch={epoch:3d} train_mse={float(loss):.6e} lambda={optimizer.state['lam']:.3e}")
        if optimizer.state.get("halt", False):
            break
    elapsed = time.perf_counter() - start

    surrogate = nestynet.TabularSurrogate(adaptor, encoder, device=device, dtype=dtype)
    raw_val = dataset_val.raw_df.reset_index(drop=True)
    y_true = response(raw_val)
    y_pred = surrogate.predict(raw_val)
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(np.abs(y_pred - y_true)))

    grad_true = response_gradient(raw_val)
    grad_pred = surrogate.continuous_gradient(raw_val)[:, 0, :]
    grad_rmse = np.sqrt(np.mean((grad_pred - grad_true) ** 2, axis=0))

    print(f"\nfit completed in {elapsed:.3f} s")
    print(f"validation RMSE={rmse:.6e}, MAE={mae:.6e}")
    print(
        "analytic continuous-gradient RMSE in source units: "
        f"d/dx={grad_rmse[0]:.6e}, d/dtemperature={grad_rmse[1]:.6e}"
    )
    for material in MATERIALS:
        mask = raw_val["material"].to_numpy() == material
        part = float(np.sqrt(np.mean((y_pred[mask] - y_true[mask]) ** 2)))
        print(f"  {material:8s} RMSE={part:.6e} ({int(mask.sum())} rows)")

    probe = raw_val.iloc[: min(128, len(raw_val))]
    contrasts = (
        ("material", "silicate", "carbon"),
        ("coated", False, True),
        ("layers", 1, 4),
    )
    print("\ndiscrete effects are finite counterfactual contrasts, not derivatives:")
    for column, reference, alternative in contrasts:
        pred_delta = surrogate.contrast(probe, column, reference, alternative)
        true_delta = response(replace_column(probe, column, alternative)) - response(
            replace_column(probe, column, reference)
        )
        err = float(np.sqrt(np.mean((pred_delta - true_delta) ** 2)))
        print(f"  {column}: {reference!r} -> {alternative!r}, contrast RMSE={err:.6e}")

    if args.plot_file:
        import matplotlib.pyplot as plt

        x_grid = np.linspace(-1.5, 1.5, 300)
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        for material in MATERIALS:
            grid = pd.DataFrame(
                {
                    "x": x_grid,
                    "temperature": np.full_like(x_grid, 0.2),
                    "material": np.full(x_grid.shape, material, dtype=object),
                    "coated": np.ones(x_grid.shape, dtype=bool),
                    "layers": np.full(x_grid.shape, 3, dtype=int),
                }
            )
            line = ax.plot(x_grid, response(grid)[:, 0], label=f"{material} truth")[0]
            ax.plot(
                x_grid,
                surrogate.predict(grid)[:, 0],
                linestyle="--",
                color=line.get_color(),
                label=f"{material} NestyNet",
            )
        ax.set_xlabel("x")
        ax.set_ylabel("response")
        ax.set_title("One NestyNet surrogate across mixed discrete families")
        ax.legend(ncol=2)
        fig.tight_layout()
        fig.savefig(args.plot_file, dpi=160)
        print(f"saved {args.plot_file}")


if __name__ == "__main__":
    main()
