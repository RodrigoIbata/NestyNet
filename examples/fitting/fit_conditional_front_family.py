# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Fit one moving-front surrogate across 24 discrete experimental families.

The continuous coordinates are position and time.  Three media, a binary source
switch, and four ordered stages select different response surfaces, giving
3 x 2 x 4 = 24 families in one fit.  The medium uses treatment coding, the
source uses a centered binary feature, and the stage uses one ordinal feature.
Analytic derivatives remain meaningful for position/time; changes of medium,
source, or stage are evaluated as finite counterfactual contrasts.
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

MEDIA = ("diffusive", "advective", "reactive")
MEDIUM_PARAMETERS = {
    "diffusive": (0.85, 0.35, 1.40, -0.35, 0.45, -0.15),
    "advective": (1.05, 0.75, 2.00, -0.05, 0.30, 0.05),
    "reactive": (1.25, 0.52, 2.80, 0.28, 0.65, 0.20),
}
STAGES = (0, 1, 2, 3)


def make_table(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.uniform(-1.5, 1.5, n),
            "time": rng.uniform(0.0, 1.0, n),
            "medium": rng.choice(MEDIA, n),
            "source": rng.integers(0, 2, n).astype(bool),
            "stage": rng.integers(0, 4, n),
        }
    )


def _medium_arrays(frame: pd.DataFrame):
    pars = np.asarray([MEDIUM_PARAMETERS[m] for m in frame["medium"]], dtype=float)
    return tuple(pars[:, i] for i in range(pars.shape[1]))


def response(frame: pd.DataFrame) -> np.ndarray:
    x = frame["x"].to_numpy(dtype=float)
    t = frame["time"].to_numpy(dtype=float)
    q = frame["stage"].to_numpy(dtype=int)
    source = frame["source"].to_numpy(dtype=bool).astype(float)
    amplitude, velocity, sharpness, center, decay, offset = _medium_arrays(frame)
    amplitude = amplitude * (1.0 + 0.08 * q)
    decay = decay + 0.05 * q
    front = sharpness * (x - velocity * t - center - 0.10 * q)
    source_front = 1.6 * (x + 0.35 - 0.08 * q)
    y = (
        offset
        + 0.12 * x
        + 0.06 * q
        + amplitude * np.exp(-decay * t) * np.tanh(front)
        + source * 0.28 * (1.0 - np.exp(-3.0 * t)) * np.tanh(source_front)
    )
    return y[:, None]


def response_gradient(frame: pd.DataFrame) -> np.ndarray:
    x = frame["x"].to_numpy(dtype=float)
    t = frame["time"].to_numpy(dtype=float)
    q = frame["stage"].to_numpy(dtype=int)
    source = frame["source"].to_numpy(dtype=bool).astype(float)
    amplitude, velocity, sharpness, center, decay, _ = _medium_arrays(frame)
    amplitude = amplitude * (1.0 + 0.08 * q)
    decay = decay + 0.05 * q
    front = sharpness * (x - velocity * t - center - 0.10 * q)
    source_front = 1.6 * (x + 0.35 - 0.08 * q)
    tanh_front = np.tanh(front)
    sech2_front = 1.0 / np.cosh(front) ** 2
    tanh_source = np.tanh(source_front)
    sech2_source = 1.0 / np.cosh(source_front) ** 2
    damping = np.exp(-decay * t)
    dx = (
        0.12
        + amplitude * damping * sharpness * sech2_front
        + source * 0.28 * (1.0 - np.exp(-3.0 * t)) * 1.6 * sech2_source
    )
    dt = (
        amplitude * damping * (-decay * tanh_front - sharpness * velocity * sech2_front)
        + source * 0.84 * np.exp(-3.0 * t) * tanh_source
    )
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
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--segments", type=int, default=24)
    parser.add_argument("--train-size", type=int, default=1300)
    parser.add_argument("--validation-size", type=int, default=500)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--plot-file", type=str, default=None)
    args = parser.parse_args()

    initialize_environment(seed=9)
    torch.set_num_threads(max(1, int(args.threads)))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    n_total = int(args.train_size + args.validation_size)
    raw = make_table(n_total, seed=2)
    y = response(raw)
    encoder = nestynet.MixedFeatureEncoder(
        feature_types={
            "x": "continuous",
            "time": "continuous",
            "medium": "categorical",
            "source": "binary",
            "stage": "ordinal",
        },
        categories={
            "medium": MEDIA,
            "source": (False, True),
            "stage": STAGES,
        },
        categorical_encoding="treatment",
    )

    common = dict(
        X_data=raw,
        y_data=y,
        ndata_select=args.train_size,
        ndata_select_val=args.validation_size,
        split_policy="random",
        split_seed=3,
        use_cache=False,
        feature_encoder=encoder,
    )
    dataset_train = nestynet.PhysDataset(
        mode="train", fit_feature_encoder=True, **common
    )
    dataset_val = nestynet.PhysDataset(
        mode="validation", fit_feature_encoder=False, **common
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

    print("Conditional-family encoding:\n" + encoder.summary().to_string(index=False))
    print(
        f"\none surrogate spans {len(MEDIA)} media x 2 source states x {len(STAGES)} stages "
        f"= {len(MEDIA) * 2 * len(STAGES)} response families"
    )
    print(
        f"raw inputs={encoder.n_features_in_}, encoded inputs={encoder.n_features_out_}, "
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
    gradient_true = response_gradient(raw_val)
    gradient_pred = surrogate.continuous_gradient(raw_val)[:, 0, :]

    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(np.abs(y_pred - y_true)))
    gradient_rmse = np.sqrt(np.mean((gradient_pred - gradient_true) ** 2, axis=0))
    print(f"\nfit completed in {elapsed:.3f} s")
    print(f"validation RMSE={rmse:.6e}, MAE={mae:.6e}")
    print(
        "analytic continuous-gradient RMSE in source units: "
        f"d/dx={gradient_rmse[0]:.6e}, d/dtime={gradient_rmse[1]:.6e}"
    )

    for medium in MEDIA:
        mask = raw_val["medium"].to_numpy() == medium
        family_rmse = float(np.sqrt(np.mean((y_pred[mask] - y_true[mask]) ** 2)))
        print(f"  {medium:10s} RMSE={family_rmse:.6e} ({int(mask.sum())} rows)")

    probe = raw_val.iloc[: min(192, len(raw_val))]
    contrasts = (
        ("medium", "diffusive", "reactive"),
        ("source", False, True),
        ("stage", 0, 3),
    )
    print("\ndiscrete selectors are assessed by counterfactual contrasts:")
    for column, reference, alternative in contrasts:
        predicted = surrogate.contrast(probe, column, reference, alternative)
        truth = response(replace_column(probe, column, alternative)) - response(
            replace_column(probe, column, reference)
        )
        error = float(np.sqrt(np.mean((predicted - truth) ** 2)))
        print(f"  {column}: {reference!r} -> {alternative!r}, contrast RMSE={error:.6e}")

    if args.plot_file:
        import matplotlib.pyplot as plt

        x_grid = np.linspace(-1.5, 1.5, 350)
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        for medium in MEDIA:
            grid = pd.DataFrame(
                {
                    "x": x_grid,
                    "time": np.full_like(x_grid, 0.65),
                    "medium": np.full(x_grid.shape, medium, dtype=object),
                    "source": np.ones(x_grid.shape, dtype=bool),
                    "stage": np.full(x_grid.shape, 2, dtype=int),
                }
            )
            line = ax.plot(x_grid, response(grid)[:, 0], label=f"{medium} truth")[0]
            ax.plot(
                x_grid,
                surrogate.predict(grid)[:, 0],
                linestyle="--",
                color=line.get_color(),
                label=f"{medium} NestyNet",
            )
        ax.set_xlabel("position x")
        ax.set_ylabel("field value")
        ax.set_title("One conditional NestyNet across discrete moving-front families")
        ax.legend(ncol=2)
        fig.tight_layout()
        fig.savefig(args.plot_file, dpi=160)
        print(f"saved {args.plot_file}")


if __name__ == "__main__":
    main()
