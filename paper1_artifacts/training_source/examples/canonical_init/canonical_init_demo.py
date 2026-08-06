# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Canonical Initialisation Demo
==============================

Compares three segment initialisation strategies on a synthetic 1-D target:

1. **Random init** — standard random parameters, then LM training.
2. **Canonical greedy init** — ``canonical_init_greedy()`` sets all segments
   at once, then LM training.
3. **Progressive canonical** — ``enable_segment_introduction()`` +
   ``canonical_init_segment_from_residual()`` adds one segment at a time,
   training after each addition.

Run::

    python canonical_init_demo.py          # text comparison table
    python canonical_init_demo.py --plot   # also shows a matplotlib figure

Key APIs demonstrated:

- ``model.base_model.canonical_init_greedy(x, y, collect_metrics=True)``
- ``model.base_model.canonical_init_affine_ls(x, y)``
- ``model.base_model.canonical_init_segment_from_residual(seg, x, residual)``
- ``model.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)``
- ``model.base_model.set_active_segments(active)``
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor
from nestynet.default_setup import initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

# ── Configuration ────────────────────────────────────────────────────────────
SEED = 42
NUM_SEGMENTS = 8
MAX_EPOCHS = 80           # per stage (progressive) or total (greedy / random)
DEVICE = torch.device("cpu")
DTYPE = torch.float64

# ── Synthetic data ───────────────────────────────────────────────────────────

def make_data(N=600):
    """y = sin(2x) + 0.3 x^2,  x in [-3, 3]."""
    x = torch.linspace(-3, 3, N, device=DEVICE, dtype=DTYPE).unsqueeze(1)
    y = torch.sin(2 * x) + 0.3 * x ** 2
    return x, y


# ── Training helper ──────────────────────────────────────────────────────────

def train(model, x, y, active, max_epochs=MAX_EPOCHS):
    """Run LM optimiser and return (final_mse, epochs_used)."""
    adapt = SegmentedAdaptor(model, segments=active)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=len(x), shuffle=False, drop_last=True,
    )
    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=max_epochs,
        iter_info=0,
        chisq_tol=1e-14,
    )

    def factory(_):
        return ResidualsModule([adapt], dataloader=loader, device=DEVICE)

    opt = Predictive_LM_Optimizer(list(adapt.parameters()), [factory], cfg=cfg)
    ep = 0
    for ep in range(1, max_epochs + 1):
        opt.step()
        if opt.state.get("halt"):
            break

    with torch.no_grad():
        mse = ((model(x) - y) ** 2).mean().item()
    return mse, ep


def mse_before_training(model, x, y):
    with torch.no_grad():
        return ((model(x) - y) ** 2).mean().item()


# ── Approach 1: Random init ─────────────────────────────────────────────────

def run_random(x, y):
    initialize_environment(SEED)
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, NUM_SEGMENTS, 0.1, DTYPE, DEVICE, seg_width=1,
    ).to(DEVICE).to(DTYPE)

    mse_pre = mse_before_training(model, x, y)
    active = torch.arange(NUM_SEGMENTS, device=DEVICE)
    total_epochs = NUM_SEGMENTS * MAX_EPOCHS  # same budget as progressive
    mse_post, ep = train(model, x, y, active, max_epochs=total_epochs)
    return model, mse_pre, mse_post, ep


# ── Approach 2: Canonical greedy init ────────────────────────────────────────

def run_greedy(x, y):
    initialize_environment(SEED)
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, NUM_SEGMENTS, 0.1, DTYPE, DEVICE, seg_width=1,
    ).to(DEVICE).to(DTYPE)

    # One-shot greedy initialisation of all segments
    info = model.base_model.canonical_init_greedy(
        x, y,
        segments=list(range(NUM_SEGMENTS)),
        affine_first=True,
        orthogonalize=True,
        collect_metrics=True,
    )
    mse_pre = mse_before_training(model, x, y)
    active = torch.arange(NUM_SEGMENTS, device=DEVICE)
    total_epochs = NUM_SEGMENTS * MAX_EPOCHS
    mse_post, ep = train(model, x, y, active, max_epochs=total_epochs)
    return model, mse_pre, mse_post, ep, info


# ── Approach 3: Progressive canonical ────────────────────────────────────────

def run_progressive(x, y):
    initialize_environment(SEED)
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, NUM_SEGMENTS, 0.1, DTYPE, DEVICE, seg_width=1,
    ).to(DEVICE).to(DTYPE)

    base = model.base_model
    base.enable_segment_introduction(True, reset_state=True, zero_all=True)

    mse_pre = mse_before_training(model, x, y)  # ~0 because zeroed
    total_ep = 0

    for n in range(1, NUM_SEGMENTS + 1):
        active = torch.arange(n, device=DEVICE)
        base.set_active_segments(active)

        if n == 1:
            base.canonical_init_affine_ls(x, y, segments=[0], update_seed=True)
        else:
            with torch.no_grad():
                residual = y - model(x)
            base.canonical_init_segment_from_residual(
                n - 1, x, residual, orthogonalize=True, update_seed=True,
            )

        _, ep = train(model, x, y, active, max_epochs=MAX_EPOCHS)
        total_ep += ep

    mse_post = mse_before_training(model, x, y)
    return model, mse_pre, mse_post, total_ep


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Canonical initialisation demo")
    parser.add_argument("--plot", action="store_true", help="Show matplotlib figure")
    args = parser.parse_args()

    x, y = make_data()

    print("=" * 65)
    print("Canonical Initialisation Demo")
    print(f"Target: y = sin(2x) + 0.3 x^2,  N={len(x)},  segments={NUM_SEGMENTS}")
    print("=" * 65)

    # Run all three approaches
    model_rnd, pre_rnd, post_rnd, ep_rnd = run_random(x, y)
    model_grd, pre_grd, post_grd, ep_grd, info = run_greedy(x, y)
    model_prg, pre_prg, post_prg, ep_prg = run_progressive(x, y)

    # Print comparison table
    print(f"\n{'Method':<28} {'MSE before':>14} {'MSE after':>14} {'Epochs':>8}")
    print("-" * 65)
    print(f"{'Random init':<28} {pre_rnd:>14.4e} {post_rnd:>14.4e} {ep_rnd:>8}")
    print(f"{'Canonical greedy init':<28} {pre_grd:>14.4e} {post_grd:>14.4e} {ep_grd:>8}")
    print(f"{'Progressive canonical':<28} {pre_prg:>14.4e} {post_prg:>14.4e} {ep_prg:>8}")
    print("-" * 65)

    # Print greedy metrics summary
    m = info["_canonical_metrics"]
    print(f"\nGreedy init objective reduction: {m['objective_pre']:.4e} -> {m['objective_post']:.4e}")
    print(f"  (delta = {m['delta_total']:.4e} over {m['segment_count']} segments)")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("\nmatplotlib not installed; skipping plot.")
            return

        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True, sharey=True)

        xn = x.cpu().numpy().ravel()
        yn = y.cpu().numpy().ravel()

        for ax, (model, label, mse) in zip(
            axes,
            [
                (model_rnd, "Random init", post_rnd),
                (model_grd, "Canonical greedy", post_grd),
                (model_prg, "Progressive canonical", post_prg),
            ],
        ):
            with torch.no_grad():
                pred = model(x).cpu().numpy().ravel()
            ax.plot(xn, yn, "k-", lw=1.5, label="target")
            ax.plot(xn, pred, "r--", lw=1.2, label="fit")
            ax.set_title(f"{label}\nMSE = {mse:.2e}")
            ax.legend(fontsize=8)
            ax.set_xlabel("x")

        axes[0].set_ylabel("y")
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
