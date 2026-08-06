# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Demonstrate closed-form (dilogarithm) integration of a fitted single-layer
segmented surrogate.

Fits a G_Model to an AI Feynman problem with predictive LM, then compares:
  (i)  exact axis/line integrals of the surrogate (`integrate_dim`,
       `integrate_line`) against adaptive quadrature of the same surrogate
       -- this checks the closed form to near machine precision;
  (ii) exact integrals of the surrogate against adaptive quadrature of the
       ground-truth formula -- this shows the fitted surrogate transfers its
       value accuracy to the integral, with no quadrature over the model.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import dblquad, quad

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import nestynet  # noqa: E402
from nestynet.default_setup import initialize_environment  # noqa: E402

try:
    from build_adam_nestynet_paper_metrics import make_torch_formula, parse_formula_sympy
except ImportError:
    from examples.derivatives.build_adam_nestynet_paper_metrics import (
        make_torch_formula,
        parse_formula_sympy,
    )


def fit_single_layer(x_train, y_train, *, segments, epochs, seed, device, dtype):
    initialize_environment(seed)
    nx = x_train.shape[1]
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=1,
        Nx_size=nx,
        num_segments=segments,
        model_scale=0.1,
        dtype=dtype,
        device=device,
    )
    dataset = torch.utils.data.TensorDataset(
        torch.tensor(x_train, dtype=dtype, device=device),
        torch.tensor(y_train, dtype=dtype, device=device).reshape(-1, 1),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    def factory(_optim):
        adaptor = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(segments))
        return nestynet.optimizer.ResidualsModule(
            providers=[adaptor], dataloader=loader, device=device
        )

    cfg = nestynet.optimizer.LMConfig(LM_strategy="direct_solve", max_iter=epochs, iter_info=200)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(model.parameters(), [factory], cfg=cfg)
    t0 = time.time()
    loss = None
    for _ in range(epochs):
        loss = opt.step()
        if isinstance(loss, tuple):
            loss = loss[0]
        if opt.state.get("halt"):
            break
    print(f"fit: final loss {float(loss):.3e} in {time.time() - t0:.1f}s")
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description="Closed-form integral demo on a fitted surrogate.")
    parser.add_argument("--data_stem", type=str, default="pb001_I_6_2")
    parser.add_argument("--data_dir", type=str, default=str((PROJECT_ROOT / "data").resolve()))
    parser.add_argument("--segments", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--train_points", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cpu")
    dtype = torch.float64

    data_path = Path(args.data_dir) / f"{args.data_stem}_data.csv"
    meta_path = Path(args.data_dir) / f"{args.data_stem}_metadata.txt"
    df = pd.read_csv(data_path)
    var_names = [c for c in df.columns if c.startswith("x")]
    x_all = df[var_names].to_numpy(dtype=np.float64)
    y_all = df["y"].to_numpy(dtype=np.float64)
    nx = x_all.shape[1]

    formula_fn = make_torch_formula(parse_formula_sympy(meta_path), var_names)

    def truth(x_row: np.ndarray) -> float:
        cols = [torch.tensor([v], dtype=dtype) for v in x_row]
        return float(formula_fn(*cols).reshape(-1)[0])

    model_wrap = fit_single_layer(
        x_all[: args.train_points],
        y_all[: args.train_points],
        segments=args.segments,
        epochs=args.epochs,
        seed=args.seed,
        device=device,
        dtype=dtype,
    )
    bm = model_wrap.base_model

    def model_scalar(x_row: np.ndarray) -> float:
        xt = torch.tensor(x_row, dtype=dtype).reshape(1, nx)
        with torch.no_grad():
            return float(bm(xt)[0, 0])

    # Central 80% of the sampled domain, to stay inside the fitted region.
    lo_all = np.quantile(x_all, 0.10, axis=0)
    hi_all = np.quantile(x_all, 0.90, axis=0)
    rng = np.random.default_rng(args.seed)
    base_points = rng.uniform(lo_all, hi_all, size=(3, nx))

    print("\n=== axis integrals (variable ranges: "
          + ", ".join(f"{v}∈[{a:.2f},{b:.2f}]" for v, a, b in zip(var_names, lo_all, hi_all))
          + ") ===")
    for dim in range(nx):
        I_exact = bm.integrate_dim(
            torch.tensor(base_points, dtype=dtype), dim, float(lo_all[dim]), float(hi_all[dim])
        )[:, 0].detach().numpy()
        for b, xb in enumerate(base_points):
            def f_model(t, xb=xb, dim=dim):
                xr = xb.copy(); xr[dim] = t
                return model_scalar(xr)

            def f_true(t, xb=xb, dim=dim):
                xr = xb.copy(); xr[dim] = t
                return truth(xr)

            I_mq, _ = quad(f_model, lo_all[dim], hi_all[dim], epsabs=1e-13, epsrel=1e-13, limit=300)
            I_tq, _ = quad(f_true, lo_all[dim], hi_all[dim], epsabs=1e-13, epsrel=1e-13, limit=300)
            rel_closed = abs(I_exact[b] - I_mq) / max(abs(I_mq), 1e-300)
            rel_truth = abs(I_exact[b] - I_tq) / max(abs(I_tq), 1e-300)
            print(
                f"  x{dim}, base {b}: exact {I_exact[b]:+.10e} | vs quad(model) {rel_closed:.1e}"
                f" | vs quad(truth) {rel_truth:.1e}"
            )

    print("\n=== line integral along the main diagonal ===")
    v = (hi_all - lo_all)
    x0 = np.tile(lo_all, (1, 1))
    I_exact = bm.integrate_line(
        torch.tensor(x0, dtype=dtype), torch.tensor(v, dtype=dtype), 0.0, 0.0, 1.0
    )[0, 0].item()

    def f_model_line(t):
        return model_scalar(lo_all + t * v)

    def f_true_line(t):
        return truth(lo_all + t * v)

    I_mq, _ = quad(f_model_line, 0.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=300)
    I_tq, _ = quad(f_true_line, 0.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=300)
    print(f"  exact {I_exact:+.10e} | vs quad(model) {abs(I_exact - I_mq) / abs(I_mq):.1e}"
          f" | vs quad(truth) {abs(I_exact - I_tq) / abs(I_tq):.1e}")

    if nx == 2:
        print("\n=== box integral over the central-80% rectangle ===")
        I_exact = bm.integrate_box(lo_all.tolist(), hi_all.tolist()).detach()[0, 0].item()

        def fm(x1, x0):
            return model_scalar(np.array([x0, x1]))

        def ft(x1, x0):
            return truth(np.array([x0, x1]))

        I_mq, _ = dblquad(fm, lo_all[0], hi_all[0], lo_all[1], hi_all[1],
                          epsabs=1e-12, epsrel=1e-12)
        I_tq, _ = dblquad(ft, lo_all[0], hi_all[0], lo_all[1], hi_all[1],
                          epsabs=1e-10, epsrel=1e-10)
        print(f"  exact {I_exact:+.10e} | vs dblquad(model) {abs(I_exact - I_mq) / abs(I_mq):.1e}"
              f" | vs dblquad(truth) {abs(I_exact - I_tq) / abs(I_tq):.1e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
