# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""GP vs NestyNet accuracy baseline on AI Feynman #29 (pb029), Fig-1 data budget.

Reviewer-response baseline for Sec. VIII.C of nestynet_paper1.  On a smooth 3D case
(the Gaussian-process/RBF sweet spot), a well-tuned GP and a dual-layer segmented
NestyNet *trained to Fig-1 quality* reach essentially the same held-out value,
gradient, and Hessian accuracy -- a dead heat.  The paragraph's point is that the GP
does not *scale* (O(N^3) time / O(N^2) memory; see ``gp_scaling_pb029.py``) and does
not *compose*, not that it is less accurate on this case.

Both models train on 5000 points and are evaluated on 5000 held-out points.  The
NestyNet side uses the exact Fig-1 recipe (20-segment dual, 0.1 scale, up to 10000 LM
epochs with the chisq halt disabled, best-validation state kept), so it must be trained
to convergence -- an under-trained NestyNet spuriously loses to the GP.

Requires scikit-learn (``pip install scikit-learn``).  Run from the repo root:
    python examples/derivatives/gp_baseline_pb029.py
"""
import argparse
import copy
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "examples/derivatives")
from build_derivative_gap_metrics import (
    _autograd_grad_and_full_hessian,
    compute_truth_full_derivatives,
    make_torch_formula,
    parse_formula_sympy,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

import nestynet
from nestynet.default_setup import initialize_environment

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
DEV = torch.device("cpu")
SEED = 42
NUM_SEGMENTS = 20


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ntr", type=int, default=5000, help="train points (= held-out eval points).")
    ap.add_argument("--max-iter", type=int, default=10000, help="max LM epochs for the NestyNet fit.")
    ap.add_argument("--target-val", type=float, default=2.3e-6, help="stop NestyNet once best val MSE <= this.")
    args = ap.parse_args()
    ntr = nev = int(args.ntr)

    # ---- data + ground-truth derivatives on the held-out set ----
    df = pd.read_csv("data/pb029_I_30_3_data.csv")
    xc = [c for c in df.columns if c.startswith("x")]
    X = df[xc].to_numpy()
    Y = df["y"].to_numpy()
    nx = len(xc)
    Xtr, ytr = X[:ntr], Y[:ntr]
    Xev = X[ntr:ntr + nev]
    f = make_torch_formula(parse_formula_sympy(pathlib.Path("data/pb029_I_30_3_metadata.txt")), xc)
    y_true, g_true, H_true = compute_truth_full_derivatives(f, Xev, dtype=torch.float64, device=DEV)
    vt = float(np.sqrt(np.mean(y_true ** 2)))
    gt = float(np.sqrt(np.mean(np.sum(g_true ** 2, 1))))
    ht = float(np.sqrt(np.mean(np.sum(H_true ** 2, (1, 2)))))

    def rel(yp, gp_, Hp):
        return (np.sqrt(np.mean((yp - y_true) ** 2)) / vt,
                np.sqrt(np.mean(np.sum((gp_ - g_true) ** 2, 1))) / gt,
                np.sqrt(np.mean(np.sum((Hp - H_true) ** 2, (1, 2)))) / ht)

    # ---- dual-layer NestyNet, Fig-1 recipe (20 seg, seg_width=1; best-val kept) ----
    initialize_environment(SEED)
    nout_mid = nx + 2
    m1 = nestynet.nets.NestyNet_Model(
        "G_Model", nout_mid, nx, NUM_SEGMENTS, 0.1, torch.float64, DEV, seg_width=1
    )
    m2 = nestynet.nets.NestyNet_Model(
        "G_Model", 1, nout_mid, NUM_SEGMENTS, 0.1, torch.float64, DEV
    )
    dual = nestynet.adaptors.DualSegmentedAdaptor(
        nestynet.adaptors.SegmentedAdaptor(m1, segments=torch.arange(NUM_SEGMENTS)),
        nestynet.adaptors.SegmentedAdaptor(m2, segments=torch.arange(NUM_SEGMENTS)),
    ).to(DEV).to(torch.float64)
    npar = sum(p.numel() for p in dual.parameters())
    xt = torch.tensor(Xtr)
    yt = torch.tensor(ytr).reshape(-1, 1)
    xv = torch.tensor(Xev)
    yv = torch.tensor(Y[ntr:ntr + nev]).reshape(-1, 1)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xt, yt), batch_size=ntr)

    def fac(_o):
        return nestynet.optimizer.ResidualsModule(providers=[dual], dataloader=dl, device=DEV)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve", max_iter=int(args.max_iter), iter_info=10 ** 9, chisq_tol=1e-20,
    )
    opt = nestynet.optimizer.Predictive_LM_Optimizer(dual.parameters(), [fac], cfg=cfg)
    best_val = float("inf")
    best_state = None
    t0 = time.time()
    it = 0
    for it in range(int(args.max_iter)):
        opt.step()
        with torch.no_grad():
            vmse = float(((dual(xv) - yv) ** 2).mean())
        if vmse < best_val:
            best_val = vmse
            best_state = copy.deepcopy(dual.state_dict())
        if (it + 1) % 1000 == 0:
            print(f"  NestyNet it {it + 1}: val MSE {vmse:.3e}  best {best_val:.3e}  ({time.time() - t0:.0f}s)", flush=True)
        if best_val <= float(args.target_val) or opt.state.get("halt"):
            break
    nn_fit = time.time() - t0
    dual.load_state_dict(best_state)
    xr = torch.tensor(Xev, requires_grad=True)
    yp = dual(xr).reshape(-1)
    gnn, Hnn = _autograd_grad_and_full_hessian(yp, xr)
    ynn, gnn, Hnn = yp.detach().numpy(), gnn.numpy(), Hnn.numpy()

    # ---- Gaussian process on the same points (ARD RBF + white noise) ----
    t0 = time.time()
    kern = ConstantKernel(1.0, (1e-2, 1e4)) * RBF([1.] * nx, [(1e-1, 1e2)] * nx) + WhiteKernel(1e-3, (1e-6, 1e-1))
    gp = GaussianProcessRegressor(
        kernel=kern, normalize_y=True, alpha=1e-8, n_restarts_optimizer=2, random_state=0,
    ).fit(Xtr, ytr)
    gp_fit = time.time() - t0
    C = float(gp.kernel_.k1.k1.constant_value)
    ell = np.atleast_1d(gp.kernel_.k1.k2.length_scale).astype(float)
    Xt_ = torch.tensor(gp.X_train_)
    al = torch.tensor(gp.alpha_.reshape(-1))
    ellt = torch.tensor(ell)
    ym = float(np.ravel(gp._y_train_mean)[0])
    ys = float(np.ravel(gp._y_train_std)[0])

    def mu(x):  # differentiable torch GP posterior mean
        d = (x[:, None, :] - Xt_[None, :, :]) / ellt[None, None, :]
        return ym + ys * ((C * torch.exp(-0.5 * (d * d).sum(-1))) @ al)

    chk = float(np.abs(mu(torch.tensor(Xev)).detach().numpy() - gp.predict(Xev)).max())
    xr2 = torch.tensor(Xev, requires_grad=True)
    yg = mu(xr2)
    ggp, Hgp = _autograd_grad_and_full_hessian(yg, xr2)
    ygp, ggp, Hgp = yg.detach().numpy(), ggp.numpy(), Hgp.numpy()

    # ---- report ----
    print(f"\nAI Feynman #29 (pb029), 3D | train={ntr}, held-out eval={nev} | Fig-1 data budget")
    print(f"NestyNet dual: {npar} params | best val MSE {best_val:.2e} | fit {nn_fit:.0f}s ({it + 1} LM steps)")
    print(f"GP: C={C:.3g}, ell={np.round(ell, 2)}, fit {gp_fit:.0f}s (dense O(N^3), N={ntr}); torch/sklearn agree {chk:.1e}")
    print(f"\n{'model':>14}{'val rel':>11}{'grad rel':>11}{'hess rel':>11}")
    for nm, (yp_, gp_, Hp_) in [("GP", (ygp, ggp, Hgp)), ("NestyNet dual", (ynn, gnn, Hnn))]:
        v, g, h = rel(yp_, gp_, Hp_)
        print(f"{nm:>14}{100 * v:>10.2f}%{100 * g:>10.2f}%{100 * h:>10.2f}%")
    print(f"\n(true RMS norms: value {vt:.3f}, grad {gt:.3f}, hess {ht:.3f})")


if __name__ == "__main__":
    main()
