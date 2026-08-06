# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""LM fitting of a NestyNet model over a chart, with a comb train/val split.

The comb (interleaved) split declares the intended regime: interpolation of
densely sampled data. Validation points sit BETWEEN training points, so the
val metric measures interpolation fidelity, never extrapolation.

The default LM convergence tolerance (chisq_tol ~ 1e-8 on the mean-squared
residual improvement) halts far too early for precision surrogate work; the
config here defaults to 1e-20.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .chart import Chart
from .charted_model import ChartedModel


@dataclass
class FitConfig:
    segments: int = 48
    epochs: int = 2000
    chisq_tol: float = 1e-20
    model_scale: float = 0.1
    strategy: str = "direct_solve"
    comb_every: int = 5
    comb_offset: int = 2
    seed: int = 0
    device: str = "cpu"
    # LM basins are seed-sensitive for circle fits (measured spread of two
    # decades in val across seeds at fixed data); best-of-N restarts is the
    # robust cure. Restart r uses seed + r.
    restarts: int = 1


@dataclass
class FitResult:
    charted_model: ChartedModel
    val_rel_rmse: float
    train_iters: int
    val_mask: np.ndarray = field(repr=False)


def comb_masks(n: int, every: int = 5, offset: int = 2):
    idx = np.arange(n)
    val = (idx % every) == offset
    return ~val, val


def rel_rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - truth) ** 2)) / np.sqrt(np.mean(truth**2)))


def fit_chart(
    X_raw: np.ndarray,
    y: np.ndarray,
    chart: Chart,
    cfg: FitConfig,
) -> FitResult:
    """Fit y = f(chart(X_raw)) by LM, best of cfg.restarts seeds."""
    best: FitResult | None = None
    for r in range(max(1, cfg.restarts)):
        res = _fit_chart_once(
            X_raw, y, chart,
            FitConfig(**{**cfg.__dict__, "seed": cfg.seed + r, "restarts": 1}),
        )
        if best is None or res.val_rel_rmse < best.val_rel_rmse:
            best = res
    return best


def _fit_chart_once(
    X_raw: np.ndarray,
    y: np.ndarray,
    chart: Chart,
    cfg: FitConfig,
) -> FitResult:
    """Single-seed fit of y = f(chart(X_raw)) by LM."""
    from nestynet import adaptors, nets, optimizer
    from nestynet.default_setup import dtype, initialize_environment

    initialize_environment(cfg.seed)
    device = torch.device(cfg.device)

    X_t = torch.as_tensor(np.atleast_2d(np.asarray(X_raw, dtype=np.float64).T).T
                          if np.asarray(X_raw).ndim == 1
                          else np.asarray(X_raw, dtype=np.float64), dtype=dtype)
    if X_t.dim() == 1:
        X_t = X_t.unsqueeze(1)
    U = chart.build(X_t)
    Y = torch.as_tensor(np.asarray(y, dtype=np.float64), dtype=dtype).unsqueeze(1)

    model = (
        nets.NestyNet_Model(
            "G_Model", 1, chart.n_out, cfg.segments, cfg.model_scale, dtype, device
        )
        .to(device)
        .to(dtype)
    )

    tr_m, va_m = comb_masks(len(Y), cfg.comb_every, cfg.comb_offset)
    dl_tr = DataLoader(
        TensorDataset(U[tr_m], Y[tr_m]),
        batch_size=int(tr_m.sum()),
        shuffle=True,
        drop_last=True,
    )
    dl_va = DataLoader(
        TensorDataset(U[va_m], Y[va_m]), batch_size=int(va_m.sum()), shuffle=False
    )

    def mk(dl):
        return lambda _: optimizer.ResidualsModule(
            providers=[adaptors.SegmentedAdaptor(model)], dataloader=dl, device=device
        )

    lm_cfg = optimizer.LMConfig(
        LM_strategy=cfg.strategy, max_iter=cfg.epochs, chisq_tol=cfg.chisq_tol
    )
    opt = optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [mk(dl_tr)],
        residual_module_factories_val=[mk(dl_va)],
        cfg=lm_cfg,
    )
    iters = 0
    for i in range(cfg.epochs):
        opt.step()
        iters = i + 1
        if opt.state.get("halt"):
            break

    with torch.no_grad():
        fv = model(U).squeeze(1).cpu().numpy()
    val_rel = rel_rmse(fv[va_m], np.asarray(y)[va_m])
    return FitResult(
        charted_model=ChartedModel(chart, model),
        val_rel_rmse=val_rel,
        train_iters=iters,
        val_mask=va_m,
    )


def gn_refine_params(
    X_raw: np.ndarray,
    y: np.ndarray,
    chart: Chart,
    param_names: list[str],
    cfg: FitConfig,
    *,
    iters: int = 3,
) -> Chart:
    """Gauss-Newton refinement of chart parameters THROUGH cheap fits.

    Each iteration fits the model at the current parameters and takes the
    closed-form GN step from the linearization
    r(theta + d) ~ r(theta) - sum_p d_p * (grad_u f . dphi/dtheta_p).
    """
    for _ in range(iters):
        res = fit_chart(X_raw, y, chart, cfg)
        cm = res.charted_model
        X_t = torch.as_tensor(np.asarray(X_raw, dtype=np.float64))
        if X_t.dim() == 1:
            X_t = X_t.unsqueeze(1)
        u = chart.build(X_t)
        with torch.no_grad():
            fv = cm.model(u).squeeze(1).cpu().numpy()
            g = cm.model.base_model.grad(u).squeeze(1)  # (N, n_out)
        r = np.asarray(y, dtype=np.float64) - fv
        cols = []
        for p in param_names:
            dphi = chart.d_dparam(X_t, p)  # (N, n_out)
            cols.append(torch.einsum("no,no->n", g, dphi).cpu().numpy())
        B = np.stack(cols, axis=1)
        delta, *_ = np.linalg.lstsq(B, r, rcond=None)
        for p, d in zip(param_names, delta):
            chart.set_param(p, chart.get_param(p) + float(d))
    return chart
