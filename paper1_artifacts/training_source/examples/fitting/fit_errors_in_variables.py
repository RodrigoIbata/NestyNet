# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Errors-in-variables (ODR) fitting: when the *inputs* have measurement error.

Ordinary least squares assumes x is exact and, when it is not, *attenuates* the fit
(the classic errors-in-variables bias). ``fit_errors_in_variables`` performs full
orthogonal-distance regression -- it corrects each input point (``delta_x``) jointly
with the parameters -- and recovers the unbiased result. It also handles
heteroscedastic vector inputs: a per-point full covariance matrix ``Sigma_x_i`` with
correlations (the "Gaia-like correlation matrix" case), demonstrated in part (2).

Run:  python examples/fitting/fit_errors_in_variables.py
"""
import os
import sys

for rel in ('.', '..', '../..'):
    p = os.path.abspath(os.path.join(os.path.dirname(__file__), rel))
    if os.path.isdir(os.path.join(p, 'nestynet')):
        sys.path.insert(0, p)
        break
import numpy as np
import torch

from nestynet.adaptors import AutogradAdaptor
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import fit_errors_in_variables


class Linear(torch.nn.Module):
    """y = w . x + b  (a rigid parametric model, where input bias really bites)."""
    def __init__(self, d=1):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(d, dtype=dtype))
        self.b = torch.nn.Parameter(torch.zeros(1, dtype=dtype))

    def forward(self, x):
        return (x @ self.w).reshape(-1, 1) + self.b


def demo_line(seed=0, a_true=2.0, b_true=0.5, sigma_x=0.8, sigma_y=0.15, N=400, plot=True):
    """(1) A straight line with errors in BOTH x and y: OLS attenuates, ODR de-biases."""
    initialize_environment(seed)
    g = torch.Generator().manual_seed(seed)
    x_true = torch.rand(N, 1, generator=g, dtype=dtype) * 4 - 2
    y_true = a_true * x_true + b_true
    x_obs = x_true + sigma_x * torch.randn(N, 1, generator=g, dtype=dtype)
    y_obs = y_true + sigma_y * torch.randn(N, 1, generator=g, dtype=dtype)

    # ordinary weighted least squares (ignores x-error) -> attenuated slope
    m_ols = Linear()
    fit_errors_in_variables(m_ols, AutogradAdaptor, x_obs, y_obs,
                            sigma_y=sigma_y, sigma_x=0.0)      # sigma_x=0 == y-only fit
    a_ols = float(m_ols.w.item())

    # full errors-in-variables (ODR) -> de-biased slope
    m_odr = Linear()
    out = fit_errors_in_variables(m_odr, AutogradAdaptor, x_obs, y_obs,
                                  sigma_y=sigma_y, sigma_x=sigma_x)
    a_odr = float(m_odr.w.item())
    dx = out["delta_x"]

    var_x = float(x_true.var())
    atten = a_true * var_x / (var_x + sigma_x ** 2)           # reliability-ratio prediction
    print("(1) straight line, errors in both variables "
          f"(sigma_x={sigma_x}, sigma_y={sigma_y}):")
    print(f"    true slope                     a = {a_true:.3f}")
    print(f"    ordinary LS (ignores x-error)  a = {a_ols:.3f}   "
          f"[attenuation prediction {atten:.3f}]")
    print(f"    ODR (this routine)             a = {a_odr:.3f}   <- de-biased")

    if plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            xo = x_obs.detach().numpy().ravel(); yo = y_obs.detach().numpy().ravel()
            dxn = dx.detach()
            xc = (x_obs.detach() + dxn).numpy().ravel()
            xs = np.linspace(-2.3, 2.3, 50)
            fig, ax = plt.subplots(figsize=(6.4, 5.0))
            ax.errorbar(xo, yo, xerr=sigma_x, yerr=sigma_y, fmt='.', ms=3, alpha=0.35,
                        color='0.5', elinewidth=0.5, label='data (x & y errors)')
            # a few delta_x corrections as arrows
            idx = np.argsort(np.abs(dxn.numpy().ravel()))[-25:]
            for i in idx:
                ax.plot([xo[i], xc[i]], [yo[i], yo[i]], '-', color='C0', lw=0.6, alpha=0.6)
            ax.plot(xs, a_true * xs + b_true, 'k-', lw=2, label=f'truth (a={a_true})')
            ax.plot(xs, a_ols * xs + float(m_ols.b.item()), 'C3--', lw=1.8,
                    label=f'ordinary LS (a={a_ols:.2f}, attenuated)')
            ax.plot(xs, a_odr * xs + float(m_odr.b.item()), 'C0-', lw=1.8,
                    label=f'ODR (a={a_odr:.2f}, de-biased)')
            ax.set_xlabel('x'); ax.set_ylabel('y')
            ax.set_title('Errors-in-variables: OLS attenuates, ODR recovers the slope')
            ax.legend(fontsize=8, loc='upper left')
            fig.tight_layout()
            out_pdf = os.path.join(os.path.dirname(__file__), 'fit_errors_in_variables.pdf')
            fig.savefig(out_pdf)
            print(f"    saved figure -> {out_pdf}")
        except Exception as e:
            print("    (plot skipped:", e, ")")
    return a_true, a_ols, a_odr


def demo_gaia_like(seed=0, sigma_y=0.15, N=400):
    """(2) Heteroscedastic vector inputs: a per-point full 2x2 covariance with
    correlations (a Gaia-style astrometric covariance)."""
    initialize_environment(seed)
    g = torch.Generator().manual_seed(seed)
    Nx = 2
    w_true = torch.tensor([1.5, -0.8], dtype=dtype)
    x_true = torch.randn(N, Nx, generator=g, dtype=dtype)
    y_true = (x_true @ w_true).reshape(-1, 1) + 0.3
    # per-point (heteroscedastic) full input covariance Sigma_x_i, correlated
    L = 0.35 * torch.randn(N, Nx, Nx, generator=g, dtype=dtype)
    Sx = L @ L.transpose(1, 2) + 0.15 * torch.eye(Nx)
    Lc = torch.linalg.cholesky(Sx)
    x_obs = x_true + torch.einsum('bij,bj->bi', Lc, torch.randn(N, Nx, generator=g, dtype=dtype))
    y_obs = y_true + sigma_y * torch.randn(N, 1, generator=g, dtype=dtype)

    m = Linear(d=Nx)
    fit_errors_in_variables(m, AutogradAdaptor, x_obs, y_obs, sigma_y=sigma_y, x_cov=Sx)
    print("\n(2) heteroscedastic vector inputs (per-point full 2x2 covariance):")
    print(f"    true weights  w = {w_true.tolist()}")
    print(f"    ODR weights   w = {[round(v, 3) for v in m.w.tolist()]}")


if __name__ == "__main__":
    demo_line()
    demo_gaia_like()
