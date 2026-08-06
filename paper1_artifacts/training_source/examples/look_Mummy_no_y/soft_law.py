# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""A soft law: intrinsic scatter as a declared, fittable block of the metric.

The same planet table as the basic demo, except the planted relation is a
population scaling law, not a mechanical one: ln T = 1.5 ln a + 0.15 eps,
with 15 percent cosmic scatter on top of the measurement errors.

Two verdicts, in order.  First, the exact-law gate correctly REFUSES: with
measurement covariances alone, no direction is noise-saturated, and declaring
a constraint would be a lie.  Second, adding a fittable intrinsic-scatter
block to the metric (variance tau^2 along the law, the ledger slot the user
declares when the manifold is not exact) turns the refusal into a measured
softness: the direction still snaps to (3, -2, 0), and tau is recovered with
an honest uncertainty.  Intrinsic scatter is direction-dependent bookkeeping,
so the script reports both the perpendicular tau of the fit and its
ln-T-at-fixed-a equivalent, which is what was planted.

This is the table-mode analog of the softness ladder: exact laws are gated,
soft laws are measured, and the two are never conflated.
"""

import numpy as np
import torch

from nestynet.default_setup import dtype, initialize_environment

SEED = 41
N_ROWS = 48
COLUMNS = ("a", "T", "m")
TAU_TRUE = 0.15  # planted cosmic scatter in ln T at fixed a
SNAP_BUDGET = 9.0

initialize_environment(seed=SEED)


def make_table(rng):
    la = rng.uniform(np.log(0.3), np.log(30.0), N_ROWS)
    lt = 1.5 * la + TAU_TRUE * rng.standard_normal(N_ROWS)
    lm = 0.5 * la + 0.6 * rng.standard_normal(N_ROWS)
    truth = np.stack([la, lt, lm], axis=1)

    s_a = rng.uniform(0.01, 0.05, N_ROWS)
    s_t = 0.02 + 0.25 * (la - la.min()) / (la.max() - la.min())
    s_m = rng.uniform(0.05, 0.20, N_ROWS)
    rho = rng.uniform(0.1, 0.8, N_ROWS)

    covs = np.zeros((N_ROWS, 3, 3))
    covs[:, 0, 0] = s_a**2
    covs[:, 1, 1] = s_t**2
    covs[:, 2, 2] = s_m**2
    covs[:, 0, 1] = covs[:, 1, 0] = rho * s_a * s_t

    chol = np.linalg.cholesky(covs)
    noise = np.einsum("nij,nj->ni", chol, rng.standard_normal((N_ROWS, 3)))
    return np.exp(truth + noise), covs


def exact_objective(w, Z, C):
    s2 = torch.einsum("i,nij,j->n", w, C, w)
    y = Z @ w
    mu = (y / s2).sum() / (1.0 / s2).sum()
    return (((y - mu) ** 2) / s2).sum()


def soft_nll(w, log_tau, Z, C):
    """Twice the negative profile log-likelihood of a soft law.

    The metric gains the declared intrinsic block: var = w^T C_i w + tau^2,
    with tau^2 the scatter perpendicular to the law (in units of w.z with
    |w| = 1).  The log-determinant term is what identifies tau.
    """
    s2 = torch.einsum("i,nij,j->n", w, C, w) + torch.exp(2.0 * log_tau)
    y = Z @ w
    mu = (y / s2).sum() / (1.0 / s2).sum()
    return (((y - mu) ** 2) / s2).sum() + torch.log(s2).sum()


def fit_exact(Z, C):
    S = torch.cov(Z.T)
    Cbar = C.mean(dim=0)
    lam_c, V_c = torch.linalg.eigh(Cbar)
    W_isqrt = V_c @ torch.diag(lam_c.rsqrt()) @ V_c.T
    _, V = torch.linalg.eigh(W_isqrt @ S @ W_isqrt)
    w0 = W_isqrt @ V[:, 0]
    u = (w0 / torch.linalg.norm(w0)).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([u], max_iter=200, tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        w = u / torch.linalg.norm(u)
        loss = exact_objective(w, Z, C) + (torch.linalg.norm(u) - 1.0) ** 2
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        w = u / torch.linalg.norm(u)
    return (w if w[0] > 0 else -w).detach()


def fit_soft(Z, C, w_init):
    u = w_init.clone().requires_grad_(True)
    log_tau = torch.tensor(np.log(0.05), dtype=dtype, requires_grad=True)
    opt = torch.optim.LBFGS([u, log_tau], max_iter=300,
                            tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        w = u / torch.linalg.norm(u)
        loss = soft_nll(w, log_tau, Z, C) + (torch.linalg.norm(u) - 1.0) ** 2
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        w = u / torch.linalg.norm(u)
        if w[0] < 0:
            w = -w
    return w.detach(), log_tau.detach()


def observed_information_sd(w_hat, log_tau_hat, Z, C, h=1e-5):
    """Errors from the observed information in (sphere tangent, log tau)."""
    P = torch.eye(3, dtype=dtype) - torch.outer(w_hat, w_hat)
    _, _, Vt = torch.linalg.svd(P)
    B = Vt[:2].T

    def nll_at(t1, t2, lt):
        w = w_hat + t1 * B[:, 0] + t2 * B[:, 1]
        w = w / torch.linalg.norm(w)
        return soft_nll(w, lt, Z, C)

    x0 = torch.zeros(3, dtype=dtype)
    x0[2] = log_tau_hat

    def f(x):
        return nll_at(x[0], x[1], x[2]) / 2.0

    H = torch.zeros(3, 3, dtype=dtype)
    for i in range(3):
        for j in range(3):
            xpp = x0.clone(); xpp[i] += h; xpp[j] += h
            xpm = x0.clone(); xpm[i] += h; xpm[j] -= h
            xmp = x0.clone(); xmp[i] -= h; xmp[j] += h
            xmm = x0.clone(); xmm[i] -= h; xmm[j] -= h
            H[i, j] = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4 * h * h)
    cov = torch.linalg.inv(H)
    return B, cov


def main():
    rng = np.random.default_rng(SEED)
    values, log_covs = make_table(rng)
    Z = torch.log(torch.tensor(values, dtype=dtype))
    C = torch.tensor(log_covs, dtype=dtype)
    n = Z.shape[0]
    print(f"table handed over: {n} rows x 3 columns {COLUMNS}, "
          "full per-row covariances; no y designated\n")

    # Verdict 1: the exact-law gate refuses.
    w_exact = fit_exact(Z, C)
    dof = n - 3
    q = float(exact_objective(w_exact, Z, C))
    gate = 1.0 + 3.0 * np.sqrt(2.0 / dof)
    verdict = "REFUSED (correctly)" if q / dof > gate else "accepted"
    print(f"exact-law gate: best-direction chi^2/dof = {q / dof:.2f} "
          f"(gate at {gate:.2f}): {verdict}")
    assert q / dof > gate
    print("with measurement covariances alone this table has no exact law, "
          "and the machine says so\n")

    # Verdict 2: declare the intrinsic-scatter block and measure the softness.
    w_hat, log_tau_hat = fit_soft(Z, C, w_exact)
    tau_hat = float(torch.exp(log_tau_hat))
    B, cov = observed_information_sd(w_hat, log_tau_hat, Z, C)
    tau_sd = tau_hat * float(torch.sqrt(cov[2, 2]))  # delta method from log tau

    def slope_fn(w):
        return -w[0] / w[1]

    g = torch.zeros(2, dtype=dtype)
    hstep = 1e-6
    for j in range(2):
        wp = w_hat + hstep * B[:, j]
        wm = w_hat - hstep * B[:, j]
        g[j] = (slope_fn(wp / torch.linalg.norm(wp))
                - slope_fn(wm / torch.linalg.norm(wm))) / (2 * hstep)
    slope = float(slope_fn(w_hat))
    slope_sd = float(torch.sqrt(g @ cov[:2, :2] @ g))

    print("soft-law fit (metric = measurement covariances + tau^2 along the law):")
    print(f"  slope  d ln T / d ln a  = {slope:+.4f} +/- {slope_sd:.4f}")
    print(f"  perpendicular scatter   tau = {tau_hat:.4f} +/- {tau_sd:.4f}")
    tau_lnT = tau_hat / float(abs(w_hat[1]))
    tau_lnT_sd = tau_sd / float(abs(w_hat[1]))
    print(f"  equivalent ln T scatter at fixed a = {tau_lnT:.3f} +/- {tau_lnT_sd:.3f} "
          f"(planted: {TAU_TRUE})")

    # The direction still snaps, at fixed tau.
    nll_hat = float(soft_nll(w_hat, log_tau_hat, Z, C))
    v = torch.tensor((3.0, -2.0, 0.0), dtype=dtype)
    v = v / torch.linalg.norm(v)
    dnll = float(soft_nll(v, log_tau_hat, Z, C)) - nll_hat
    assert dnll < SNAP_BUDGET
    print(f"integer snap: (3, -2, 0) at cost {dnll:.2f} (budget {SNAP_BUDGET:.0f})")

    # Goodness after the fact: standardized residuals should be unit-scale.
    s2 = torch.einsum("i,nij,j->n", v, C, v) + tau_hat**2
    y = Z @ v
    mu = float((y / s2).sum() / (1.0 / s2).sum())
    rms = float(torch.sqrt((((y - mu) ** 2) / s2).mean()))
    print(f"snapped soft law: 3 ln a - 2 ln T = {mu:.4f}, "
          f"standardized residual RMS = {rms:.2f} (unit scale)")
    print("read back: T = a^(3/2) as a population relation with "
          f"{100 * tau_lnT:.0f} percent cosmic scatter, not a mechanical law")


if __name__ == "__main__":
    main()
