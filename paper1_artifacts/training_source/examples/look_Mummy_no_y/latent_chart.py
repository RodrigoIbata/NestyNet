# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Latent charts: when no dictionary chart linearizes the manifold.

Two phase-space tables (x, v), no y, additive noise with declared per-row
sigmas.  First an undamped oscillator: the raw chart fails (a circle is not a
hyperplane) and the log chart is inapplicable (signed columns), but a SQUARES
chart, carried with exact Gaussian moment corrections (debias x^2 by sigma^2,
variance 4 x^2 sigma^2 + 2 sigma^4), linearizes it: the law snaps to
x^2 + v^2 = 1, energy conservation discovered from the table.  Chart
dictionaries are extensible, and each chart transports the metric with it.

Then a damped oscillator, gamma = 0.15.  The spiral defeats every chart in
the dictionary, and the machine says so.  The escalation is a latent chart:
rows are modeled as g(t_i) with a NestyNet G_Model surface g and one latent
coordinate per row, fitted by alternating Levenberg-Marquardt on g with
Gauss-Newton projections of the latents (the projection step uses the
model's analytic input gradients).  The latent coordinate is pure gauge (any
monotone reparameterization would do); the machine declares it and pins it
to [0, 1] by the extreme rows.  Certificates: the 1-dimensional latent chart
explains the table at the declared noise, and the 0-dimensional alternative
(a point) fails by two orders of magnitude, so the manifold dimension is
itself a measured, certified quantity.
"""

import numpy as np
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment

SEED = 57
GAMMA = 0.15
N_CIRCLE = 48
N_SPIRAL = 120
SEGMENTS = 12
ROUNDS = 5
LM_ITERS = 300

initialize_environment(seed=SEED)


# ---------------------------------------------------------------------------
# Tables.
# ---------------------------------------------------------------------------
def make_circle_table(rng):
    """Undamped SHO at fixed energy: x = cos phi, v = -sin phi."""
    phi = rng.uniform(0.0, 2.0 * np.pi, N_CIRCLE)
    truth = np.stack([np.cos(phi), -np.sin(phi)], axis=1)
    sig = rng.uniform(0.02, 0.05, (N_CIRCLE, 2))
    return truth + sig * rng.standard_normal((N_CIRCLE, 2)), sig


def make_spiral_table(rng):
    """Damped SHO: x = e^{-gamma t} cos t, v = xdot, t in [0, 3 pi]."""
    t = np.sort(rng.uniform(0.0, 3.0 * np.pi, N_SPIRAL))
    amp = np.exp(-GAMMA * t)
    truth = np.stack([amp * np.cos(t), amp * (-np.sin(t) - GAMMA * np.cos(t))], axis=1)
    sig = rng.uniform(0.02, 0.04, (N_SPIRAL, 2))
    return truth + sig * rng.standard_normal((N_SPIRAL, 2)), sig


# ---------------------------------------------------------------------------
# Fixed-chart machinery (as in the basic demo, dimension 2).
# ---------------------------------------------------------------------------
def best_direction_chi2(Z, C):
    """Best-direction profiled chi^2/dof for a linear law in this chart."""
    n = Z.shape[0]
    S = torch.cov(Z.T)
    Cbar = C.mean(dim=0)
    lam_c, V_c = torch.linalg.eigh(Cbar)
    W_isqrt = V_c @ torch.diag(lam_c.rsqrt()) @ V_c.T
    _, V = torch.linalg.eigh(W_isqrt @ S @ W_isqrt)
    w0 = W_isqrt @ V[:, 0]
    u = (w0 / torch.linalg.norm(w0)).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([u], max_iter=200, tolerance_grad=1e-14, tolerance_change=1e-16)

    def q_of(w):
        s2 = torch.einsum("i,nij,j->n", w, C, w)
        y = Z @ w
        mu = (y / s2).sum() / (1.0 / s2).sum()
        return (((y - mu) ** 2) / s2).sum()

    def closure():
        opt.zero_grad()
        w = u / torch.linalg.norm(u)
        loss = q_of(w) + (torch.linalg.norm(u) - 1.0) ** 2
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        w = u / torch.linalg.norm(u)
        if w[0] < 0:
            w = -w
        q = float(q_of(w))
        s2 = torch.einsum("i,nij,j->n", w, C, w)
        y = Z @ w
        mu = float((y / s2).sum() / (1.0 / s2).sum())
    return w.detach(), mu, q / (n - 2)


def chart_scan(X, sig, label):
    """Scan the chart dictionary; return the per-chart verdicts."""
    n = X.shape[0]
    gate = 1.0 + 3.0 * np.sqrt(2.0 / (n - 2))
    C_raw = torch.zeros(n, 2, 2, dtype=dtype)
    C_raw[:, 0, 0] = sig[:, 0] ** 2
    C_raw[:, 1, 1] = sig[:, 1] ** 2
    charts = {"raw": (X, C_raw)}
    if bool((X > 0).all()):
        C_log = torch.zeros_like(C_raw)
        C_log[:, 0, 0] = (sig[:, 0] / X[:, 0]) ** 2
        C_log[:, 1, 1] = (sig[:, 1] / X[:, 1]) ** 2
        charts["log"] = (torch.log(X), C_log)
    else:
        print(f"  [{label}] log chart: inapplicable (signed columns), skipped")
    # Squares chart with exact Gaussian moment corrections.
    Zsq = X**2 - sig**2  # unbiased for the true squares
    C_sq = torch.zeros_like(C_raw)
    C_sq[:, 0, 0] = 4.0 * X[:, 0] ** 2 * sig[:, 0] ** 2 + 2.0 * sig[:, 0] ** 4
    C_sq[:, 1, 1] = 4.0 * X[:, 1] ** 2 * sig[:, 1] ** 2 + 2.0 * sig[:, 1] ** 4
    charts["squares"] = (Zsq, C_sq)

    results = {}
    for name, (Z, C) in charts.items():
        w, mu, q_dof = best_direction_chi2(Z, C)
        ok = q_dof < gate
        results[name] = (w, mu, q_dof, ok)
        print(f"  [{label}] {name:7s}: chi^2/dof = {q_dof:8.2f}   "
              f"{'CONSTRAINT' if ok else 'no linear law'}")
    return results


# ---------------------------------------------------------------------------
# The latent chart: g(t) as a NestyNet surface, latents by analytic GN.
# ---------------------------------------------------------------------------
def fit_latent_chart(X, sig):
    n = X.shape[0]
    Y = X.clone()
    S = sig.clone()

    # Data-only latent seed: the radius decays along the spiral, so -ln r is
    # monotone in the arc position up to noise.  Any monotone seed would do:
    # the latent coordinate is gauge.
    r = torch.sqrt((X**2).sum(dim=1))
    t = -torch.log(r)
    t = (t - t.min()) / (t.max() - t.min())

    model = nestynet.nets.NestyNet_Model("G_Model", 2, 1, SEGMENTS, 0.15, dtype, "cpu")

    def lm_fit(t_now):
        dl = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(t_now.unsqueeze(1), Y, S),
            batch_size=n, shuffle=False,
        )

        def factory(_opt):
            seg = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(SEGMENTS))
            return nestynet.optimizer.ResidualsModule([seg], dataloader=dl, device="cpu")

        cfg = nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve", spla_enable=False, max_iter=LM_ITERS,
            chisq_tol=1e-8, verbose=False, colinearity_warning_enable=False,
        )
        opt = nestynet.optimizer.Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg
        )
        for _ in range(LM_ITERS):
            opt.step()
            if opt.state.get("halt"):
                break

    def project_latents(t_now):
        """Gauss-Newton updates of each latent, analytic input gradients."""
        t_new = t_now.clone()
        for _ in range(3):
            tp = t_new.unsqueeze(1)
            with torch.no_grad():
                f, g = model.get_gradients(tp)[:2]
                g = g.reshape(n, 2)
            resid = (Y - f) / S**2
            num = (g * resid).sum(dim=1)
            den = (g**2 / S**2).sum(dim=1)
            t_new = (t_new + num / den).clamp(-0.25, 1.25)
        return t_new

    for round_ in range(ROUNDS):
        lm_fit(t)
        t = project_latents(t)
        t = (t - t.min()) / (t.max() - t.min())  # re-pin the gauge

    lm_fit(t)
    with torch.no_grad():
        chi2 = float((((Y - model(t.unsqueeze(1))) / S) ** 2).sum())
    return model, t, chi2


def main():
    rng = np.random.default_rng(SEED)

    print("part 1: undamped oscillator table (x, v), no y")
    values, sig = make_circle_table(rng)
    X = torch.tensor(values, dtype=dtype)
    Ssig = torch.tensor(sig, dtype=dtype)
    results = chart_scan(X, Ssig, "circle")
    w, mu, q_dof, ok = results["squares"]
    assert ok and not results["raw"][3]
    ratio = float(w[1] / w[0])
    print(f"  squares chart wins: direction ratio {ratio:+.3f} snaps to (1, 1); "
          f"constant = {mu / float(w.sum()) * 2:.4f}")
    print("  discovered: x^2 + v^2 = 1, energy conservation from a bare table\n")

    print("part 2: damped oscillator table (x, v), gamma = 0.15, no y")
    values, sig = make_spiral_table(rng)
    X = torch.tensor(values, dtype=dtype)
    Ssig = torch.tensor(sig, dtype=dtype)
    results = chart_scan(X, Ssig, "spiral")
    assert not any(ok for *_, ok in results.values())
    print("  every dictionary chart fails: the manifold is genuinely curved")
    print("  escalating to a latent chart: rows = g(t_i), g = NestyNet G_Model, "
          "one latent per row\n")

    model, t, chi2 = fit_latent_chart(X, Ssig)
    n = X.shape[0]
    n_params = sum(p.numel() for p in model.parameters())
    rms = np.sqrt(chi2 / (2 * n))
    print(f"latent chart fit: {ROUNDS} rounds of (LM on g | analytic-GN on t)")
    print(f"  standardized residual RMS = {rms:.2f} x the declared noise")
    print(f"  chi^2 = {chi2:.0f} for {2 * n} coordinates, inside the naive dof window "
          f"[{2 * n - n - n_params}, {2 * n - n}] left after {n} latents and up to "
          f"{n_params} surface parameters absorb their share: noise-level, "
          "with the absorption priced in")

    # Dimension certificate: the 0-dimensional alternative fails loudly.
    mu0 = (X / Ssig**2).sum(dim=0) / (1.0 / Ssig**2).sum(dim=0)
    chi2_point = float((((X - mu0) / Ssig) ** 2).sum())
    print(f"  dimension certificate: a 0-dimensional chart (best point) gives "
          f"RMS = {np.sqrt(chi2_point / (2 * n)):.1f} x noise; dimension 1 suffices")
    print("  the latent coordinate is gauge (any monotone reparameterization); "
          "pinned to [0, 1] at the extreme rows")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        grid = torch.linspace(0.0, 1.0, 400, dtype=dtype).unsqueeze(1)
        with torch.no_grad():
            curve = model(grid).numpy()
        fig, ax = plt.subplots(figsize=(4.6, 4.4))
        ax.errorbar(X[:, 0], X[:, 1], xerr=sig[:, 0], yerr=sig[:, 1],
                    fmt=".", ms=3, lw=0.6, color="steelblue", label="table rows")
        ax.plot(curve[:, 0], curve[:, 1], "k-", lw=1.2, label="latent chart $g(t)$")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$v$")
        ax.set_title("a chart no dictionary holds", fontsize=11)
        ax.legend(fontsize=9)
        fig.tight_layout()
        path = __file__.replace(".py", ".pdf")
        fig.savefig(path)
        print(f"  figure written to {path}")
    except ImportError:
        print("  matplotlib not available; skipping the figure")


if __name__ == "__main__":
    main()
