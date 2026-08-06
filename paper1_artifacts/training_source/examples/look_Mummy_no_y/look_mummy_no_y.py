# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Look Mummy, no y: data-only discovery of a law from a raw table.

No column is designated as the target.  The discovery routine receives a bare
table (planets: semi-major axis a, orbital period T, mass m) together with the
full per-row measurement covariances, and is asked to model the table.  The
symmetric errors-in-variables metric (every column noisy, none privileged)
turns the table's scatter into a curvature-like object; its noise-saturated
eigendirection, found in the automatically selected chart, snaps to the
integer law

    3 ln a - 2 ln T = 0,   i.e.   a^3 / T^2 = 1 AU^3/yr^2,

which is Kepler's third law, with the mass column certified as a spectator
even though it correlates with both a and T.

The per-row covariances are not bookkeeping: they are the metric that makes
"distance to the manifold" meaningful, and the Schur elimination of the
per-row latent true positions is exactly what carries them into the fit (the
script verifies the elimination against explicit per-row KKT projections to
machine precision).  Ignoring them (the ablation at the end) biases the
recovered exponent ratio by several honest standard deviations.

The discovery layer here is a deliberately small, self-contained miniature of
the abstraction machinery (nullspace scan -> chart selection -> integer snap
-> chi-square budget certificates); the certified full pipeline lives in the
sibling NestyNet_abstraction repository and consumes exactly the objects this
front end produces.
"""

import itertools

import numpy as np
import torch

from nestynet.default_setup import dtype, initialize_environment

SEED = 23
N_ROWS = 48
COLUMNS = ("a", "T", "m")
SNAP_MAX_ENTRY = 4  # integer exponents searched in [-4, 4]
SNAP_BUDGET = 9.0  # chi-square cost allowed for snapping (3 sigma)

initialize_environment(seed=SEED)


# ---------------------------------------------------------------------------
# The table.  Only make_table knows the truth; discover_table never sees it.
# ---------------------------------------------------------------------------
def make_table(rng):
    """A synthetic planet table in linear units, plus per-row log covariances.

    Kepler III is planted exactly (T = a^{3/2} in AU/yr units).  The mass
    column correlates with a (survey-like) but takes part in no law.  The
    noise is adversarial on purpose: the period errors grow along the
    manifold and the a-T errors are correlated row by row, which is exactly
    the situation in which ignoring the covariances biases a naive fit.
    """
    la = rng.uniform(np.log(0.3), np.log(30.0), N_ROWS)
    lt = 1.5 * la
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
    observed_log = truth + noise
    return np.exp(observed_log), covs


# ---------------------------------------------------------------------------
# The symmetric errors-in-variables front end (every column noisy, no y).
# ---------------------------------------------------------------------------
def profiled_residuals(w, Z, C):
    """Standardized orthogonal residuals of the hyperplane w.z = mu.

    This is the Schur-eliminated form: minimizing the per-row Mahalanobis
    distance to the plane over the latent true position gives exactly
    (w.z_i - mu)^2 / (w^T C_i w), with mu profiled by GLS.
    """
    s2 = torch.einsum("i,nij,j->n", w, C, w)
    y = Z @ w
    mu = (y / s2).sum() / (1.0 / s2).sum()
    return (y - mu) / torch.sqrt(s2), mu, s2


def objective(w, Z, C):
    r, _, _ = profiled_residuals(w, Z, C)
    return (r**2).sum()


def fit_direction(Z, C):
    """Fit the unit direction w minimizing the profiled chi-square.

    Seeded by the noise-whitened scatter spectrum (the rung-0 scan), then
    refined with LBFGS on an unconstrained vector u with w = u/|u| (the
    normalization of u is itself a gauge; a weak penalty pins it).
    """
    S = torch.cov(Z.T)
    Cbar = C.mean(dim=0)
    lam_c, V_c = torch.linalg.eigh(Cbar)
    Cbar_isqrt = V_c @ torch.diag(lam_c.rsqrt()) @ V_c.T
    lam, V = torch.linalg.eigh(Cbar_isqrt @ S @ Cbar_isqrt)
    spectrum = lam  # scatter measured in units of noise: ~1 means saturated
    w0 = Cbar_isqrt @ V[:, 0]

    u = (w0 / torch.linalg.norm(w0)).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([u], max_iter=200, tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        w = u / torch.linalg.norm(u)
        loss = objective(w, Z, C) + (torch.linalg.norm(u) - 1.0) ** 2
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        w = u / torch.linalg.norm(u)
        if w[0] < 0:
            w = -w
    return w.detach(), spectrum


def direction_covariance(w_hat, Z, C, h=1e-6):
    """Gauss-Newton covariance of the fitted direction on the sphere tangent.

    Finite differences of the profiled residual vector along an orthonormal
    tangent basis B at w_hat; Cov_t = (J^T J)^{-1}.  One curvature solve then
    prices any scalar of the direction (the sister-model recipe).
    """
    P = torch.eye(3, dtype=w_hat.dtype) - torch.outer(w_hat, w_hat)
    _, _, Vt = torch.linalg.svd(P)
    B = Vt[:2].T  # 3 x 2 tangent basis
    cols = []
    for j in range(2):
        wp = w_hat + h * B[:, j]
        wm = w_hat - h * B[:, j]
        rp, _, _ = profiled_residuals(wp / torch.linalg.norm(wp), Z, C)
        rm, _, _ = profiled_residuals(wm / torch.linalg.norm(wm), Z, C)
        cols.append((rp - rm) / (2 * h))
    J = torch.stack(cols, dim=1)
    cov_t = torch.linalg.inv(J.T @ J)
    return B, cov_t


def scalar_std(fn, w_hat, B, cov_t, h=1e-6):
    """Standard deviation of a scalar of the direction, by the pushforward."""
    g = torch.zeros(2, dtype=w_hat.dtype)
    for j in range(2):
        wp = w_hat + h * B[:, j]
        wm = w_hat - h * B[:, j]
        g[j] = (fn(wp / torch.linalg.norm(wp)) - fn(wm / torch.linalg.norm(wm))) / (2 * h)
    return float(torch.sqrt(g @ cov_t @ g))


def kkt_projection_check(w, mu, Z, C):
    """Verify the Schur elimination against explicit per-row KKT projections.

    For each row, solve the constrained projection (min Mahalanobis distance
    to the plane) as a full KKT linear system and compare the distance to the
    reweighted residual.  Agreement to machine precision is the point: the
    eliminated latents hand back exactly the w^T C w metric, which is how the
    supplied covariances enter the fit.
    """
    worst = 0.0
    for i in range(Z.shape[0]):
        Ci = C[i]
        zi = Z[i]
        Cinv = torch.linalg.inv(Ci)
        K = torch.zeros(4, 4, dtype=Z.dtype)
        K[:3, :3] = Cinv
        K[:3, 3] = w
        K[3, :3] = w
        rhs = torch.cat([Cinv @ zi, mu.reshape(1)])
        sol = torch.linalg.solve(K, rhs)
        z_hat = sol[:3]
        d2 = (zi - z_hat) @ Cinv @ (zi - z_hat)
        r2 = (w @ zi - mu) ** 2 / (w @ Ci @ w)
        worst = max(worst, float(abs(d2 - r2)))
    return worst


# ---------------------------------------------------------------------------
# The miniature discovery layer: charts, snap, certificates.
# ---------------------------------------------------------------------------
def integer_candidates(max_entry):
    """Primitive integer vectors up to sign, |entries| <= max_entry."""
    seen = set()
    for v in itertools.product(range(-max_entry, max_entry + 1), repeat=3):
        if v == (0, 0, 0):
            continue
        g = np.gcd.reduce(np.abs(v))
        v = tuple(int(x) for x in (np.array(v) // g))
        if v[::-1] < v:
            v = tuple(-x for x in v)
        seen.add(v)
    return sorted(seen)


def snap_direction(w_hat, Z, C, q_hat):
    """Rank primitive integer exponent vectors by their chi-square cost."""
    ranked = []
    for v in integer_candidates(SNAP_MAX_ENTRY):
        vt = torch.tensor(v, dtype=Z.dtype)
        vt = vt / torch.linalg.norm(vt)
        dq = float(objective(vt, Z, C)) - q_hat
        ranked.append((dq, v))
    ranked.sort(key=lambda t: t[0])
    return ranked


def discover_table(values, log_covs):
    """Model a bare table: no y, no truth, just values and covariances."""
    X = torch.tensor(values, dtype=dtype)
    C_log = torch.tensor(log_covs, dtype=dtype)

    # The chart dictionary.  Raw-chart covariances follow by the delta method
    # from the declared (fractional, i.e. log-space) measurement model.
    scale = X  # d(exp u)/du evaluated at the observed point
    C_raw = torch.einsum("ni,nij,nj->nij", scale, C_log, scale)
    charts = {"raw": (X, C_raw), "log": (torch.log(X), C_log)}

    n = X.shape[0]
    dof = n - 3  # n rows, minus the sphere direction (2) and the offset (1)
    report = {}
    print("chart scan (best-direction chi^2/dof; ~1 means a real constraint):")
    for name, (Z, C) in charts.items():
        w, spectrum = fit_direction(Z, C)
        q = float(objective(w, Z, C))
        saturated = q / dof < 1.0 + 3.0 * np.sqrt(2.0 / dof)
        report[name] = {"w": w, "q": q, "spectrum": spectrum, "ok": saturated}
        spec = ", ".join(f"{s:.1f}" for s in spectrum.tolist())
        print(
            f"  {name:4s}: chi^2/dof = {q / dof:7.2f}   "
            f"noise-normalized scatter spectrum [{spec}]   "
            f"{'CONSTRAINT' if saturated else 'no linear law in this chart'}"
        )

    selected = [name for name, r in report.items() if r["ok"]]
    if selected != ["log"]:
        raise RuntimeError(f"unexpected chart selection: {selected}")
    name = selected[0]
    Z, C = charts[name]
    w_hat, spectrum = report[name]["w"], report[name]["spectrum"]
    q_hat = report[name]["q"]
    print(f"selected chart: {name} (constraint direction saturated at the noise level)")
    print(
        f"second-smallest scatter eigenvalue = {spectrum[1]:.0f} x noise: "
        "no second law is hiding in this table"
    )

    # Certificate 0: the Schur elimination is exact (this is where the
    # covariances enter, and why the handover must include all of them).
    _, mu_hat, _ = profiled_residuals(w_hat, Z, C)
    worst = kkt_projection_check(w_hat, mu_hat, Z, C)
    assert worst < 1e-10, worst
    print(f"Schur certificate: reweighted residuals == exact per-row KKT projections (max |diff| = {worst:.1e})")

    # The fitted direction, with sister-style one-solve uncertainties on its
    # gauge-invariant scalars (the overall scale of w is pure gauge).
    B, cov_t = direction_covariance(w_hat, Z, C)
    slope = float(-w_hat[0] / w_hat[1])
    slope_sd = scalar_std(lambda w: -w[0] / w[1], w_hat, B, cov_t)
    m_share = float(w_hat[2])
    m_sd = scalar_std(lambda w: w[2], w_hat, B, cov_t)
    print("fitted law direction (log chart, unit norm):")
    print(f"  slope  d ln T / d ln a  = {slope:+.4f} +/- {slope_sd:.4f}")
    print(f"  mass participation w_m  = {m_share:+.4f} +/- {m_sd:.4f}  (consistent with 0)")

    # Integer snap with a chi-square budget, runner-up gap reported.
    ranked = snap_direction(w_hat, Z, C, q_hat)
    (dq_best, v_best), (dq_next, v_next) = ranked[0], ranked[1]
    assert dq_best < SNAP_BUDGET, (dq_best, v_best)
    if next(x for x in v_best if x != 0) < 0:  # orient: leading exponent positive
        v_best = tuple(-x for x in v_best)
    print(
        f"integer snap: {v_best} at chi^2 cost {dq_best:.2f} "
        f"(budget {SNAP_BUDGET:.0f}); runner-up {v_next} costs {dq_next:.1f}"
    )

    # Constrained refit at the snapped law: direction frozen, offset refit.
    v = torch.tensor(v_best, dtype=dtype)
    v = v / torch.linalg.norm(v)
    r_c, mu_c, s2_c = profiled_residuals(v, Z, C)
    chi2_dof_c = float((r_c**2).sum()) / (n - 1)
    mu_phys = float(mu_c / torch.linalg.norm(torch.tensor(v_best, dtype=dtype)))
    mu_sd = float(1.0 / torch.sqrt((1.0 / s2_c).sum()) / torch.linalg.norm(torch.tensor(v_best, dtype=dtype)))
    a_exp, t_exp, m_exp = v_best
    print(f"snapped law, refit: {a_exp} ln a {t_exp:+d} ln T {m_exp:+d} ln m = "
          f"{mu_phys:.4f} +/- {mu_sd:.4f}   (chi^2/dof = {chi2_dof_c:.2f})")
    print(
        f"  i.e. a^{a_exp} / T^{-t_exp} = {np.exp(mu_phys):.4f} AU^3/yr^2: "
        "Kepler's third law, constant included (GM_sun = 4 pi^2 AU^3/yr^2)"
    )

    # Spectator certificate: force the mass column into the law.
    forced = torch.tensor((3.0, -2.0, 1.0), dtype=dtype)
    forced = forced / torch.linalg.norm(forced)
    dq_forced = float(objective(forced, Z, C)) - q_hat
    print(f"spectator certificate: forcing m into the law, (3,-2,1), costs chi^2 = {dq_forced:.0f}: rejected")

    return Z, C, w_hat, slope, slope_sd, v_best


def naive_ablation(Z, slope_proper, slope_sd):
    """The same discovery with the covariances thrown away.

    Standardize each column, take the smallest principal component (classic
    metric-blind total least squares).  The heteroscedastic, correlated noise
    then biases the exponent ratio by several honest standard deviations: the
    covariances are the metric, not bookkeeping.
    """
    Zs = (Z - Z.mean(dim=0)) / Z.std(dim=0)
    _, _, Vt = torch.linalg.svd(Zs - Zs.mean(dim=0), full_matrices=False)
    w_std = Vt[-1]
    w_naive = w_std / Z.std(dim=0)  # back to log coordinates
    if w_naive[0] < 0:
        w_naive = -w_naive
    slope_naive = float(-w_naive[0] / w_naive[1])
    bias_sigma = abs(slope_naive - slope_proper) / slope_sd
    print("ablation, covariances ignored (standardized smallest-PC direction):")
    print(
        f"  slope = {slope_naive:+.4f} vs {slope_proper:+.4f} with the metric: "
        f"biased by {bias_sigma:.1f} honest sigma"
    )


def make_figure(values, log_covs, v_best, path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse
    except ImportError:
        print("matplotlib not available; skipping the figure")
        return
    la, lt = np.log(values[:, 0]), np.log(values[:, 1])
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    for i in range(len(la)):
        cov = log_covs[i][:2, :2]
        lam, V = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
        ax.add_patch(
            Ellipse((la[i], lt[i]), 2 * np.sqrt(lam[1]), 2 * np.sqrt(lam[0]),
                    angle=ang, facecolor="none", edgecolor="steelblue", lw=0.7)
        )
    ax.plot(la, lt, ".", ms=3, color="steelblue")
    gx = np.linspace(la.min() - 0.2, la.max() + 0.2, 2)
    a_exp, t_exp, _ = v_best
    ax.plot(gx, -(a_exp / t_exp) * gx, "k-", lw=1,
            label=rf"snapped law: ${a_exp}\,\ln a {t_exp:+d}\,\ln T = 0$")
    ax.set_xlabel(r"$\ln a$  [AU]")
    ax.set_ylabel(r"$\ln T$  [yr]")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Look Mummy, no y", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    print(f"figure written to {path}")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    values, log_covs = make_table(rng)
    print(f"table handed over: {values.shape[0]} rows x {values.shape[1]} columns "
          f"{COLUMNS}, linear units, with full per-row covariances; no y designated\n")
    Z, C, w_hat, ratio, ratio_sd, v_best = discover_table(values, log_covs)
    print()
    naive_ablation(Z, ratio, ratio_sd)
    make_figure(values, log_covs, v_best, __file__.replace(".py", ".pdf"))
