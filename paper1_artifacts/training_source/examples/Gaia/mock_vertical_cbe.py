# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Mock statistical vertical-acceleration measurement from the stationary
collisionless Boltzmann equation, using NestyNet's analytic, derivative-gap-
certified gradients of a fitted phase-space log-distribution-function.

Why this is the right demonstration for the paper: the observable (the vertical
acceleration K_z(z)) is a *ratio of derivatives of a fitted surface*, and the
paper's thesis is derivatives you can certify.  Crucially the method needs no
stellar *density* -- the DF normalization cancels -- so it dodges the selection-
function graveyard; it needs only phase-space log-gradients, NestyNet's home turf.

Mock physics: a 1D self-gravitating isothermal slab.  Stars are drawn from the
stationary DF
    f(z, v) = n0 * exp( -(v^2/2 + Phi(z)) / sigma^2 ),   Phi(z) = 2 sigma^2 ln cosh(z/a),
so the density is rho(z) ~ sech^2(z/a) and the *truth* is
    K_z(z) = -dPhi/dz = -(2 sigma^2 / a) tanh(z/a).
f depends only on the energy E = v^2/2 + Phi, so the stationary CBE holds exactly:
    v df/dz + K_z(z) df/dv = 0.

Method (density-free): fit  g_hat = ln f_hat  as a NestyNet segmented surface to
binned log-counts.  The CBE is *linear in K_z*, so a per-z-bin generalized least
squares over the stars gives (this is the GLS, not the ill-conditioned pointwise
ratio, so midplane df/dv -> 0 does not blow up)
    K_z(z_j) = - sum_i v_i g_z,i g_v,i  /  sum_i g_v,i^2 ,   i in bin j,
with g_z = d g_hat/dz, g_v = d g_hat/dv from `model.grad`.  Bootstrap over stars
(refitting the DF each resample) gives an honest covariance on K_z(z).

Option A adds a smooth coefficient-field hierarchy:
    K_z(z) = sum_l beta_l B_l(z),
solved first from the original CBE rows and then with the z-differentiated rows
    v g_zz + K_z'(z) g_v + K_z(z) g_zv = 0.
This keeps the density-sensitive rung linear in the same coefficients instead of
finite-differencing noisy binned force points.

Option B adds a population hierarchy.  Separate tracer populations have separate
fitted log-DFs g_p(z, v) but share the same gravitational field, so their CBE rows
stack into one overdetermined solve:
    r_ip = v_ip g_{z,ip} + K_z(z_ip) g_{v,ip}.
The cross-population scatter of the independently recovered K_z estimates is a
data-only diagnostic for population-dependent model-class bias.

Figures:
  1. kz_recovery.png    recovered K_z(z) +/- bootstrap band vs the analytic truth.
  2. certificate.png    the derivative-gap certificate: the fit's gradient error
                        vs the interpolation bound sqrt(value_err * hess_err) as
                        the sample grows -- "the error bar knew" -- validated
                        against truth on the mock (impossible on real data, which
                        is exactly why a mock demonstration comes first).
  3. kz_tower.png       the smooth coefficient-field and differentiated-CBE tower.
  4. kz_population.png  the shared-force population hierarchy, when --npop>1.

Run from the NestyNet repo root:
    python examples/Gaia/mock_vertical_cbe.py
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import torch
from scipy.interpolate import BSpline

import nestynet
from nestynet.default_setup import initialize_environment

torch.set_default_dtype(torch.float64)
DEV = torch.device("cpu")
SIGMA = 1.0      # velocity dispersion (velocity unit)
A = 1.0          # slab scale (length unit)


# ----------------------------------------------------------------------------
# mock: known potential + stationary isothermal DF
# ----------------------------------------------------------------------------
def kz_true(z):
    return -(2.0 * SIGMA**2 / A) * np.tanh(z / A)


def dkz_dz_true(z):
    return -(2.0 * SIGMA**2 / A**2) / np.cosh(z / A) ** 2


def phi_true(z):
    return 2.0 * SIGMA**2 * np.log(np.cosh(z / A))


def logf_true(z, v, tracer_sigma=SIGMA):
    # ln f up to an additive constant (the constant is unobservable and cancels
    # in every derivative; we drop it and de-mean when comparing to the fit)
    return -(0.5 * v**2 + phi_true(z)) / float(tracer_sigma)**2


def sample_stars(n, zmax, vmax, rng, tracer_sigma=SIGMA):
    """Draw (z, v) from a tracer DF in the fixed slab potential.

    The default tracer has sigma=SIGMA, where p(z) is exactly sech^2(z/a).  Other
    tracer populations use p(z) proportional to exp[-Phi(z)/sigma_p^2], sampled
    by rejection inside the same finite mock window.
    """
    tracer_sigma = float(tracer_sigma)
    if np.isclose(tracer_sigma, SIGMA):
        z = np.empty(0)
        while z.size < n:
            u = rng.uniform(-1.0 + 1e-9, 1.0 - 1e-9, size=2 * (n - z.size))
            zc = A * np.arctanh(u)
            z = np.concatenate([z, zc[np.abs(zc) < zmax]])
    else:
        chunks = []
        total = 0
        while total < n:
            size = max(4096, 3 * (n - total))
            zc = rng.uniform(-zmax, zmax, size=size)
            accept = rng.random(size) < np.exp(-phi_true(zc) / tracer_sigma**2)
            za = zc[accept]
            chunks.append(za)
            total += za.size
        z = np.concatenate(chunks)
    z = z[:n]
    v = rng.normal(0.0, tracer_sigma, size=n)
    keep = np.abs(v) < vmax
    return z[keep], v[keep]


# ----------------------------------------------------------------------------
# fit ln f as a NestyNet segmented surface to binned log-counts
# ----------------------------------------------------------------------------
def _bin(z, v, *, nbin, zmax, vmax, min_count):
    """2D histogram -> (bin centers X, counts N, debiased log-counts y, Poisson sigma).
    Debias E[ln N] ~ ln(mu) - 1/(2 mu) (z-dependent, worst in the wings) with y = ln N + 1/(2N);
    weight each bin by its Poisson noise floor Var(ln N) ~ 1/N via sigma = 1/sqrt(N)."""
    counts, ze, ve = np.histogram2d(z, v, bins=nbin, range=[[-zmax, zmax], [-vmax, vmax]])
    zc = 0.5 * (ze[:-1] + ze[1:]); vc = 0.5 * (ve[:-1] + ve[1:])
    ZC, VC = np.meshgrid(zc, vc, indexing="ij")
    mask = counts >= min_count
    N = counts[mask]
    X = np.column_stack([ZC[mask], VC[mask]])
    y = np.log(N) + 0.5 / N
    sig = 1.0 / np.sqrt(N)
    return X, N, y, sig


def _fit_weighted(X, y, sig, *, segments, scale, max_iter, seed):
    """Poisson-weighted LM fit of g_hat to binned log-counts; (x,y,y_sigma) -> W = 1/sigma^2."""
    initialize_environment(seed)
    m = nestynet.nets.NestyNet_Model("G_Model", 1, 2, segments, scale, torch.float64, DEV)
    adaptor = nestynet.adaptors.SegmentedAdaptor(m, segments=torch.arange(segments))
    xt = torch.tensor(X)
    yt = torch.tensor(y).reshape(-1, 1)
    st = torch.tensor(sig).reshape(-1, 1)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xt, yt, st), batch_size=len(X))

    def fac(_o):
        return nestynet.optimizer.ResidualsModule(providers=[adaptor], dataloader=dl, device=DEV)

    cfg = nestynet.optimizer.LMConfig(LM_strategy="direct_solve", max_iter=max_iter,
                                      iter_info=10**9, chisq_tol=1e-18)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(m.parameters(), [fac], cfg=cfg)
    for _ in range(max_iter):
        opt.step()
        if opt.state.get("halt"):
            break
    return m


def _chi2_dof(m, X, y, sig, *, held_out):
    xt = torch.tensor(X)
    with torch.no_grad():
        r = m(xt).reshape(-1).cpu().numpy() - y
    w = 1.0 / sig**2
    r = r - np.sum(w * r) / np.sum(w)               # drop the unobservable additive constant
    npar = 0 if held_out else sum(p.numel() for p in m.parameters())
    return float(np.sum((r / sig) ** 2) / max(1, len(X) - npar))


def fit_logdf(z, v, *, nbin, zmax, vmax, segments, scale, max_iter, min_count, seed):
    """Poisson-weighted, debiased log-DF fit; returns (model, weighted chi2/dof)."""
    X, N, y, sig = _bin(z, v, nbin=nbin, zmax=zmax, vmax=vmax, min_count=min_count)
    y = y - y.mean()
    m = _fit_weighted(X, y, sig, segments=segments, scale=scale, max_iter=max_iter, seed=seed)
    return m, _chi2_dof(m, X, y, sig, held_out=False)


def choose_segments(z, v, seg_grid, *, nbin, zmax, vmax, scale, max_iter, min_count, seed):
    """Discrepancy principle: grow capacity until *validation* chi2/dof reaches the Poisson
    noise floor (~1).  Makes the segment count a rule the paper can state, not a tuning knob;
    a train chi2/dof driven well below 1 while val stalls is the overfit alarm."""
    X, N, y, sig = _bin(z, v, nbin=nbin, zmax=zmax, vmax=vmax, min_count=min_count)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X)); half = len(X) // 2
    tr, va = perm[:half], perm[half:]
    res = []
    for S in seg_grid:
        m = _fit_weighted(X[tr], y[tr] - y[tr].mean(), sig[tr],
                          segments=S, scale=scale, max_iter=max_iter, seed=seed)
        tr_c = _chi2_dof(m, X[tr], y[tr], sig[tr], held_out=False)
        va_c = _chi2_dof(m, X[va], y[va], sig[va], held_out=True)
        res.append((S, tr_c, va_c))
    # smallest capacity whose held-out chi2/dof reaches the Poisson floor (~1); else closest to 1
    below = [r for r in res if r[2] <= 1.0]
    chosen = below[0][0] if below else min(res, key=lambda r: abs(r[2] - 1.0))[0]
    print("  discrepancy-principle capacity sweep (train chi2/dof, val chi2/dof):")
    for S, tr_c, va_c in res:
        print(f"    S={S:>3}  train={tr_c:.3f}  val={va_c:.3f}"
              f"{'   <-- selected (smallest at the noise floor)' if S == chosen else ''}")
    print(f"  --> discrepancy rule selects S = {chosen} (capacity is method, not tuning)")
    return chosen


def choose_segments_cbe(z, v, seg_grid, *, nbin, zmax, vmax, zfit, nzbin, scale,
                        max_iter, min_count, vfit, seed):
    """Derivative-space capacity rule: pick S minimizing the *held-out CBE residual*
    (the physics itself), not the value chi2 -- data-only, one criterion swap.
    This is a corollary of the interpolation law: among value-adequate fits ||e||
    is pinned at the noise floor, so ||grad e|| ~ sqrt(||e||_floor * |e|_H2) rises
    with any injected curvature -- the derivative-optimal S is the *small edge* of
    the value-adequate band (the value discrepancy rule finds the band; this
    resolves its edge -- they compose, they do not compete).

    REAL-DATA CIRCULARITY GUARD (a no-op on this stationary, (z,v)-even mock, but
    load-bearing on Gaia): the CBE residual *contains* the disequilibrium/phase-
    spiral signal (the part odd under (z,v)->(-z,-v)), so minimizing the full
    residual on real data would tune the fit toward *hiding* disequilibrium.  On
    real data, select on the EVEN-parity component only and measure disequilibrium
    on the ODD component the selector never saw.  Here f is exactly even, so the
    odd part is pure noise and selecting on the full residual is safe."""
    zedges = np.linspace(-zfit, zfit, nzbin + 1)
    rng = np.random.default_rng(seed + 99)
    perm = rng.permutation(z.size); h = z.size // 2
    tr, va = perm[:h], perm[h:2 * h]
    print("  derivative-space (held-out CBE-residual) capacity sweep:")
    res = []
    for S in seg_grid:
        m, _ = fit_logdf(z[tr], v[tr], nbin=nbin, zmax=zmax, vmax=vmax, segments=S,
                         scale=scale, max_iter=max_iter, min_count=min_count, seed=seed)
        _, kz = solve_kz(m, z[tr], v[tr], zedges, vfit)         # K_z from the train half
        gz, gv = grads_at(m, z[va], v[va])                     # gradients on the held-out half
        keep = np.abs(v[va]) <= vfit
        zk, vk, gzk, gvk = z[va][keep], v[va][keep], gz[keep], gv[keep]
        idx = np.clip(np.digitize(zk, zedges) - 1, 0, kz.size - 1)
        r = vk * gzk + np.nan_to_num(kz[idx]) * gvk            # CBE residual on held-out stars
        res.append((S, float(np.sqrt(np.mean(r ** 2)))))
        print(f"    S={S:>3}  held-out CBE-residual RMS = {res[-1][1]:.4f}")
    chosen = min(res, key=lambda t: t[1])[0]
    print(f"  --> derivative-space rule selects S = {chosen}")
    return chosen


def grads_at(m, z, v):
    """Analytic d g_hat/dz, d g_hat/dv at the (z, v) points."""
    xt = torch.tensor(np.column_stack([z, v]))
    with torch.no_grad():
        g = m.base_model.grad(xt)          # (N, 1, 2)
    g = g[:, 0, :].cpu().numpy()
    return g[:, 0], g[:, 1]     # g_z, g_v


def hessian_at(m, z, v):
    """Analytic Hessian entries of g_hat at the (z, v) points."""
    xt = torch.tensor(np.column_stack([z, v]))
    with torch.no_grad():
        h = m.base_model.grad_grad(xt)[:, 0, :, :].cpu().numpy()
    return h[:, 0, 0], h[:, 0, 1], h[:, 1, 1]  # g_zz, g_zv, g_vv


# ----------------------------------------------------------------------------
# per-z-bin GLS solve of the stationary CBE for K_z(z)
# ----------------------------------------------------------------------------
def solve_kz(m, z, v, zedges, vfit=None):
    gz, gv = grads_at(m, z, v)
    if vfit is not None:                    # the GLS is v^2-weighted; keep the
        keep = np.abs(v) <= vfit            # well-sampled |v| where the fit is reliable
        z, v, gz, gv = z[keep], v[keep], gz[keep], gv[keep]
    zj = 0.5 * (zedges[:-1] + zedges[1:])
    kz = np.full(zj.size, np.nan)
    idx = np.digitize(z, zedges) - 1
    for j in range(zj.size):
        s = idx == j
        denom = np.sum(gv[s] ** 2)
        if s.sum() > 20 and denom > 0:
            kz[j] = -np.sum(v[s] * gz[s] * gv[s]) / denom
    return zj, kz


# ----------------------------------------------------------------------------
# smooth coefficient-field hierarchy: K_z(z) = sum_l beta_l B_l(z)
# ----------------------------------------------------------------------------
@dataclass
class ForceBasis:
    kind: str
    zmin: float
    zmax: float
    n_basis: int
    degree: int = 0
    knots: np.ndarray | None = None
    edges: np.ndarray | None = None

    def design(self, z, derivative=0):
        z = np.asarray(z, dtype=float).reshape(-1)
        if self.kind == "bins":
            out = np.zeros((z.size, self.n_basis), dtype=float)
            if derivative:
                return out
            idx = np.digitize(z, self.edges) - 1
            idx[z == self.edges[-1]] = self.n_basis - 1
            ok = (idx >= 0) & (idx < self.n_basis)
            out[np.where(ok)[0], idx[ok]] = 1.0
            return out

        if self.kind != "bspline":
            raise ValueError(f"unknown force basis kind {self.kind!r}")
        if derivative > self.degree:
            return np.zeros((z.size, self.n_basis), dtype=float)
        zc = np.clip(z, self.zmin, self.zmax)
        eye = np.eye(self.n_basis)
        cols = []
        for j in range(self.n_basis):
            spl = BSpline(self.knots, eye[j], self.degree, extrapolate=False)
            if derivative:
                spl = spl.derivative(derivative)
            cols.append(np.nan_to_num(spl(zc), nan=0.0, posinf=0.0, neginf=0.0))
        return np.column_stack(cols)


@dataclass
class PopulationFit:
    label: str
    tracer_sigma: float
    z: np.ndarray
    v: np.ndarray
    model: object
    segments: int
    chi2: float


def make_force_basis(kind, *, zfit, nzbin, basis_dim, degree):
    zmin, zmax = -float(zfit), float(zfit)
    if kind == "bins":
        edges = np.linspace(zmin, zmax, int(nzbin) + 1)
        return ForceBasis("bins", zmin, zmax, int(nzbin), edges=edges)
    if kind != "bspline":
        raise ValueError(f"unknown force basis kind {kind!r}")
    n_basis = int(basis_dim)
    if n_basis < 2:
        raise ValueError("--tower-basis-dim must be at least 2")
    degree = max(0, min(int(degree), n_basis - 1))
    n_inner = max(0, n_basis - degree - 1)
    if n_inner:
        inner = np.linspace(zmin, zmax, n_inner + 2)[1:-1]
    else:
        inner = np.empty(0)
    knots = np.concatenate([
        np.full(degree + 1, zmin),
        inner,
        np.full(degree + 1, zmax),
    ])
    return ForceBasis("bspline", zmin, zmax, n_basis, degree=degree, knots=knots)


def _ridge_lstsq(A, b, ridge):
    finite = np.isfinite(b) & np.all(np.isfinite(A), axis=1)
    A = A[finite]
    b = b[finite]
    if A.size == 0:
        return np.zeros(A.shape[1] if A.ndim == 2 else 0)
    if ridge <= 0.0:
        beta = np.linalg.lstsq(A, b, rcond=None)[0]
        return beta if np.all(np.isfinite(beta)) else np.zeros(A.shape[1])
    lhs = A.T @ A
    rhs = A.T @ b
    scale = float(np.trace(lhs) / max(1, lhs.shape[0]))
    lhs = lhs + float(ridge) * max(scale, 1.0) * np.eye(lhs.shape[0])
    try:
        beta = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return beta if np.all(np.isfinite(beta)) else np.zeros(A.shape[1])


def _finite_rms(x):
    x = np.asarray(x, dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(x ** 2)))


def solve_kz_basis(m, z, v, basis, *, vfit=None, include_d1=False,
                   d1_weight=1.0, ridge=0.0):
    """Linear coefficient-field solve for K_z and, optionally, its derivative rung.

    The zeroth rung solves v g_z + K_z g_v = 0 with K_z(z)=B(z) beta.
    The first differentiated rung adds
    v g_zz + K_z' g_v + K_z g_zv = 0, still linear in beta.
    """
    keep = (z >= basis.zmin) & (z <= basis.zmax)
    if vfit is not None:
        keep &= np.abs(v) <= float(vfit)
    zk = z[keep]
    vk = v[keep]
    if zk.size == 0:
        beta = np.zeros(basis.n_basis)
        return {"basis": basis, "beta": beta, "include_d1": bool(include_d1), "rows0": 0, "rows1": 0}

    gz, gv = grads_at(m, zk, vk)
    B0 = basis.design(zk, derivative=0)
    A0 = gv[:, None] * B0
    b0 = -vk * gz
    blocks_A = [A0]
    blocks_b = [b0]
    rows1 = 0
    A1 = b1 = None

    if include_d1:
        gzz, gzv, _gvv = hessian_at(m, zk, vk)
        B1 = basis.design(zk, derivative=1)
        A1 = gv[:, None] * B1 + gzv[:, None] * B0
        b1 = -vk * gzz
        w = float(d1_weight)
        blocks_A.append(w * A1)
        blocks_b.append(w * b1)
        rows1 = int(A1.shape[0])

    Aall = np.vstack(blocks_A)
    ball = np.concatenate(blocks_b)
    beta = _ridge_lstsq(Aall, ball, ridge)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r0 = A0 @ beta - b0
        r1 = None if A1 is None else A1 @ beta - b1
    out = {
        "basis": basis,
        "beta": beta,
        "include_d1": bool(include_d1),
        "rows0": int(A0.shape[0]),
        "rows1": rows1,
        "rms0": _finite_rms(r0),
    }
    if A1 is not None:
        out["rms1"] = _finite_rms(r1)
    return out


def eval_kz_solution(sol, z, derivative=0):
    return sol["basis"].design(z, derivative=derivative) @ sol["beta"]


def _tower_solution_metrics(sol, z_eval, z_deriv):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        kz = eval_kz_solution(sol, z_eval, derivative=0)
    rms_kz = _finite_rms(kz - kz_true(z_eval))
    if sol["basis"].kind == "bins":
        rms_dkz = np.nan
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            dkz = eval_kz_solution(sol, z_deriv, derivative=1)
        rms_dkz = _finite_rms(dkz - dkz_dz_true(z_deriv))
    return float(rms_kz), float(rms_dkz)


def run_tower_diagnostics(m, z, v, zedges, args):
    if args.no_tower:
        return None
    z_eval = 0.5 * (zedges[:-1] + zedges[1:])
    z_grid = np.linspace(-args.zfit, args.zfit, int(args.tower_grid))
    bins = make_force_basis("bins", zfit=args.zfit, nzbin=args.nzbin,
                            basis_dim=args.nzbin, degree=0)
    smooth = make_force_basis(args.tower_basis, zfit=args.zfit, nzbin=args.nzbin,
                              basis_dim=args.tower_basis_dim, degree=args.tower_degree)
    sols = [
        ("binned-r0", solve_kz_basis(m, z, v, bins, vfit=args.vfit,
                                     include_d1=False, ridge=0.0)),
        ("smooth-r0", solve_kz_basis(m, z, v, smooth, vfit=args.vfit,
                                      include_d1=False, ridge=args.tower_ridge)),
        ("smooth-r0+d1", solve_kz_basis(m, z, v, smooth, vfit=args.vfit,
                                         include_d1=True,
                                         d1_weight=args.tower_d1_weight,
                                         ridge=args.tower_ridge)),
    ]
    print("  coefficient-field tower diagnostics:")
    out_sols = []
    for label, sol in sols:
        rms_kz, rms_dkz = _tower_solution_metrics(sol, z_eval, z_grid)
        sol.update({"label": label, "rms_kz": rms_kz, "rms_dkz": rms_dkz})
        out_sols.append(sol)
        d_part = "n/a" if not np.isfinite(rms_dkz) else f"{rms_dkz:.4f}"
        extra = f"  r1={sol['rms1']:.4e}" if "rms1" in sol else ""
        print(
            f"    {label:12s} rows0={sol['rows0']:>7} rows1={sol['rows1']:>7} "
            f"r0={sol['rms0']:.4e}{extra}  Kz_RMS={rms_kz:.4f}  dKz_RMS={d_part}"
        )
    return {"z_eval": z_eval, "z_grid": z_grid, "solutions": out_sols}


# ----------------------------------------------------------------------------
# population hierarchy: separate tracer DFs, one shared K_z(z)
# ----------------------------------------------------------------------------
def solve_kz_stack(populations, zedges, vfit=None):
    """Stack the binned CBE GLS rows over populations that share one K_z(z)."""
    zj = 0.5 * (zedges[:-1] + zedges[1:])
    numer = np.zeros(zj.size)
    denom = np.zeros(zj.size)
    rows = np.zeros(zj.size, dtype=int)
    for pop in populations:
        gz, gv = grads_at(pop.model, pop.z, pop.v)
        keep = (pop.z >= zedges[0]) & (pop.z <= zedges[-1])
        if vfit is not None:
            keep &= np.abs(pop.v) <= float(vfit)
        zk, vk, gzk, gvk = pop.z[keep], pop.v[keep], gz[keep], gv[keep]
        idx = np.digitize(zk, zedges) - 1
        idx[zk == zedges[-1]] = zj.size - 1
        ok = (idx >= 0) & (idx < zj.size) & np.isfinite(gzk) & np.isfinite(gvk)
        np.add.at(numer, idx[ok], vk[ok] * gzk[ok] * gvk[ok])
        np.add.at(denom, idx[ok], gvk[ok] ** 2)
        np.add.at(rows, idx[ok], 1)
    kz = np.full(zj.size, np.nan)
    good = (rows > 20) & (denom > 0)
    kz[good] = -numer[good] / denom[good]
    return zj, kz, rows


def solve_kz_basis_stack(populations, basis, *, vfit=None, include_d1=False,
                         d1_weight=1.0, ridge=0.0):
    """Smooth shared-force solve with rows stacked over independent tracers."""
    A0_blocks = []
    b0_blocks = []
    A1_blocks = []
    b1_blocks = []
    for pop in populations:
        keep = (pop.z >= basis.zmin) & (pop.z <= basis.zmax)
        if vfit is not None:
            keep &= np.abs(pop.v) <= float(vfit)
        zk = pop.z[keep]
        vk = pop.v[keep]
        if zk.size == 0:
            continue
        gz, gv = grads_at(pop.model, zk, vk)
        B0 = basis.design(zk, derivative=0)
        A0_blocks.append(gv[:, None] * B0)
        b0_blocks.append(-vk * gz)

        if include_d1:
            gzz, gzv, _gvv = hessian_at(pop.model, zk, vk)
            B1 = basis.design(zk, derivative=1)
            A1_blocks.append(gv[:, None] * B1 + gzv[:, None] * B0)
            b1_blocks.append(-vk * gzz)

    if not A0_blocks:
        beta = np.zeros(basis.n_basis)
        return {"basis": basis, "beta": beta, "include_d1": bool(include_d1),
                "rows0": 0, "rows1": 0, "rms0": np.nan}

    A0 = np.vstack(A0_blocks)
    b0 = np.concatenate(b0_blocks)
    blocks_A = [A0]
    blocks_b = [b0]
    rows1 = 0
    A1 = b1 = None
    if include_d1 and A1_blocks:
        A1 = np.vstack(A1_blocks)
        b1 = np.concatenate(b1_blocks)
        w = float(d1_weight)
        blocks_A.append(w * A1)
        blocks_b.append(w * b1)
        rows1 = int(A1.shape[0])

    Aall = np.vstack(blocks_A)
    ball = np.concatenate(blocks_b)
    beta = _ridge_lstsq(Aall, ball, ridge)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r0 = A0 @ beta - b0
        r1 = None if A1 is None else A1 @ beta - b1
    out = {
        "basis": basis,
        "beta": beta,
        "include_d1": bool(include_d1),
        "rows0": int(A0.shape[0]),
        "rows1": rows1,
        "rms0": _finite_rms(r0),
    }
    if A1 is not None:
        out["rms1"] = _finite_rms(r1)
    return out


def run_population_tower_diagnostics(populations, zedges, args):
    if args.no_tower:
        return None
    z_eval = 0.5 * (zedges[:-1] + zedges[1:])
    z_grid = np.linspace(-args.zfit, args.zfit, int(args.tower_grid))
    bins = make_force_basis("bins", zfit=args.zfit, nzbin=args.nzbin,
                            basis_dim=args.nzbin, degree=0)
    smooth = make_force_basis(args.tower_basis, zfit=args.zfit, nzbin=args.nzbin,
                              basis_dim=args.tower_basis_dim, degree=args.tower_degree)
    sols = [
        ("shared-binned-r0", solve_kz_basis_stack(populations, bins, vfit=args.vfit,
                                                  include_d1=False, ridge=0.0)),
        ("shared-smooth-r0", solve_kz_basis_stack(populations, smooth, vfit=args.vfit,
                                                  include_d1=False,
                                                  ridge=args.tower_ridge)),
        ("shared-r0+d1", solve_kz_basis_stack(populations, smooth, vfit=args.vfit,
                                              include_d1=True,
                                              d1_weight=args.tower_d1_weight,
                                              ridge=args.tower_ridge)),
    ]
    print("  population-stacked coefficient-field diagnostics:")
    out_sols = []
    for label, sol in sols:
        rms_kz, rms_dkz = _tower_solution_metrics(sol, z_eval, z_grid)
        sol.update({"label": label, "rms_kz": rms_kz, "rms_dkz": rms_dkz})
        out_sols.append(sol)
        d_part = "n/a" if not np.isfinite(rms_dkz) else f"{rms_dkz:.4f}"
        extra = f"  r1={sol['rms1']:.4e}" if "rms1" in sol else ""
        print(
            f"    {label:16s} rows0={sol['rows0']:>7} rows1={sol['rows1']:>7} "
            f"r0={sol['rms0']:.4e}{extra}  Kz_RMS={rms_kz:.4f}  dKz_RMS={d_part}"
        )
    return {"z_eval": z_eval, "z_grid": z_grid, "solutions": out_sols}


def population_scatter_stats(per_population_kz, per_population_sigma=None):
    """Data-only cross-population scatter, optionally debiased by split-half sigma."""
    arr = np.asarray(per_population_kz, dtype=float)
    nfinite = np.sum(np.isfinite(arr), axis=0)
    scatter = np.full(arr.shape[1], np.nan)
    good = nfinite >= 2
    scatter[good] = np.nanstd(arr[:, good], axis=0, ddof=1)
    excess = np.full(arr.shape[1], np.nan)
    if per_population_sigma is not None:
        sig = np.asarray(per_population_sigma, dtype=float)
        stat_var = np.nanmean(sig ** 2, axis=0)
        ok = good & np.isfinite(stat_var)
        excess[ok] = np.sqrt(np.maximum(0.0, scatter[ok] ** 2 - stat_var[ok]))
    return scatter, excess, nfinite


def split_half_errors(z, v, zedges, S, *, nsplit, nbin, zmax, vmax, scale,
                      max_iter, min_count, vfit, seed):
    """Disjoint split-half estimate of the per-bin K_z statistical error.

    Two independent half-samples give K_z^A, K_z^B; since Var(K_z^A - K_z^B) =
    4 Var(full N), the full-sample sigma is rms(K_z^A - K_z^B)/2.  Unlike the
    resample bootstrap this uses *disjoint* data, so it does not suffer the
    overlap/smoothing variance underestimate -- and the very same K_z^A - K_z^B
    is the data-only overfit detector (it inflates when the fit overfits)."""
    zj = 0.5 * (zedges[:-1] + zedges[1:])
    D = np.full((nsplit, zj.size), np.nan)
    rng = np.random.default_rng(seed + 4242)
    for k in range(nsplit):
        perm = rng.permutation(z.size); h = z.size // 2
        A, B = perm[:h], perm[h:2 * h]
        mA, _ = fit_logdf(z[A], v[A], nbin=nbin, zmax=zmax, vmax=vmax, segments=S,
                          scale=scale, max_iter=max_iter, min_count=min_count, seed=seed + 10 + k)
        mB, _ = fit_logdf(z[B], v[B], nbin=nbin, zmax=zmax, vmax=vmax, segments=S,
                          scale=scale, max_iter=max_iter, min_count=min_count, seed=seed + 20 + k)
        _, kzA = solve_kz(mA, z[A], v[A], zedges, vfit)
        _, kzB = solve_kz(mB, z[B], v[B], zedges, vfit)
        D[k] = kzA - kzB
    return zj, np.sqrt(np.nanmean(D ** 2, axis=0)) / 2.0


# ----------------------------------------------------------------------------
# derivative-gap certificate on the mock (fit error vs interpolation bound)
# ----------------------------------------------------------------------------
def certificate(m, z, v, tracer_sigma=SIGMA):
    """f-weighted fit-error norms, evaluated at (f-sampled) star positions -- the
    relevant measure is the DF itself, not uniform area (empty phase-space corners
    are pure extrapolation and physically irrelevant)."""
    pts = np.column_stack([z, v])
    xt = torch.tensor(pts)
    with torch.no_grad():
        gh = m(xt).reshape(-1).cpu().numpy()
        Gh = m.base_model.grad(xt)[:, 0, :].cpu().numpy()
        Hh = m.base_model.grad_grad(xt)[:, 0, :, :].cpu().numpy()
    tracer_sigma = float(tracer_sigma)
    gt = logf_true(z, v, tracer_sigma=tracer_sigma)
    # true gradient / Hessian of ln f = -(v^2/2 + Phi)/sigma^2
    Gt = np.column_stack([kz_true(z) / tracer_sigma**2, -v / tracer_sigma**2])
    Ht = np.zeros((z.size, 2, 2))
    Ht[:, 0, 0] = dkz_dz_true(z) / tracer_sigma**2                     # d2 ln f/dz2
    Ht[:, 1, 1] = -1.0 / tracer_sigma**2                               # d2 ln f/dv2
    e = gh - gt
    e = e - e.mean()                                # drop unobservable constant
    val = np.sqrt(np.mean(e**2))
    grad = np.sqrt(np.mean(np.sum((Gh - Gt) ** 2, axis=1)))
    hess = np.sqrt(np.mean(np.sum((Hh - Ht) ** 2, axis=(1, 2))))
    return val, grad, hess


def _parse_csv_floats(text):
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _parse_csv_ints(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def population_sigmas_from_args(args):
    if args.pop_sigmas:
        sigmas = _parse_csv_floats(args.pop_sigmas)
    else:
        npop = int(args.npop)
        if npop <= 1:
            sigmas = [SIGMA]
        else:
            sigmas = np.linspace(0.85 * SIGMA, 1.15 * SIGMA, npop).tolist()
    if not sigmas:
        raise ValueError("population hierarchy needs at least one tracer sigma")
    if any(s <= 0.0 for s in sigmas):
        raise ValueError("all tracer population sigmas must be positive")
    return sigmas


def population_nstars_from_args(args, npop):
    if not args.pop_nstars:
        return [int(args.nstars)] * npop
    counts = _parse_csv_ints(args.pop_nstars)
    if len(counts) == 1:
        counts = counts * npop
    if len(counts) != npop:
        raise ValueError("--pop-nstars must be a scalar or match the number of populations")
    if any(n <= 0 for n in counts):
        raise ValueError("all population star counts must be positive")
    return counts


def choose_segments_for_population(z, v, args, seg_grid, seed):
    if args.nosweep:
        return args.segments
    if args.capacity == "cbe":
        return choose_segments_cbe(z, v, seg_grid,
                                   nbin=args.nbin, zmax=args.zmax, vmax=args.vmax,
                                   zfit=args.zfit, nzbin=args.nzbin, scale=args.scale,
                                   max_iter=args.max_iter, min_count=args.min_count,
                                   vfit=args.vfit, seed=seed)
    return choose_segments(z, v, seg_grid,
                           nbin=args.nbin, zmax=args.zmax, vmax=args.vmax,
                           scale=args.scale, max_iter=args.max_iter,
                           min_count=args.min_count, seed=seed)


def run_population_hierarchy(args, rng, tracer_sigmas):
    counts = population_nstars_from_args(args, len(tracer_sigmas))
    seg_grid = [int(s) for s in args.seg_grid.split(",")]
    print(
        f"mock population hierarchy: shared potential sigma={SIGMA}, a={A}; "
        f"tracer sigmas={','.join(f'{s:.3g}' for s in tracer_sigmas)}"
    )
    populations = []
    for p, (tracer_sigma, nstars) in enumerate(zip(tracer_sigmas, counts)):
        label = f"pop{p}:sigma={tracer_sigma:.3g}"
        seed = args.seed + 100 * p
        z, v = sample_stars(nstars, args.zmax, args.vmax, rng,
                            tracer_sigma=tracer_sigma)
        print(f"  {label}: drew {nstars} stars, kept {z.size} within the (z,v) window")
        S = choose_segments_for_population(z, v, args, seg_grid, seed)
        m, chi2 = fit_logdf(z, v, nbin=args.nbin, zmax=args.zmax, vmax=args.vmax,
                            segments=S, scale=args.scale, max_iter=args.max_iter,
                            min_count=args.min_count, seed=seed)
        print(f"  {label}: log-DF fit (S={S}): weighted chi2/dof = {chi2:.3f}")
        populations.append(PopulationFit(label, tracer_sigma, z, v, m, S, chi2))

    zedges = np.linspace(-args.zfit, args.zfit, args.nzbin + 1)
    zj, shared_kz, shared_rows = solve_kz_stack(populations, zedges, args.vfit)
    per_population_kz = []
    for pop in populations:
        _, kz_pop = solve_kz(pop.model, pop.z, pop.v, zedges, args.vfit)
        per_population_kz.append(kz_pop)
    per_population_kz = np.asarray(per_population_kz)

    per_population_sigma = None
    if args.nsplit > 0:
        per_population_sigma = []
        for p, pop in enumerate(populations):
            _, sig = split_half_errors(pop.z, pop.v, zedges, pop.segments,
                                       nsplit=args.nsplit, nbin=args.nbin,
                                       zmax=args.zmax, vmax=args.vmax,
                                       scale=args.scale, max_iter=args.max_iter,
                                       min_count=args.min_count, vfit=args.vfit,
                                       seed=args.seed + 500 + 100 * p)
            per_population_sigma.append(sig)
        per_population_sigma = np.asarray(per_population_sigma)

    pop_scatter, pop_excess, nfinite = population_scatter_stats(
        per_population_kz, per_population_sigma)
    tower = run_population_tower_diagnostics(populations, zedges, args)

    print("  population hierarchy diagnostics:")
    for pop, kz_pop in zip(populations, per_population_kz):
        print(f"    {pop.label:16s} Kz_RMS={_finite_rms(kz_pop - kz_true(zj)):.4f}")
    shared_rms = _finite_rms(shared_kz - kz_true(zj))
    med_scatter = float(np.nanmedian(pop_scatter)) if np.any(np.isfinite(pop_scatter)) else np.nan
    print(f"    {'shared-stack':16s} Kz_RMS={shared_rms:.4f}")
    print(f"    cross-pop scatter median={med_scatter:.4f}")
    finite_ex = pop_excess[np.isfinite(pop_excess)]
    if finite_ex.size:
        # the excess is a *localized* per-bin detector, so report where it fires
        # (max and count), not just the median that hides isolated spikes
        n_fire = int(np.sum(finite_ex > 0.0))
        print(f"    cross-pop excess (after split-half): median={np.median(finite_ex):.4f} "
              f"max={np.max(finite_ex):.4f}  ({n_fire}/{finite_ex.size} bins fire)")
    else:
        print("    cross-pop excess=n/a (enable --nsplit for statistical subtraction)")

    if not args.no_certificate:
        print("  per-pop derivative-gap certificate ratios:")
        for pop in populations:
            ze, ve = sample_stars(40_000, args.zfit, args.vmax, rng,
                                  tracer_sigma=pop.tracer_sigma)
            vc, gc, hc = certificate(pop.model, ze, ve, tracer_sigma=pop.tracer_sigma)
            denom = np.sqrt(vc * hc)
            ratio = gc / denom if denom > 0 else np.nan
            print(f"    {pop.label:16s} val={vc:.2e} grad={gc:.2e} hess={hc:.2e} ratio={ratio:.3f}")

    good = np.isfinite(shared_kz)
    print("  shared per-bin K_z (recovered vs truth | pop_scatter  pop_excess  rows):")
    for j in np.where(good)[0]:
        ex = "n/a" if not np.isfinite(pop_excess[j]) else f"{pop_excess[j]:.3f}"
        print(
            f"    z={zj[j]:+.2f}  {shared_kz[j]:+.3f} vs {kz_true(zj[j]):+.3f}"
            f"   | {pop_scatter[j]:.3f}  {ex:>5s}  {shared_rows[j]:>5}"
        )
    if np.any(good & np.isfinite(pop_scatter)):
        resid = np.abs(shared_kz[good] - kz_true(zj[good]))
        scat = pop_scatter[good]
        ok = np.isfinite(scat)
        if np.any(ok):
            print(f"  POP-SCATTER DIAGNOSTIC: actual shared-force RMS={_finite_rms(resid):.3f}; "
                  f"coverage by raw cross-pop scatter={100*np.mean(resid[ok] <= scat[ok]):.0f}%")

    if not args.no_plot:
        _plot_population_hierarchy(zj, shared_kz, per_population_kz, pop_scatter,
                                   pop_excess, tower, populations, args)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nstars", type=int, default=500_000)
    ap.add_argument("--npop", type=int, default=1,
                    help="number of tracer populations for the shared-K_z hierarchy")
    ap.add_argument("--pop-sigmas", default=None,
                    help="comma-separated tracer velocity dispersions; enables the population hierarchy")
    ap.add_argument("--pop-nstars", default=None,
                    help="scalar or comma-separated star counts per population; defaults to --nstars for each")
    ap.add_argument("--segments", type=int, default=40, help="only used with --nosweep")
    ap.add_argument("--nosweep", action="store_true", help="skip the discrepancy rule; use --segments")
    ap.add_argument("--capacity", choices=["value", "cbe"], default="cbe",
                    help="capacity rule: held-out CBE-residual (derivative-space, default) or value chi2 (discrepancy baseline)")
    ap.add_argument("--seg-grid", default="4,8,12,16,24,32,48",
                    help="comma-separated segment counts for the capacity sweep")
    ap.add_argument("--scale", type=float, default=0.3)
    ap.add_argument("--nbin", type=int, default=48)
    ap.add_argument("--zmax", type=float, default=3.5)
    ap.add_argument("--vmax", type=float, default=4.0)
    ap.add_argument("--zfit", type=float, default=1.0, help="report K_z only in the well-sampled, 1D-valid core")
    ap.add_argument("--vfit", type=float, default=99.0, help="optional |v| cut for the CBE solve (off by default)")
    ap.add_argument("--nzbin", type=int, default=10)
    ap.add_argument("--nboot", type=int, default=12)
    ap.add_argument("--nsplit", type=int, default=8, help="disjoint split-half repeats for the honest error")
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--min-count", type=int, default=8)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--output-dir", default=None, help="directory for figures; default is this example directory")
    ap.add_argument("--no-certificate", action="store_true", help="skip derivative-gap certificate refits")
    ap.add_argument("--no-tower", action="store_true", help="skip smooth coefficient-field K_z hierarchy diagnostics")
    ap.add_argument("--tower-basis", choices=["bspline"], default="bspline")
    ap.add_argument("--tower-basis-dim", type=int, default=8)
    ap.add_argument("--tower-degree", type=int, default=3)
    ap.add_argument("--tower-d1-weight", type=float, default=1.0)
    ap.add_argument("--tower-ridge", type=float, default=1.0e-8)
    ap.add_argument("--tower-grid", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    tracer_sigmas = population_sigmas_from_args(args)
    if len(tracer_sigmas) > 1 or args.pop_sigmas:
        run_population_hierarchy(args, rng, tracer_sigmas)
        return

    print(f"mock isothermal slab: sigma={SIGMA}, a={A}; drawing {args.nstars} stars")
    z, v = sample_stars(args.nstars, args.zmax, args.vmax, rng)
    print(f"  kept {z.size} stars within the (z,v) window")

    seg_grid = [int(s) for s in args.seg_grid.split(",")]
    if args.nosweep:
        S = args.segments
    elif args.capacity == "cbe":
        S = choose_segments_cbe(z, v, seg_grid,
                                nbin=args.nbin, zmax=args.zmax, vmax=args.vmax, zfit=args.zfit,
                                nzbin=args.nzbin, scale=args.scale, max_iter=args.max_iter,
                                min_count=args.min_count, vfit=args.vfit, seed=args.seed)
    else:
        S = choose_segments(z, v, seg_grid,
                            nbin=args.nbin, zmax=args.zmax, vmax=args.vmax, scale=args.scale,
                            max_iter=args.max_iter, min_count=args.min_count, seed=args.seed)
    m, chi2 = fit_logdf(z, v, nbin=args.nbin, zmax=args.zmax, vmax=args.vmax,
                        segments=S, scale=args.scale,
                        max_iter=args.max_iter, min_count=args.min_count, seed=args.seed)
    print(f"  log-DF fit (S={S}): weighted chi2/dof = {chi2:.3f}")

    zedges = np.linspace(-args.zfit, args.zfit, args.nzbin + 1)
    zj, kz = solve_kz(m, z, v, zedges, args.vfit)
    tower = run_tower_diagnostics(m, z, v, zedges, args)

    # bootstrap (refit each resample -> honest covariance incl. fit uncertainty)
    if args.nboot > 0:
        boot = np.full((args.nboot, zj.size), np.nan)
        for b in range(args.nboot):
            sel = rng.integers(0, z.size, z.size)
            mb, _ = fit_logdf(z[sel], v[sel], nbin=args.nbin, zmax=args.zmax, vmax=args.vmax,
                              segments=S, scale=args.scale,
                              max_iter=args.max_iter, min_count=args.min_count, seed=args.seed + 1 + b)
            _, kzb = solve_kz(mb, z[sel], v[sel], zedges, args.vfit)
            boot[b] = kzb
        kz_sd = np.nanstd(boot, axis=0)
    else:
        kz_sd = np.full(zj.size, np.nan)

    # disjoint split-half: the honest *statistical* sigma (no bootstrap overlap
    # underestimate) and the data-only overfit detector in one statistic
    if args.nsplit > 0:
        _, sig_split = split_half_errors(z, v, zedges, S, nsplit=args.nsplit, nbin=args.nbin,
                                         zmax=args.zmax, vmax=args.vmax, scale=args.scale,
                                         max_iter=args.max_iter, min_count=args.min_count,
                                         vfit=args.vfit, seed=args.seed)
    else:
        sig_split = np.full(zj.size, np.nan)
    # mock-only certificate: derivative-gap ratio; real data cannot form the bound
    # (it needs |e|_H2 = the true curvature), so the systematic must be mock-calibrated
    if args.no_certificate:
        vc = gc = hc = np.nan
    else:
        vc, gc, hc = certificate(m, *sample_stars(40_000, args.zfit, args.vmax, rng))

    good_kz = np.isfinite(kz)
    good = good_kz & np.isfinite(sig_split)
    print("  per-bin K_z (recovered vs truth | boot_sig  split_sig):")
    for j in np.where(good_kz)[0]:
        print(f"    z={zj[j]:+.2f}  {kz[j]:+.3f} vs {kz_true(zj[j]):+.3f}   | {kz_sd[j]:.3f}  {sig_split[j]:.3f}")
    if np.any(good):
        resid = np.abs(kz[good] - kz_true(zj[good]))
        rms = np.sqrt(np.mean(resid ** 2)); stat = float(np.median(sig_split[good]))
        syst = np.sqrt(max(0.0, rms ** 2 - stat ** 2))
        print(f"  ERROR BUDGET:  RMS {rms:.3f}  =  statistical {stat:.3f} (+) systematic {syst:.3f}")
        print(f"    statistical (split-half, data-only; ~= bootstrap): coverage @1sigma"
              f" {100*np.mean(resid<=sig_split[good]):.0f}%")
        print("    systematic:  coherent model-class derivative bias in the structured bins --")
        print("      invisible to ALL resampling (bias, not variance); certificate-validated on")
        if np.isfinite(gc) and np.isfinite(vc) and np.isfinite(hc):
            print(f"      this mock (grad-gap ratio {gc/np.sqrt(vc*hc):.2f}) but that bound needs the")
        else:
            print("      this mock when the derivative-gap certificate is enabled, but that bound needs the")
        print("      truth, so on real data it is calibrated on matched mocks.  This is the crux.")
    else:
        syst = 0.0
        print("  ERROR BUDGET: skipped because split-half errors are disabled or unavailable")

    # certificate sweep over sample size, evaluated on a fixed f-sampled eval set
    cert = []
    if not args.no_certificate:
        ze, ve = sample_stars(50_000, args.zfit, args.vmax, rng)
        print("  certificate sweep (value_err, grad_err, hess_err, bound, ratio):")
        for nn in [25_000, 50_000, 100_000, 200_000, 400_000]:
            if nn > z.size:
                break
            mc, _ = fit_logdf(z[:nn], v[:nn], nbin=args.nbin, zmax=args.zmax, vmax=args.vmax,
                              segments=S, scale=args.scale,
                              max_iter=args.max_iter, min_count=args.min_count, seed=args.seed)
            val, grad, hess = certificate(mc, ze, ve)
            bound = np.sqrt(val * hess)
            cert.append((nn, val, grad, hess, bound, grad / bound))
            print(f"    N={nn:>7}  val={val:.2e}  grad={grad:.2e}  hess={hess:.2e}"
                  f"  bound={bound:.2e}  ratio={grad/bound:.3f}")

    if not args.no_plot:
        _plots(zj, kz, sig_split, syst, cert, args)
        if tower is not None:
            _plot_tower(zj, kz, tower, args)
            _plot_kz_merged(zj, kz, sig_split, syst, tower, args)


def _plots(zj, kz, sig_stat, syst, cert, args):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"  (matplotlib unavailable: {exc}; skipping figures)")
        return
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.output_dir or here
    os.makedirs(out_dir, exist_ok=True)

    zg = np.linspace(-args.zmax, args.zmax, 200)
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot(zg, kz_true(zg), "k-", lw=2, label=r"truth  $-\,(2\sigma^2/a)\tanh(z/a)$")
    good = np.isfinite(kz) & np.isfinite(sig_stat)
    tot = np.sqrt(sig_stat[good] ** 2 + syst ** 2)                 # (+) mock-calibrated systematic
    ax.errorbar(zj[good], kz[good], yerr=tot, fmt="none", ecolor="C3", alpha=0.30, capsize=4,
                label=rf"$(+)$ mock-calibrated systematic {syst:.02f}")
    ax.errorbar(zj[good], kz[good], yerr=sig_stat[good], fmt="o", ms=4, capsize=2,
                color="C3", label="CBE + certified gradients (statistical)")
    ax.set_xlabel(r"$z\ /\ a$"); ax.set_ylabel(r"$K_z(z)\ /\ (\sigma^2/a)$")
    ax.set_title("Statistical vertical acceleration (mock isothermal slab)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "kz_recovery.png"), dpi=140)
    ax.set_title(""); fig.tight_layout()                           # untitled vector copy for the paper
    fig.savefig(os.path.join(out_dir, "kz_recovery.pdf"))
    print(f"  wrote {os.path.join(out_dir, 'kz_recovery.png')} (+ .pdf)")

    if cert:
        c = np.array(cert)
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        ax.loglog(c[:, 4], c[:, 2], "o-", color="C0",
                  label=r"actual $\|\nabla e\|$")
        lo, hi = c[:, 4].min(), c[:, 4].max()
        ax.loglog([lo, hi], [lo, hi], "k--", lw=1, label="bound = actual")
        ax.set_xlabel(r"interpolation bound  $\sqrt{\|e\|\,|e|_{H^2}}$")
        ax.set_ylabel(r"gradient error  $\|\nabla e\|$")
        ax.set_title(r'derivative-gap certificate: "the error bar knew"')
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "certificate.png"), dpi=140)
        ax.set_title(""); fig.tight_layout()                       # untitled vector copy for the paper
        fig.savefig(os.path.join(out_dir, "certificate.pdf"))
        print(f"  wrote {os.path.join(out_dir, 'certificate.png')} (+ .pdf)")


# Display names for the figure legends; diagnostics and the README keep the
# compact row-set codes (smooth-r0 = CBE rows only, smooth-r0+d1 = with the
# z-differentiated CBE rows appended).
LEGEND_LABELS = {
    "smooth-r0": "CBE rows only",
    "smooth-r0+d1": "CBE + differentiated rows",
    "shared-smooth-r0": "shared force, CBE rows only",
    "shared-r0+d1": "shared force, CBE + differentiated rows",
}


def _legend_label(sol):
    return LEGEND_LABELS.get(sol["label"], sol["label"])


def _pop_legend_label(label):
    # "pop0:sigma=0.7" -> "tracer 1 ($\sigma_p$=0.7)"
    if label.startswith("pop") and ":sigma=" in label:
        idx, s = label[3:].split(":sigma=")
        return rf"tracer {int(idx) + 1} ($\sigma_p={s}$)"
    return label


def _plot_tower(zj, kz, tower, args):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"  (matplotlib unavailable: {exc}; skipping tower figure)")
        return
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.output_dir or here
    os.makedirs(out_dir, exist_ok=True)

    zg = tower["z_grid"]
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(5.4, 6.4), sharex=True)
    ax0.plot(zg, kz_true(zg), "k-", lw=2, label="truth")
    good = np.isfinite(kz)
    ax0.plot(zj[good], kz[good], "o", ms=4, color="C3", label="binned GLS")
    for sol in tower["solutions"]:
        if sol["basis"].kind == "bins":
            continue
        y = eval_kz_solution(sol, zg, derivative=0)
        # r0 and r0+d1 nearly coincide; draw r0+d1 as a thin solid underneath and
        # r0 as a thicker dashed line firmly on top, so the blue dashes read over
        # the orange, which shows through the gaps
        if sol["include_d1"]:
            ax0.plot(zg, y, color="C1", ls="-", lw=2.0, zorder=3, label=_legend_label(sol))
        else:
            ax0.plot(zg, y, color="C0", lw=3.6, dashes=(2.5, 2), zorder=10, label=_legend_label(sol))
    ax0.set_ylabel(r"$K_z(z)\ /\ (\sigma^2/a)$")
    ax0.legend(fontsize=8)

    ax1.plot(zg, dkz_dz_true(zg), "k-", lw=2, label="truth")
    for sol in tower["solutions"]:
        if sol["basis"].kind == "bins":
            continue
        y = eval_kz_solution(sol, zg, derivative=1)
        if sol["include_d1"]:
            ax1.plot(zg, y, color="C1", ls="-", lw=2.0, zorder=3, label=_legend_label(sol))
        else:
            ax1.plot(zg, y, color="C0", lw=3.6, dashes=(2.5, 2), zorder=10, label=_legend_label(sol))
    ax1.set_xlabel(r"$z\ /\ a$")
    ax1.set_ylabel(r"$dK_z/dz\ /\ (\sigma^2/a^2)$")
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "kz_tower.png"), dpi=140)
    fig.savefig(os.path.join(out_dir, "kz_tower.pdf"))
    print(f"  wrote {os.path.join(out_dir, 'kz_tower.png')} (+ .pdf)")


def _plot_kz_merged(zj, kz, sig_stat, syst, tower, args):
    """Single-row merged figure: (a) binned recovery, (b) smooth coefficient-field
    K_z, (c) its analytic derivative dK_z/dz.  All panels share one axes box shape."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"  (matplotlib unavailable: {exc}; skipping merged kz figure)")
        return
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.output_dir or here
    os.makedirs(out_dir, exist_ok=True)

    zg_full = np.linspace(-args.zmax, args.zmax, 200)
    zg = tower["z_grid"]
    good = np.isfinite(kz) & np.isfinite(sig_stat)
    np.savez(os.path.join(out_dir, "kz_merged_plotdata.npz"),
             zj=zj, kz=kz, sig_stat=sig_stat, syst=syst, z_grid=zg,
             **{f"sol{i}_{'d1' if sol['include_d1'] else 'r0'}_deriv{d}":
                eval_kz_solution(sol, zg, derivative=d)
                for i, sol in enumerate(tower["solutions"])
                if sol["basis"].kind != "bins" for d in (0, 1)})

    fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(10.8, 3.6))

    # (a) binned GLS recovery with statistical + mock-calibrated systematic errors
    axa.plot(zg_full, kz_true(zg_full), "k-", lw=2,
             label=r"truth  $-\,(2\sigma^2/a)\tanh(z/a)$")
    tot = np.sqrt(sig_stat[good] ** 2 + syst ** 2)
    axa.errorbar(zj[good], kz[good], yerr=tot, fmt="none", ecolor="C3", alpha=0.30,
                 capsize=4, label=rf"$(+)$ mock-calibrated systematic {syst:.02f}")
    axa.errorbar(zj[good], kz[good], yerr=sig_stat[good], fmt="o", ms=4, capsize=2,
                 color="C3", label="CBE + certified gradients (statistical)")
    axa.set_xlabel(r"$z\ /\ a$")
    axa.set_ylabel(r"$K_z(z)\ /\ (\sigma^2/a)$")
    axa.legend(fontsize=8)

    # (b) smooth coefficient-field K_z; (c) its analytic derivative
    axb.plot(zg, kz_true(zg), "k-", lw=2, label="truth")
    axb.plot(zj[np.isfinite(kz)], kz[np.isfinite(kz)], "o", ms=4, color="C3",
             label="binned GLS")
    axc.plot(zg, dkz_dz_true(zg), "k-", lw=2, label="truth")
    for sol in tower["solutions"]:
        if sol["basis"].kind == "bins":
            continue
        style = (dict(color="C1", ls="-", lw=2.0, zorder=3) if sol["include_d1"]
                 else dict(color="C0", lw=3.6, dashes=(2.5, 2), zorder=10))
        axb.plot(zg, eval_kz_solution(sol, zg, derivative=0), label=_legend_label(sol), **style)
        axc.plot(zg, eval_kz_solution(sol, zg, derivative=1), label=_legend_label(sol), **style)
    axb.set_xlabel(r"$z\ /\ a$")
    axb.set_ylabel(r"$K_z(z)\ /\ (\sigma^2/a)$")
    axb.legend(fontsize=8)
    axc.set_xlabel(r"$z\ /\ a$")
    axc.set_ylabel(r"$dK_z/dz\ /\ (\sigma^2/a^2)$")
    axc.legend(fontsize=8)
    axc.set_xlim(axb.get_xlim())

    fig.tight_layout()
    fig.subplots_adjust(top=0.90)
    for ax, tag in ((axa, "(a)"), (axb, "(b)"), (axc, "(c)")):
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, va="bottom", ha="left",
                fontsize=11)
    fig.savefig(os.path.join(out_dir, "kz_recovery_tower.png"), dpi=140)
    fig.savefig(os.path.join(out_dir, "kz_recovery_tower.pdf"))
    print(f"  wrote {os.path.join(out_dir, 'kz_recovery_tower.png')} (+ .pdf)")


def _plot_population_hierarchy(zj, shared_kz, per_population_kz, pop_scatter,
                               pop_excess, tower, populations, args):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"  (matplotlib unavailable: {exc}; skipping population figure)")
        return
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.output_dir or here
    os.makedirs(out_dir, exist_ok=True)

    zg = np.linspace(-args.zfit, args.zfit, int(args.tower_grid))
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(5.6, 6.4), sharex=True)
    ax0.plot(zg, kz_true(zg), "k-", lw=2, label="truth")
    for pop, kz_pop in zip(populations, per_population_kz):
        good = np.isfinite(kz_pop)
        ax0.plot(zj[good], kz_pop[good], "o", ms=3, alpha=0.45,
                 label=_pop_legend_label(pop.label))
    good_shared = np.isfinite(shared_kz)
    ax0.errorbar(zj[good_shared], shared_kz[good_shared],
                 yerr=pop_scatter[good_shared], fmt="s", ms=4, capsize=2,
                 color="C3", label=r"shared stack $\pm$ population scatter")
    if tower is not None:
        for sol in tower["solutions"]:
            if sol["basis"].kind == "bins":
                continue
            y = eval_kz_solution(sol, zg, derivative=0)
            ls = "--" if not sol["include_d1"] else "-"
            ax0.plot(zg, y, ls=ls, lw=1.6, label=_legend_label(sol))
    ax0.set_ylabel(r"$K_z(z)\ /\ (\sigma^2/a)$")
    ax0.legend(fontsize=7)

    actual = np.abs(shared_kz - kz_true(zj))
    ax1.plot(zj, actual, "s-", color="C3", ms=4,
             label="actual shared-force error")
    ax1.plot(zj, pop_scatter, "o-", color="C0", ms=4,
             label="raw cross-population scatter")
    if np.any(np.isfinite(pop_excess)):
        ax1.plot(zj, pop_excess, "^-", color="C2", ms=4,
                 label="excess after split-half subtraction")
    ax1.set_xlabel(r"$z\ /\ a$")
    ax1.set_ylabel(r"diagnostic amplitude")
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "kz_population.png"), dpi=140)
    fig.savefig(os.path.join(out_dir, "kz_population.pdf"))
    print(f"  wrote {os.path.join(out_dir, 'kz_population.png')} (+ .pdf)")


if __name__ == "__main__":
    main()
