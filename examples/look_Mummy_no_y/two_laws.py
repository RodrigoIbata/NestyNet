# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Two laws, one gauge: codimension-2 discovery from a raw table.

Four columns (a, T, v, m), no y.  Two laws are planted: Kepler III
(3 ln a - 2 ln T = 0) and the circular-velocity identity v = 2 pi a / T
(ln a - ln T - ln v = -ln 2pi).  The noise-normalized scatter spectrum
saturates twice: the table has a two-dimensional constraint subspace.

The new lesson is a gauge.  With codimension >= 2 the constraint SUBSPACE is
physical but any particular pair of constraints spanning it is not: every
integer combination of laws is again a law, so the integer solutions form a
rank-2 lattice, and the eigenbasis of the scan is an arbitrary GL(2) mixture.
The machine therefore reports the lattice and fixes the basis gauge by
sparsity (fewest nonzero exponents, then smallest |.|_1), which recovers the
two laws a physicist would write down.  The constants are discovered along
with the laws, snap to named values (0 and -ln 2pi), and their joint GLS
posterior is pushed, sister-style, to a derived deliverable: the period and
velocity of a planet at Jupiter's semi-major axis.
"""

import itertools

import numpy as np
import torch

from nestynet.default_setup import dtype, initialize_environment

SEED = 31
N_ROWS = 48
COLUMNS = ("a", "T", "v", "m")
SNAP_MAX_ENTRY = 4
LN2PI = float(np.log(2.0 * np.pi))

initialize_environment(seed=SEED)


def make_table(rng):
    """Planet table with a, T in AU/yr, v = 2 pi a / T in AU/yr, mass spectator."""
    la = rng.uniform(np.log(0.3), np.log(30.0), N_ROWS)
    lt = 1.5 * la
    lv = LN2PI + la - lt
    lm = 0.5 * la + 0.6 * rng.standard_normal(N_ROWS)
    truth = np.stack([la, lt, lv, lm], axis=1)

    s_a = rng.uniform(0.01, 0.05, N_ROWS)
    s_t = 0.02 + 0.25 * (la - la.min()) / (la.max() - la.min())
    s_v = rng.uniform(0.02, 0.08, N_ROWS)
    s_m = rng.uniform(0.05, 0.20, N_ROWS)
    rho = rng.uniform(0.1, 0.8, N_ROWS)

    covs = np.zeros((N_ROWS, 4, 4))
    covs[:, 0, 0] = s_a**2
    covs[:, 1, 1] = s_t**2
    covs[:, 2, 2] = s_v**2
    covs[:, 3, 3] = s_m**2
    covs[:, 0, 1] = covs[:, 1, 0] = rho * s_a * s_t

    chol = np.linalg.cholesky(covs)
    noise = np.einsum("nij,nj->ni", chol, rng.standard_normal((N_ROWS, 4)))
    return np.exp(truth + noise), covs


def gls_law(v, Z, C):
    """Profiled chi-square of the single fixed law v.z = mu (Schur form)."""
    s2 = torch.einsum("i,nij,j->n", v, C, v)
    y = Z @ v
    mu = (y / s2).sum() / (1.0 / s2).sum()
    q = float((((y - mu) ** 2) / s2).sum())
    sd = float(torch.sqrt(1.0 / (1.0 / s2).sum()))
    return q, float(mu), sd


def law_string(v, rhs):
    """Pretty-print an integer law as a product identity."""
    num = [f"{COLUMNS[j]}" + (f"^{e}" if e > 1 else "") for j, e in enumerate(v) if e > 0]
    den = [f"{COLUMNS[j]}" + (f"^{-e}" if e < -1 else "") for j, e in enumerate(v) if e < 0]
    lhs = " ".join(num) if num else "1"
    if den:
        lhs += " / (" + " ".join(den) + ")"
    return f"{lhs} = {rhs:.4f}"


def integer_candidates(dim, max_entry):
    seen = set()
    for v in itertools.product(range(-max_entry, max_entry + 1), repeat=dim):
        if all(x == 0 for x in v):
            continue
        g = np.gcd.reduce(np.abs(v))
        v = tuple(int(x) for x in (np.array(v) // g))
        first = next(x for x in v if x != 0)
        if first < 0:
            v = tuple(-x for x in v)
        seen.add(v)
    return sorted(seen)


def main():
    rng = np.random.default_rng(SEED)
    values, log_covs = make_table(rng)
    Z = torch.log(torch.tensor(values, dtype=dtype))
    C = torch.tensor(log_covs, dtype=dtype)
    n = Z.shape[0]
    print(f"table handed over: {n} rows x 4 columns {COLUMNS}, "
          "full per-row covariances; no y designated\n")

    # Rung-0 scan: noise-normalized scatter spectrum in the log chart.
    S = torch.cov(Z.T)
    Cbar = C.mean(dim=0)
    lam_c, V_c = torch.linalg.eigh(Cbar)
    W_isqrt = V_c @ torch.diag(lam_c.rsqrt()) @ V_c.T
    lam, V = torch.linalg.eigh(W_isqrt @ S @ W_isqrt)
    spec = ", ".join(f"{s:.1f}" for s in lam.tolist())
    n_sat = int((lam < 3.0).sum())
    print(f"noise-normalized scatter spectrum: [{spec}]")
    print(f"{n_sat} directions saturate at the noise level: "
          f"a codimension-{n_sat} constraint subspace exists")
    assert n_sat == 2

    # The gauge on display: the scan's eigenbasis mixes the two laws freely.
    raw_basis = (W_isqrt @ V[:, :2]).T
    raw_basis = raw_basis / torch.linalg.norm(raw_basis, dim=1, keepdim=True)
    print("scan eigenbasis of the constraint subspace (an arbitrary GL(2) mixture):")
    for row in raw_basis:
        print("  [" + ", ".join(f"{x:+.3f}" for x in row.tolist()) + "]")
    print("the subspace is physical; this basis is gauge\n")

    # Lattice scan: every primitive integer vector is tested as a law on its own.
    dof1 = n - 1
    gate = 1.0 + 3.0 * np.sqrt(2.0 / dof1)
    passers = []
    for v in integer_candidates(4, SNAP_MAX_ENTRY):
        vt = torch.tensor(v, dtype=dtype)
        q, mu, sd = gls_law(vt, Z, C)
        if q / dof1 < gate:
            passers.append((v, q / dof1, mu, sd))
    print(f"integer laws passing the chi^2 gate (chi^2/dof < {gate:.2f}): {len(passers)}")
    for v, qd, mu, sd in sorted(passers, key=lambda t: (np.count_nonzero(t[0]), np.abs(t[0]).sum())):
        print(f"  {str(v):>18s}   chi^2/dof = {qd:.2f}   constant = {mu:+.4f} +/- {sd:.4f}")
    print("the passers form a rank-2 lattice: integer combinations of laws are laws")
    assert all(v[3] == 0 for v, *_ in passers)
    print("every passing law has exponent 0 on m: the mass column is a certified spectator")

    # Fix the basis gauge by sparsity: fewest nonzeros, then smallest |.|_1.
    basis = []
    for v, qd, mu, sd in sorted(passers, key=lambda t: (np.count_nonzero(t[0]), np.abs(t[0]).sum())):
        cand = basis + [v]
        if np.linalg.matrix_rank(np.array(cand, dtype=float)) == len(cand):
            basis.append(v)
        if len(basis) == 2:
            break
    v1, v2 = basis
    print(f"sparsity-fixed generators: {v1} and {v2}")
    textbook = [(3, -2, 0, 0), (1, -1, -1, 0)]
    in_lattice = [v for v in textbook if any(p[0] == v for p in passers)]
    print(f"the textbook pair {textbook[0]} and {textbook[1]} also passes "
          f"({len(in_lattice)}/2 in the list above): choosing it is one more gauge choice\n")

    # Joint refit of the two constants with the full 2x2 GLS covariance.
    Vmat = torch.tensor(np.array(basis, dtype=float), dtype=dtype)
    d = Z @ Vmat.T  # (n, 2)
    S_i = torch.einsum("ki,nij,lj->nkl", Vmat, C, Vmat)
    S_inv = torch.linalg.inv(S_i)
    A = S_inv.sum(dim=0)
    b = torch.einsum("nkl,nl->k", S_inv, d)
    cov_mu = torch.linalg.inv(A)
    mu = cov_mu @ b
    resid = d - mu
    chi2 = float(torch.einsum("nk,nkl,nl->", resid, S_inv, resid))
    dof2 = 2 * n - 2
    print(f"joint refit of both laws: chi^2/dof = {chi2 / dof2:.2f}")
    corr = float(cov_mu[0, 1] / torch.sqrt(cov_mu[0, 0] * cov_mu[1, 1]))
    print(f"constants: c1 = {mu[0]:+.4f} +/- {float(torch.sqrt(cov_mu[0, 0])):.4f}, "
          f"c2 = {mu[1]:+.4f} +/- {float(torch.sqrt(cov_mu[1, 1])):.4f} "
          f"(correlation {corr:+.2f})")

    # Constants snap to named values too.
    names = {0.0: "0"}
    for k in (1, 2, 3):
        label = {1: "ln 2pi", 2: "2 ln 2pi = ln 4pi^2", 3: "3 ln 2pi"}[k]
        names[k * LN2PI] = label
        names[-k * LN2PI] = "-" + label
    for k, (vk, ck) in enumerate(zip(basis, mu.tolist())):
        sd = float(torch.sqrt(cov_mu[k, k]))
        hits = [name for val, name in names.items() if abs(ck - val) < 3 * sd]
        tag = hits[0] if hits else "nothing named"
        print(f"  law {vk}: {law_string(vk, np.exp(ck))}, constant snaps to {tag}")
    print()

    # Sister on the symmetric fit: push the joint posterior of the constants
    # to a derived deliverable, solving the discovered laws for (ln T, ln v)
    # at a given semi-major axis.  Generic in the chosen basis: whichever
    # generators the sparsity gauge picked, the subspace they span is the same.
    a_jup = 5.2038
    M = Vmat[:, 1:3]  # coefficients of (ln T, ln v) in the two laws
    assert abs(float(torch.linalg.det(M))) > 1e-12
    gen = torch.Generator().manual_seed(SEED + 1)
    L = torch.linalg.cholesky(cov_mu)
    draws = mu + (torch.randn(4000, 2, generator=gen, dtype=dtype) @ L.T)
    rhs = draws - Vmat[:, 0] * np.log(a_jup)  # (4000, 2); m-exponents are zero
    sol = torch.linalg.solve(M, rhs.T).T  # (4000, 2) = (ln T, ln v) draws
    lt_d, lv_d = sol[:, 0], sol[:, 1]
    t_true = a_jup**1.5
    v_true = 2.0 * np.pi * a_jup / t_true
    print(f"pushforward to a = {a_jup} AU (Jupiter), from the same 4000 draws:")
    for name, s, truth in (("period T [yr]", torch.exp(lt_d), t_true),
                           ("velocity v [AU/yr]", torch.exp(lv_d), v_true)):
        med, lo, hi = np.percentile(s.numpy(), [50, 16, 84])
        covered = "yes" if lo <= truth <= hi else "NO"
        print(f"  {name:18s} = {med:.4f}  CI68 [{lo:.4f}, {hi:.4f}]  "
              f"truth {truth:.4f}  covers: {covered}")


if __name__ == "__main__":
    main()
