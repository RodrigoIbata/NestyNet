# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

from nestynet.optimizer.predictive_lm.spla import _BalancingPrecond
from nestynet.optimizer.predictive_lm.spla_math import compute_overlap_diagnostics


def _directional_defect(A: torch.Tensor, M: torch.Tensor, b: torch.Tensor) -> float:
    Minv_b = torch.linalg.solve(M, b)
    r = b - A @ Minv_b
    Minv_r = torch.linalg.solve(M, r)
    num = torch.vdot(r, Minv_r).real.clamp_min(0.0)
    den = torch.vdot(b, Minv_b).real.clamp_min(torch.finfo(A.dtype).tiny)
    return float(torch.sqrt(num / den).item())


def test_referee_two_column_counterexample_and_damping_scaling():
    dtype = torch.float64
    d1 = torch.tensor(1.0, dtype=dtype)
    for eps in (1.0, 1e-3, 1e-8):
        J = torch.tensor([[d1, eps]], dtype=dtype)
        blocks = [(0, 1), (1, 2)]
        diag = torch.tensor([d1 * d1, eps * eps], dtype=dtype)

        diag0 = compute_overlap_diagnostics(J, blocks, lam=0.0)
        assert diag0.certified is True
        assert diag0.rho_lev == pytest.approx(1.0, abs=1e-10)
        assert diag0.rho_coherence == pytest.approx(1.0, abs=1e-10)
        assert diag0.defect_exact == pytest.approx(1.0, abs=1e-10)

        rho_gate = float(((d1.abs() + eps) ** 2 / (d1 * d1 + eps * eps)) - 1.0)
        if eps < 1e-2:
            assert rho_gate < 0.01
            assert rho_gate != pytest.approx(diag0.rho_lev)

        lam = 3.0
        damped = compute_overlap_diagnostics(J, blocks, damping_diag=diag, lam=lam)
        assert damped.certified is True
        assert damped.rho_lev == pytest.approx(1.0 / (1.0 + lam), abs=1e-10)
        assert damped.rho_coherence == pytest.approx(1.0 / (1.0 + lam), abs=1e-10)
        assert damped.defect_exact == pytest.approx(1.0 / (1.0 + lam), abs=1e-10)


def test_random_block_jacobian_inequality_chain_dense_reference():
    dtype = torch.float64
    gen = torch.Generator().manual_seed(20260621)
    J = torch.randn(13, 7, dtype=dtype, generator=gen)
    weights = torch.linspace(0.4, 1.7, 13, dtype=dtype).sqrt().view(-1, 1)
    J = weights * J
    damping = torch.linspace(0.8, 2.0, 7, dtype=dtype)
    blocks = [(0, 2), (2, 5), (5, 7)]

    diag = compute_overlap_diagnostics(J, blocks, damping_diag=damping, lam=0.35)

    assert diag.certified is True
    assert diag.defect_exact <= diag.rho_coherence + 1e-10
    assert diag.rho_coherence <= diag.rho_gamma + 1e-10
    assert diag.rho_gamma <= diag.rho_lev + 1e-10
    assert diag.gamma_lev is not None
    assert diag.coherence is not None
    assert torch.diag(diag.gamma_lev).abs().max().item() == pytest.approx(0.0, abs=1e-14)
    assert torch.diag(diag.coherence).abs().max().item() == pytest.approx(0.0, abs=1e-14)


def test_damping_only_certificate_is_conservative():
    dtype = torch.float64
    gen = torch.Generator().manual_seed(17)
    J = torch.randn(9, 5, dtype=dtype, generator=gen)
    damping = 0.25 + torch.rand(5, dtype=dtype, generator=gen)
    blocks = [(0, 2), (2, 5)]

    full = compute_overlap_diagnostics(J, blocks, damping_diag=damping, lam=0.8)
    damping_only = compute_overlap_diagnostics(
        J,
        blocks,
        damping_diag=damping,
        lam=0.8,
        certificate_kind="damping_only",
        compute_exact=False,
        compute_coherence=False,
    )

    assert full.certified is True
    assert damping_only.certified is True
    assert damping_only.certificate_kind == "damping_only"
    assert damping_only.rho_lev >= full.rho_lev


def test_certificate_fails_closed_for_singular_block():
    J = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    diag = compute_overlap_diagnostics(J, [(0, 1), (1, 2)])

    assert diag.certified is False
    assert diag.certificate_kind == "none"
    assert "not SPD" in str(diag.unavailable_reason)


def test_certificate_fails_closed_for_invalid_mode():
    J = torch.eye(2, dtype=torch.float64)
    diag = compute_overlap_diagnostics(J, [(0, 1), (1, 2)], certificate_kind="banana")

    assert diag.certified is False
    assert diag.certificate_kind == "none"
    assert diag.unavailable_reason == "unsupported_certificate_kind:banana"


def test_certificate_auto_maps_to_damping_only():
    J = torch.eye(2, dtype=torch.float64)
    diag = compute_overlap_diagnostics(
        J,
        [(0, 1), (1, 2)],
        damping_diag=torch.ones(2, dtype=torch.float64),
        lam=0.5,
        certificate_kind="auto",
    )

    assert diag.certified is True
    assert diag.certificate_kind == "damping_only"
    assert diag.defect_exact is None


def test_damping_only_leaves_exact_coherence_unset():
    J = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    diag = compute_overlap_diagnostics(
        J,
        [(0, 1), (1, 2)],
        damping_diag=torch.ones(2, dtype=torch.float64),
        lam=1.0,
        certificate_kind="damping_only",
        compute_coherence=True,
    )

    assert diag.certified is True
    assert diag.rho_coherence is None
    assert diag.coherence is None


def test_gamma_graph_streaming_matches_full_batch():
    dtype = torch.float64
    gen = torch.Generator().manual_seed(20260622)
    J = torch.randn(11, 6, dtype=dtype, generator=gen)
    damping = torch.linspace(0.5, 1.5, 6, dtype=dtype)
    blocks = [(0, 2), (2, 4), (4, 6)]

    full = compute_overlap_diagnostics(J, blocks, damping_diag=damping, lam=0.2)
    streamed = compute_overlap_diagnostics(
        J,
        blocks,
        damping_diag=damping,
        lam=0.2,
        row_batch_size=3,
    )

    assert streamed.certified is True
    assert streamed.rho_lev == pytest.approx(full.rho_lev, rel=1e-12, abs=1e-12)
    assert streamed.rho_gamma == pytest.approx(full.rho_gamma, rel=1e-12, abs=1e-12)
    torch.testing.assert_close(streamed.gamma_lev, full.gamma_lev, rtol=1e-12, atol=1e-12)


def test_directional_defect_is_not_global_certificate():
    dtype = torch.float64
    A = torch.diag(torch.tensor([100.0, 1.0, 0.5], dtype=dtype))
    M = torch.eye(3, dtype=dtype)
    b_benign = torch.tensor([0.0, 1.0, 0.0], dtype=dtype)
    b_bad = torch.tensor([1.0, 0.0, 0.0], dtype=dtype)

    defect = torch.linalg.matrix_norm(A - M, ord=2).item()
    eta_benign = _directional_defect(A, M, b_benign)
    eta_bad = _directional_defect(A, M, b_bad)

    assert eta_benign == pytest.approx(0.0, abs=1e-14)
    assert eta_bad <= defect + 1e-12
    assert defect > 10.0


def test_balancing_preconditioner_identities_and_pcg():
    dtype = torch.float64
    gen = torch.Generator().manual_seed(89)
    n, r = 12, 3
    R = torch.randn(n, n, dtype=dtype, generator=gen)
    A = R.T @ R + 0.5 * torch.eye(n, dtype=dtype)
    Mdiag = torch.linspace(0.7, 1.9, n, dtype=dtype)
    Minv = lambda X: (1.0 / Mdiag).view(-1, 1) * X if X.dim() == 2 else (1.0 / Mdiag) * X
    Z, _ = torch.linalg.qr(torch.randn(n, r, dtype=dtype, generator=gen), mode="reduced")
    AZ = A @ Z
    Ac = Z.T @ AZ
    L = torch.linalg.cholesky(0.5 * (Ac + Ac.T))
    pre = _BalancingPrecond(Minv, Z, AZ, L)

    I = torch.eye(n, dtype=dtype)
    Pbal = pre(I)
    torch.testing.assert_close(Pbal, Pbal.T, rtol=1e-10, atol=1e-11)
    assert torch.linalg.eigvalsh(Pbal).min().item() > 0.0
    torch.testing.assert_close(Pbal @ A @ Z, Z, rtol=1e-9, atol=1e-10)

    eigs = torch.linalg.eigvals(Pbal @ A)
    assert (torch.abs(eigs.real - 1.0) < 1e-8).sum().item() >= r

    b = torch.randn(n, dtype=dtype, generator=gen)
    x = torch.zeros_like(b)
    rvec = b - A @ x
    z = pre(rvec)
    p = z.clone()
    rz = torch.dot(rvec, z)
    for _ in range(40):
        Ap = A @ p
        alpha = rz / torch.dot(p, Ap)
        x = x + alpha * p
        rvec = rvec - alpha * Ap
        if torch.linalg.vector_norm(rvec) / torch.linalg.vector_norm(b) < 1e-10:
            break
        z = pre(rvec)
        rz_new = torch.dot(rvec, z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    assert torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b) < 1e-10
