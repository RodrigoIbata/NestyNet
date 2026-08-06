# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Complex Hermitian contracts for stochastic log-determinant utilities."""

import torch

from nestynet.optimizer.logdet import _lanczos_tridiag, slq_logdet_spd


def test_complex_lanczos_tridiagonal_recovers_hermitian_spectrum():
    torch.manual_seed(611)
    size = 6
    raw = torch.randn(size, size, dtype=torch.complex128)
    matrix = raw.mH @ raw + torch.eye(size, dtype=torch.complex128)
    initial = torch.randn(size, dtype=torch.complex128)

    alpha, beta = _lanczos_tridiag(lambda vector: matrix @ vector, initial, size)
    beta = beta[: alpha.numel() - 1]
    tridiagonal = torch.diag(alpha)
    tridiagonal += torch.diag(beta, diagonal=1)
    tridiagonal += torch.diag(beta, diagonal=-1)

    assert not alpha.is_complex()
    assert not beta.is_complex()
    torch.testing.assert_close(
        torch.linalg.eigvalsh(tridiagonal),
        torch.linalg.eigvalsh(matrix),
        atol=1e-9,
        rtol=1e-9,
    )


def test_complex_slq_logdet_is_real_and_tracks_dense_value():
    torch.manual_seed(612)
    size = 5
    raw = torch.randn(size, size, dtype=torch.complex128)
    matrix = raw.mH @ raw + 2.0 * torch.eye(size, dtype=torch.complex128)
    expected = torch.logdet(matrix).real

    estimate = slq_logdet_spd(
        lambda vector: matrix @ vector,
        size,
        num_probes=512,
        num_iters=size,
        device=torch.device("cpu"),
        dtype=torch.complex128,
        seed=17,
    )

    assert not estimate.is_complex()
    torch.testing.assert_close(estimate, expected, atol=0.2, rtol=0.05)
