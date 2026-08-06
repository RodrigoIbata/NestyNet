# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Complex Hermitian contracts for the shifted-Nyström route."""

import logging

import torch

from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin
from nestynet.optimizer.predictive_lm.nystrom import NystromMixin
from nestynet.optimizer.predictive_lm.spla import SPLAMixin


class _NystromHost(NystromMixin, SPLAMixin, LinearAlgebraMixin):
    def __init__(self, n: int):
        self.state = {}
        self.logger = logging.getLogger("test_nystrom_complex")
        self.tiny = 1e-300
        self.vtiny = 1e-30
        self.total_parameters = n
        self.use_cpp_pcg = False
        self.spla_recycle_enable = False
        self.spla_enable = False
        self.nystrom_rank_init = 8
        self.nystrom_rank_max = 16
        self.nystrom_tail_factor = 1.0
        self.nystrom_direct_enable = True
        self.nystrom_direct_tail_factor = 0.05
        self.nystrom_refine_max = 3
        self.nystrom_refresh_block = 4


def _complex_low_rank_system(
    n: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    generator = torch.Generator().manual_seed(20260711)
    raw = torch.randn(n, 3, dtype=torch.complex128, generator=generator)
    basis, _ = torch.linalg.qr(raw, mode="reduced")
    eigenvalues = torch.tensor([3.0, 1.0, 0.2], dtype=torch.float64)
    normal = (basis * eigenvalues) @ basis.mH
    damping = torch.linspace(0.7, 1.4, n, dtype=torch.float64)
    lam = 0.5
    damped = normal + lam * torch.diag(damping).to(dtype=normal.dtype)
    rhs = torch.randn(n, dtype=torch.complex128, generator=generator)
    return normal, damped, damping, rhs, lam


def test_complex_nystrom_factor_recovers_a_low_rank_hermitian_operator():
    normal, _damped, _damping, _rhs, _lam = _complex_low_rank_system(n=14)
    generator = torch.Generator().manual_seed(91)
    omega = torch.randn(14, 8, dtype=torch.complex128, generator=generator)

    basis, eigenvalues, _tail, exhausted = NystromMixin._nystrom_factor(
        omega,
        normal @ omega,
    )
    reconstructed = (basis * eigenvalues) @ basis.mH

    assert exhausted
    torch.testing.assert_close(reconstructed, reconstructed.mH)
    torch.testing.assert_close(reconstructed, normal, rtol=1e-11, atol=1e-11)


def test_complex_nystrom_route_returns_a_certified_direct_solution():
    normal, damped, damping, rhs, lam = _complex_low_rank_system()
    host = _NystromHost(rhs.numel())
    host.state.update(
        {
            "lam": lam,
            "lambda_eff": lam,
            "_diag_Dlm": damping,
        }
    )

    result = host._nystrom_try_solve(
        rhs,
        matvec=lambda vector: damped @ vector,
        n=rhs.numel(),
        x0=None,
        rtol=1e-10,
        atol=0.0,
        minit=0,
        maxit=100,
        track=True,
        verbose=False,
    )

    assert result is not None, host.state.get("nystrom_fallback_reason")
    solution, (_iterations, residual_norm) = result
    relative_residual = torch.linalg.vector_norm(damped @ solution - rhs) / torch.linalg.vector_norm(rhs)

    assert host.state["nystrom_mode"] == "direct"
    assert residual_norm.dtype == rhs.real.dtype
    assert float(relative_residual) < 1e-10
    torch.testing.assert_close(solution, torch.linalg.solve(damped, rhs), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(normal, normal.mH)
