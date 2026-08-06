# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Regression: the C++ PCG must converge at tight tolerances on ill-conditioned
SPD systems, with restart semantics matching the Python implementation.

A previous absolute breakdown floor (|r'z| <= eps*max(||b||,1), a
residual-scale epsilon applied to a ||r||^2-scale quantity) tripped on every
iteration near convergence, collapsing CG to preconditioned steepest descent:
the C++ path then stalled at residuals the Python path passed easily, and
iteration counts diverged by large factors.
"""

import logging

import pytest
import torch

from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin, _resolve_cpp_solver

torch.set_default_dtype(torch.float64)


class _Host(LinearAlgebraMixin):
    def __init__(self, use_cpp: bool):
        self.state = {}
        self.logger = logging.getLogger("test_pcg_cpp_parity")
        self.tiny = 1e-300
        self.vtiny = 1e-30
        self.use_cpp_pcg = bool(use_cpp)
        self.verbose_cpp = False
        self.spla_recycle_k = 4
        self.spla_recycle_enable = False
        self.spla_enable = False


def _ill_conditioned_system(n: int = 300, seed: int = 0):
    torch.manual_seed(seed)
    a0 = torch.randn(n, n)
    a = a0 @ a0.T + 1e-3 * torch.eye(n)
    scales = torch.logspace(-3, 3, n)
    a = scales.reshape(-1, 1) * a * scales.reshape(1, -1)
    b = torch.randn(n)
    m_inv = 1.0 / a.diagonal()
    return a, b, m_inv


def test_cpp_pcg_matches_python_at_tight_tolerance():
    cpp_available, _ = _resolve_cpp_solver()
    if not cpp_available:
        pytest.skip("C++ PCG extension not available")

    a, b, m_inv = _ill_conditioned_system()
    x_ref = torch.linalg.solve(a, b)

    host_py = _Host(use_cpp=False)
    x_py, (its_py, _res_py) = host_py._pcg_solve(
        b, A=a, M_inv=m_inv, rtol=1e-12, maxit=5000, track=True
    )
    host_cpp = _Host(use_cpp=True)
    x_cpp, (its_cpp, _res_cpp) = host_cpp._pcg_solve(
        b, A=a, M_inv=m_inv, rtol=1e-12, maxit=5000, track=True
    )

    # Python converges well before maxit on this system; the C++ path must
    # not stall (the old floor produced maxit non-convergence here).
    assert int(its_py) < 5000
    assert int(its_cpp) < 5000, int(its_cpp)
    # Comparable work: no steepest-descent collapse.
    assert int(its_cpp) <= 2 * int(its_py), (int(its_py), int(its_cpp))
    # Both reach the reference solution.
    err_py = float(torch.linalg.vector_norm(x_py - x_ref) / torch.linalg.vector_norm(x_ref))
    err_cpp = float(torch.linalg.vector_norm(x_cpp - x_ref) / torch.linalg.vector_norm(x_ref))
    assert err_py < 1e-9, err_py
    assert err_cpp < 1e-9, err_cpp
