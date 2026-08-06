# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin


class _IdentityJTJ:
    def __init__(self, n: int, device: torch.device, dtype: torch.dtype):
        self.shape = (n, n)
        self.has_dense = False
        self._diag = torch.ones(n, device=device, dtype=dtype)

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        return v

    def diag(self) -> torch.Tensor:
        return self._diag


class _DenseIdentityJTJ(_IdentityJTJ):
    def __init__(self, n: int, device: torch.device, dtype: torch.dtype):
        super().__init__(n=n, device=device, dtype=dtype)
        self.has_dense = True

    def dense(self) -> torch.Tensor:
        return torch.eye(self.shape[0], device=self._diag.device, dtype=self._diag.dtype)


class _DummyUQOpt(LinearAlgebraMixin):
    def __init__(self, n: int = 8, *, dense: bool = False):
        dtype = torch.float64
        device = torch.device("cpu")
        self._p = torch.linspace(0.1, 1.0, n, dtype=dtype, device=device)
        self.params = []
        self.residual_modules = []
        self.state = {"uq_seed": 0}
        self.tiny = 1e-12
        self.vtiny = 1e-16
        self.spla_enable = False
        self.spla_allow_explicit = False
        self.use_cpp_pcg = False
        self._dense = bool(dense)

    def _flat_params(self) -> torch.Tensor:
        return self._p

    def _uq_get_jtj_operator(self, prefer_global=True):
        if self._dense:
            op = _DenseIdentityJTJ(self._p.numel(), self._p.device, self._p.dtype)
        else:
            op = _IdentityJTJ(self._p.numel(), self._p.device, self._p.dtype)
        return op, None

    def _uq_chisq_and_nobs(self, modules, p_vec, temperature=0.0):
        chisq = torch.tensor(1.0, device=p_vec.device, dtype=p_vec.dtype)
        nobs = int(p_vec.numel()) + 5
        return chisq, nobs

    def _copy_into_params(self, params, p_vec):
        return None


class _DummyDenseSandwichOpt(_DummyUQOpt):
    def __init__(self, n: int = 6):
        super().__init__(n=n, dense=True)

    def _uq_batch_score_meat_diag(self, modules, p_vec, *, temperature=0.0, max_batches=None):
        meat = torch.full((p_vec.numel(),), 3.0, device=p_vec.device, dtype=p_vec.dtype)
        return meat, 5


class _DummyDenseSandwichDefaultOpt(_DummyDenseSandwichOpt):
    def __init__(self, n: int = 6):
        super().__init__(n=n)
        self.uq_covariance_default = "sandwich_diag"


def test_lowrank_diag_matches_identity_reference():
    opt = _DummyUQOpt(n=10, dense=False)
    out = opt.estimate_parameter_uncertainty(
        method="lowrank_diag",
        covariance="gn",
        sigma2=2.0,
        ridge=0.0,
        lowrank_rank=4,
        lowrank_oversample=2,
        lowrank_power_iter=1,
    )

    expected = torch.full((10,), 2.0 / 15.0, dtype=torch.float64)
    assert out["method"] == "lowrank_diag"
    assert out["covariance"] == "gn"
    assert torch.allclose(out["cov_diag"], expected, rtol=1e-6, atol=1e-10)


def test_sandwich_diag_dense_path_uses_meat_and_hc1_scaling():
    opt = _DummyDenseSandwichOpt(n=6)
    out = opt.estimate_parameter_uncertainty(
        method="dense",
        covariance="sandwich_diag",
        sigma2=123.0,
        ridge=0.0,
        return_cov=True,
    )

    expected_val = 3.0 / 55.0  # meat=3, hc1=nobs/dof=11/5, H^{-1}=1/11 I
    expected = torch.full((6,), expected_val, dtype=torch.float64)

    assert out["method"] == "dense"
    assert out["covariance"] == "sandwich_diag"
    assert out["sandwich_units"] == 5
    assert out["cov"] is not None
    assert out["cov"].shape == (6, 6)
    assert torch.allclose(out["cov_diag"], expected, rtol=1e-10, atol=1e-12)


def test_sandwich_diag_falls_back_to_gn_when_no_score_units():
    opt = _DummyUQOpt(n=8, dense=False)
    out = opt.estimate_parameter_uncertainty(
        method="hutch",
        covariance="sandwich_diag",
        sigma2=1.0,
        ridge=0.0,
        n_probes=8,
        pcg_maxit=20,
    )

    assert out["covariance"] == "gn_fallback"
    assert out["sandwich_units"] == 0


def test_covariance_none_uses_optimizer_default():
    opt = _DummyDenseSandwichDefaultOpt(n=6)
    out = opt.estimate_parameter_uncertainty(
        method="dense",
        covariance=None,
        sigma2=1.0,
        ridge=0.0,
    )

    assert out["covariance"] == "sandwich_diag"
