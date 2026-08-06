# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import importlib
import math
import sys
import warnings
from types import SimpleNamespace

import pytest
import torch

from nestynet.adaptors import SegmentedAdaptor
from nestynet.nets.complex_g_model import Complex_G_Model
from nestynet.nets.g_model import G_Model
from nestynet.nets.nestynet import NestyNet_Model
from nestynet.optimizer.gauss_newton_ops import ExplicitJTJ, HybridJTJ, ResidualsModule
from nestynet.optimizer.param_packs import ParamPack
from nestynet.optimizer.phys_optimizer import PhysOptimizer
from nestynet.optimizer.predictive_lm.constraints import _Constraints
from nestynet.optimizer.predictive_lm.core import LMCoreMixin
from nestynet.optimizer.predictive_lm.diagnostics import DiagnosticsMixin
from nestynet.optimizer.predictive_lm.init_utils import InitUtilsMixin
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


class _DenseOnlyComplexHermitian:
    def __init__(self):
        self._H = torch.tensor(
            [[3.0 + 0.0j, 1.0 + 2.0j], [1.0 - 2.0j, 5.0 + 0.0j]],
            dtype=torch.complex128,
        )
        self.has_dense = True

    def dense(self) -> torch.Tensor:
        return self._H

    def diag(self) -> torch.Tensor:
        return torch.diagonal(self._H).real


class _DummyDiagnosticsOpt(DiagnosticsMixin):
    def __init__(self):
        self.tiny = 1e-12


class _DummyUncertaintyOpt(LinearAlgebraMixin):
    def __init__(self, n: int = 8):
        dtype = torch.float64
        device = torch.device("cpu")
        self._p = torch.linspace(0.1, 1.0, n, dtype=dtype, device=device)
        self.params = []
        self.residual_modules = []
        self.state = {}
        self.tiny = 1e-12
        self.spla_enable = False
        self.spla_allow_explicit = False
        self.use_cpp_pcg = False

    def _flat_params(self) -> torch.Tensor:
        return self._p

    def _uq_get_jtj_operator(self, prefer_global=True):
        return _IdentityJTJ(self._p.numel(), self._p.device, self._p.dtype), None

    def _uq_chisq_and_nobs(self, modules, p_vec, temperature=0.0):
        chisq = torch.tensor(1.0, device=p_vec.device, dtype=p_vec.dtype)
        nobs = int(p_vec.numel()) + 5
        return chisq, nobs

    def _copy_into_params(self, params, p_vec):
        return None


def test_hutch_uncertainty_path_runs_without_signature_errors():
    opt = _DummyUncertaintyOpt(n=8)
    out = opt.estimate_parameter_uncertainty(method="hutch", n_probes=4, pcg_maxit=10)

    assert out["method"] == "hutch"
    assert out["cov_diag"].shape == (8,)
    assert out["stderr"].shape == (8,)


def test_phys_optimizer_without_lm_fn_falls_back_to_adam(monkeypatch):
    import nestynet.optimizer.phys_optimizer as po

    def _fake_detect_stiff(model, blocks, closure):
        return {name: {"is_stiff": False, "kappa": 1.0} for name in blocks}

    monkeypatch.setattr(po, "detect_stiff_blocks", _fake_detect_stiff)

    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    opt = PhysOptimizer(model, verbose=False)
    opt.sched.mode = "lm"

    x = torch.randn(8, 2, dtype=torch.float64)
    y = torch.randn(8, 1, dtype=torch.float64)

    def closure_train():
        opt.model.zero_grad(set_to_none=True)
        pred = model(x)
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        return loss

    loss, _ = opt.step(closure_train=closure_train)

    assert torch.isfinite(loss)
    assert opt.sched.current == "adam"


def test_param_pack_empty_flat_tsop_is_safe():
    pack = ParamPack(
        model=torch.nn.Identity(),
        params_tsop=[],
        shapes=[],
        ostp_to_tsop=torch.empty(0, dtype=torch.long),
    )
    flat = pack.flat_tsop()

    assert flat.numel() == 0
    assert flat.device.type == "cpu"


def test_cpp_extension_module_import_is_lazy(monkeypatch):
    module_name = "nestynet.optimizer.predictive_lm.cpp_extensions"
    sys.modules.pop(module_name, None)

    calls = {"n": 0}

    def _fake_load(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("compile blocked in test")

    monkeypatch.setattr("torch.utils.cpp_extension.load", _fake_load)

    mod = importlib.import_module(module_name)
    assert calls["n"] == 0

    assert mod.is_cpp_available() is False
    assert mod.get_pcg_solver() is None
    assert calls["n"] == 1


def test_explicit_jtj_oversize_raises_runtimeerror():
    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    pcount = sum(p.numel() for p in model.parameters())

    cache = {
        "SegmentedModel": False,
        "x": torch.randn(1, 2, dtype=torch.float64),
        "y": torch.randn(1, 1, dtype=torch.float64),
        "S": 1,
        "Pseg": pcount,
    }

    op = ExplicitJTJ(cache, model, residual_fn=lambda *_args, **_kw: None, out_dim=None, size_ok=False)

    with pytest.raises(RuntimeError, match="too large"):
        op.dense()


def test_hybrid_jtj_prefer_dense_diag_builds_dense_first():
    log: list[str] = []

    class _MatFree:
        shape = (2, 2)

        def diag(self):
            log.append("matfree_diag")
            return torch.tensor([1.0, 2.0], dtype=torch.float64)

        def matvec(self, v):
            return v

    class _Explicit:
        has_dense = True

        def __init__(self):
            self._H = torch.tensor([[3.0, 0.0], [0.0, 4.0]], dtype=torch.float64)

        def dense(self):
            log.append("dense")
            return self._H

        def diag(self):
            log.append("diag")
            return torch.diag(self._H)

    op = HybridJTJ(_MatFree(), _Explicit(), prefer_dense_diag=True)

    d0 = op.diag()
    d1 = op.diag()

    torch.testing.assert_close(d0, torch.tensor([3.0, 4.0], dtype=torch.float64))
    torch.testing.assert_close(d1, d0)
    assert log == ["dense", "diag"]


def test_segment_group_colinearity_report_returns_expected_pairs():
    model = G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=3,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
        seg_width=2,
    )

    basis = [
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64),
    ]
    with torch.no_grad():
        for s, vec in enumerate(basis):
            model.K_pieces_fixed[s].copy_(vec)
        model._refresh_parameters_from_fixed()

    all_pairs = model.report_segment_group_colinearity(tau=-1.0, top_k=None, silent=True)
    offenders = model.report_segment_group_colinearity(tau=0.95, top_k=None, silent=True)

    assert len(all_pairs) == 3
    assert len(offenders) == 1
    assert offenders[0]["seg_i"] == 0
    assert offenders[0]["seg_j"] == 1
    assert abs(float(offenders[0]["cos"])) == pytest.approx(1.0)


def test_complex_segment_group_colinearity_report_returns_real_scores():
    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=3,
        model_scale=0.1,
        dtype=torch.complex128,
        device=torch.device("cpu"),
        seg_width=2,
    )

    basis = [
        torch.tensor([1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j], dtype=torch.complex128),
        torch.tensor([0.0 + 1.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j], dtype=torch.complex128),
        torch.tensor([0.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j], dtype=torch.complex128),
    ]
    with torch.no_grad():
        for s, vec in enumerate(basis):
            model.K_pieces_fixed[s].copy_(vec)
        model._refresh_parameters_from_fixed()

    offenders = model.report_segment_group_colinearity(tau=0.95, top_k=None, silent=True)

    assert len(offenders) == 1
    assert offenders[0]["seg_i"] == 0
    assert offenders[0]["seg_j"] == 1
    assert offenders[0]["cos"] == pytest.approx(1.0)


def test_diagnostics_complex_dense_fallback_preserves_complex_dtype():
    opt = _DummyDiagnosticsOpt()
    op = _DenseOnlyComplexHermitian()
    v = torch.tensor([1.0, -0.5], dtype=torch.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = opt._mv_op(op, v)

    assert z.is_complex()
    torch.testing.assert_close(z, op.dense() @ v.to(torch.complex128))


def test_lanczos_cond_runs_for_complex_dense_fallback():
    opt = _DummyDiagnosticsOpt()
    op = _DenseOnlyComplexHermitian()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m, M, kappa = opt._lanczos_cond(
            lambda v: opt._mv_op(op, v),
            n=2,
            it=8,
            device=torch.device("cpu"),
            dtype=torch.float64,
            tiny=opt.tiny,
        )

    assert m > 0.0
    assert M >= m
    assert kappa >= 1.0


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_complex_provider_jac_sanity_fd_runs_without_skip_warning(dtype):
    wrapper = NestyNet_Model(
        "Complex_G_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.05,
        dtype=dtype,
        device=torch.device("cpu"),
    )
    segments = torch.arange(wrapper.num_segments, device=torch.device("cpu"))
    provider = SegmentedAdaptor(wrapper, segments=segments)

    q = torch.linspace(-1.2, 1.2, 8, dtype=torch.float64)
    J = torch.linspace(1.0, 2.0, 8, dtype=torch.float64)
    x = torch.stack([q, J], dim=-1).to(dtype)
    y = wrapper(x).detach()
    data = (x, y)
    cache = provider.build_cache(data, segments=segments)

    rm = ResidualsModule([provider], dataloader=None, device=torch.device("cpu"))

    with warnings.catch_warnings(record=True) as caught:
        rm._maybe_validate_provider_jvp_fd(provider, data, cache, segments=segments)

    assert not any("Skipping FD/JVP check" in str(w.message) for w in caught)
    assert id(provider) in rm._jac_sanity_done


def test_exact_equality_backtracking_requires_feasible_line_endpoints():
    opt = LMCoreMixin()
    opt.constraints = _Constraints(
        A_eq=torch.tensor([[1.0, -1.0]], dtype=torch.float64),
        b_eq=torch.zeros(1, dtype=torch.float64),
        method="range_space",
        tol=1.0e-12,
    )

    infeasible = torch.tensor([1.0, 0.0], dtype=torch.float64)
    feasible = torch.tensor([0.5, 0.5], dtype=torch.float64)
    feasible_next = torch.tensor([0.75, 0.75], dtype=torch.float64)

    assert not opt._equality_backtracking_allowed(infeasible, feasible)
    assert opt._equality_backtracking_allowed(feasible, feasible_next)

    opt.constraints.method = "penalty"
    assert opt._equality_backtracking_allowed(infeasible, feasible)


class _CapturingLogger:
    def __init__(self):
        self.messages: list[str] = []

    def warning(self, msg, *args):
        if args:
            msg = msg % args
        self.messages.append(str(msg))


class _DummyInitWarnOpt(InitUtilsMixin):
    def __init__(self, providers):
        self.residual_modules = [SimpleNamespace(providers=providers)]
        self.logger = _CapturingLogger()


def test_warn_segment_colinearity_flags_channel_level_crowding():
    model = G_Model(
        Nout_size=4,
        Nx_size=2,
        num_segments=8,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
        seg_width=1,
    )

    aligned = torch.tensor([1.0, 0.0], dtype=torch.float64)
    with torch.no_grad():
        for s in range(model.num_segments):
            K_seg = aligned.repeat(model.Nout_size)
            model.K_pieces_fixed[s].copy_(K_seg)
        model._refresh_parameters_from_fixed()

    opt = _DummyInitWarnOpt([SegmentedAdaptor(model)])
    opt._warn_segment_colinearity()

    assert len(opt.logger.messages) == 1
    msg = opt.logger.messages[0]
    assert "Potential K-colinearity issue" in msg
    assert "cross-segment channel pairs exceed |cos|>0.95" in msg
    assert "low-dimensional K-vectors" in msg


def test_warn_segment_colinearity_ignores_vacuous_one_dim_channel_cosines():
    model = G_Model(
        Nout_size=3,
        Nx_size=1,
        num_segments=8,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
        seg_width=1,
    )

    with torch.no_grad():
        for s in range(model.num_segments):
            angle = 2.0 * math.pi * s / model.num_segments
            group_direction = torch.tensor(
                [math.cos(angle), math.sin(angle), 0.5],
                dtype=torch.float64,
            )
            model.K_pieces_fixed[s].copy_(group_direction)
        model._refresh_parameters_from_fixed()

    opt = _DummyInitWarnOpt([SegmentedAdaptor(model)])
    opt._warn_segment_colinearity()

    assert opt.logger.messages == []


def test_warn_segment_colinearity_stays_quiet_for_diverse_segment_groups():
    model = G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=3,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
        seg_width=2,
    )

    basis = [
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64),
    ]
    with torch.no_grad():
        for s, vec in enumerate(basis):
            model.K_pieces_fixed[s].copy_(vec)
        model._refresh_parameters_from_fixed()

    opt = _DummyInitWarnOpt([SegmentedAdaptor(model)])
    opt._warn_segment_colinearity()

    assert opt.logger.messages == []
