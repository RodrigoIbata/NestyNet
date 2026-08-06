# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import json
import math
from types import SimpleNamespace

import pytest
import torch

import nestynet
from nestynet.adaptors import LagrangianStepAdaptor, SegmentedAdaptor
from nestynet.adaptors.dynamics_adaptors import DynamicsStageSequentialAdaptor as DSSA
from nestynet.adaptors.patch_residuals import PatchResidualProvider, PatchStencilBuilder
from nestynet.adaptors.prior_adaptors import PriorResidualProvider, _current_full_parameter_vector
from nestynet.default_setup import initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule
from nestynet.optimizer.evidence import EvidenceConfig, EvidenceController
from nestynet.optimizer.gauge import GaugeController
from nestynet.optimizer.gauss_newton_ops import _assemble_reduced_exact_correction_columns
from nestynet.optimizer.logdet import logdet_spd_operator
from nestynet.optimizer.predictive_lm.core import LMCoreMixin
from nestynet.optimizer.predictive_lm.params import ParamsMixin
from nestynet.optimizer.registry import OptimRegistry
from nestynet.optimizer.sparse_row_operator import SparseRowOperator
from nestynet.training_utils.canonical_init import _finalize_canonical_init

DTYPE = torch.float64
DEVICE = torch.device("cpu")


class DenseMatOp:
    def __init__(self, mat: torch.Tensor) -> None:
        self.mat = torch.as_tensor(mat, device=DEVICE, dtype=DTYPE)
        self.shape = tuple(self.mat.shape)

    @property
    def has_dense(self) -> bool:
        return True

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        vec = torch.as_tensor(v, device=self.mat.device, dtype=self.mat.dtype)
        return self.mat @ vec

    def dense(self) -> torch.Tensor:
        return self.mat


class DiagMatOp:
    def __init__(self, diag: torch.Tensor) -> None:
        self.diag = torch.as_tensor(diag, device=DEVICE, dtype=DTYPE).flatten()
        self.shape = (int(self.diag.numel()), int(self.diag.numel()))

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        vec = torch.as_tensor(v, device=self.diag.device, dtype=self.diag.dtype)
        return self.diag * vec


class ToyOptimizer:
    def __init__(self, params, normal_matrix: torch.Tensor) -> None:
        self.params = list(params)
        self.device = DEVICE
        self.state: dict[str, object] = {}
        self._normal_matrix = torch.as_tensor(normal_matrix, device=DEVICE, dtype=DTYPE)

    def _global_normal_operator(self, prefer_global: bool = True):
        return DenseMatOp(self._normal_matrix), None

    def _uq_get_jtj_operator(self, *, prefer_global: bool = True):
        return DenseMatOp(self._normal_matrix), None


class DummyParamsSync(ParamsMixin):
    def __init__(self) -> None:
        self.params = [torch.nn.Parameter(torch.tensor([0.0, 1.0], device=DEVICE, dtype=DTYPE))]
        self.param_groups = [{"params": self.params}]
        self.provider_offsets = OptimRegistry()
        self.residual_modules = []
        self.residual_modules_val = []


class ToyBaseModel(torch.nn.Module):
    def __init__(self, theta_by_segment, *, active_segments) -> None:
        super().__init__()
        first = torch.as_tensor(theta_by_segment[0], device=DEVICE, dtype=DTYPE).flatten()
        self.dtype = DTYPE
        self.device = DEVICE
        self.num_segments = int(len(theta_by_segment))
        self.Nout_size = 1
        self.Na = int(first.numel())
        self.Nb = 0
        self.Nc = 0
        self.NK = 0
        self.a_size = self.Na
        self.b_size = 0
        self.c_size = 0
        self.K_size = 0
        self.a_pieces_fixed = torch.nn.ParameterList(
            [
                torch.nn.Parameter(torch.as_tensor(theta, device=DEVICE, dtype=DTYPE).flatten().clone())
                for theta in theta_by_segment
            ]
        )
        self._seed_a = [p.detach().clone() for p in self.a_pieces_fixed]
        self._seed_b = []
        self._seed_c = []
        self._seed_K = []
        self._active_segment_indices = torch.as_tensor(active_segments, device=DEVICE, dtype=torch.long)
        self._ever_active = torch.zeros(self.num_segments, device=DEVICE, dtype=torch.bool)
        self._ever_active[self._active_segment_indices] = True

    def get_parameters(self):
        return list(self.a_pieces_fixed), [], [], []

    def set_active_segments(self, segments) -> None:
        active = torch.as_tensor(segments, device=DEVICE, dtype=torch.long)
        self._active_segment_indices = active
        self._ever_active[active] = True

    def _refresh_parameters_from_fixed(self) -> None:
        return None


class ToyLinearSegmentedProvider(torch.nn.Module):
    def __init__(
        self,
        base_model: ToyBaseModel,
        design_builder,
        *,
        segments=None,
        x_cache_transform=None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.design_builder = design_builder
        self.x_cache_transform = x_cache_transform or (lambda x: x)
        self.segments = (
            base_model._active_segment_indices.detach().clone()
            if segments is None
            else torch.as_tensor(segments, device=DEVICE, dtype=torch.long)
        )
        self.skip_jac_sanity = True

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.base_model.a_pieces_fixed))

    @property
    def n_params(self) -> int:
        return self.num_parameters()

    @property
    def n_outputs(self) -> int:
        return 1

    def _active_segments(self) -> list[int]:
        raw = self.segments if self.segments is not None else self.base_model._active_segment_indices
        if torch.is_tensor(raw):
            return [int(v) for v in raw.detach().cpu().tolist()]
        return [int(v) for v in raw]

    def _segment_width(self) -> int:
        return int(self.base_model.Na)

    def _segment_slice(self, seg_idx: int) -> slice:
        width = self._segment_width()
        start = int(seg_idx) * width
        return slice(start, start + width)

    def _predict(self, cache) -> torch.Tensor:
        pred = torch.zeros(cache["x"].shape[0], 1, device=DEVICE, dtype=DTYPE)
        for seg_idx in self._active_segments():
            design = cache["designs"][seg_idx]
            theta = self.base_model.a_pieces_fixed[seg_idx]
            pred = pred + design @ theta.unsqueeze(-1)
        return pred

    def build_cache(self, batch, **kwargs):
        del kwargs
        if len(batch) == 2:
            x, y = batch
            y_sigma = None
        else:
            x, y, y_sigma = batch
        x = torch.as_tensor(x, device=DEVICE, dtype=DTYPE)
        x_cache = torch.as_tensor(self.x_cache_transform(x), device=DEVICE, dtype=DTYPE)
        y = torch.as_tensor(y, device=DEVICE, dtype=DTYPE)
        if y.ndim == 1:
            y = y.unsqueeze(-1)
        sigma = None if y_sigma is None else torch.as_tensor(y_sigma, device=DEVICE, dtype=DTYPE)
        if sigma is not None and sigma.ndim == 1:
            sigma = sigma.unsqueeze(-1)
        return {
            "x": x_cache,
            "x_raw": x,
            "y": y,
            "y_sigma": sigma,
            "target_sigma": sigma,
            "designs": [mat.to(device=DEVICE, dtype=DTYPE) for mat in self.design_builder(x_cache)],
            "O": 1,
            "S": 1,
            "Pseg": self.num_parameters(),
            "SegmentedModel": True,
        }

    def residuals(self, cache, data=None, track_grad: bool = False):
        del data, track_grad
        return self._predict(cache) - cache["y"]

    def jvp(self, cache, v, out_dim=None):
        del out_dim
        vec = torch.as_tensor(v, device=DEVICE, dtype=DTYPE).flatten()
        out = torch.zeros(cache["x"].shape[0], device=DEVICE, dtype=DTYPE)
        for seg_idx in self._active_segments():
            seg_vec = vec[self._segment_slice(seg_idx)]
            out = out + cache["designs"][seg_idx] @ seg_vec
        return out.unsqueeze(-1)

    def vjp(self, cache, w, out_dim=None, **kwargs):
        del out_dim, kwargs
        w_vec = torch.as_tensor(w, device=DEVICE, dtype=DTYPE)
        if w_vec.ndim > 1:
            w_vec = w_vec.reshape(w_vec.shape[0], -1)[:, 0]
        g = torch.zeros(self.num_parameters(), device=DEVICE, dtype=DTYPE)
        for seg_idx in self._active_segments():
            g[self._segment_slice(seg_idx)] = cache["designs"][seg_idx].mT @ w_vec
        return g

    def dense_jacobian(self, theta, cache):
        del theta
        cols = []
        eye = torch.eye(self.num_parameters(), device=DEVICE, dtype=DTYPE)
        for j in range(eye.shape[1]):
            cols.append(self.jvp(cache, eye[:, j]).reshape(-1))
        return torch.stack(cols, dim=1)

    def dense_hessian(self, theta, cache):
        del theta
        J = self.dense_jacobian(None, cache)
        return J.mT @ J

    def jacobian(self, cache, out_dim=None):
        J = self.dense_jacobian(None, cache)
        if out_dim is not None:
            return J
        return J.unsqueeze(1)

    def blocks(self, *_, **__):
        idx = torch.arange(self.num_parameters(), device=DEVICE, dtype=torch.long)
        yield dict(
            segments=self.segments.detach().clone(),
            global_map=idx,
            analytic_map=idx,
            dimension_map=torch.full_like(idx, -1),
            weight=1.0,
            owner=id(self),
        )

    def pre_block(self, *args, **kwargs):
        del args, kwargs
        return None


class ToyPermutedBlockProvider(ToyLinearSegmentedProvider):
    def __init__(self, base_model: ToyBaseModel, design_builder, *, block_order: torch.Tensor) -> None:
        super().__init__(base_model, design_builder, segments=[0, 1])
        self.block_order = torch.as_tensor(block_order, device=DEVICE, dtype=torch.long)

    def blocks(self, *_, **__):
        idx = self.block_order.clone()
        yield dict(
            segments=torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
            global_map=idx,
            analytic_map=idx,
            dimension_map=torch.full_like(idx, -1),
            weight=1.0,
            owner=id(self),
        )


class ToyNonlinearExactProvider(ToyLinearSegmentedProvider):
    def __init__(
        self,
        base_model: ToyBaseModel,
        design_builder,
        *,
        quad_vec: torch.Tensor,
        quad_coeff: float,
        segments=None,
    ) -> None:
        super().__init__(base_model, design_builder, segments=segments)
        self.quad_vec = torch.as_tensor(quad_vec, device=DEVICE, dtype=DTYPE).flatten()
        self.quad_coeff = float(quad_coeff)

    def _theta_flat(self) -> torch.Tensor:
        return torch.cat([p.reshape(-1) for p in self.base_model.a_pieces_fixed], dim=0)

    def _predict(self, cache) -> torch.Tensor:
        pred = super()._predict(cache)
        theta = self._theta_flat()
        quad = 0.5 * self.quad_coeff * torch.dot(theta, self.quad_vec).pow(2)
        return pred + quad

    def jvp(self, cache, v, out_dim=None):
        out = super().jvp(cache, v, out_dim=out_dim)
        theta = self._theta_flat()
        v_vec = torch.as_tensor(v, device=DEVICE, dtype=DTYPE).flatten()
        quad_jvp = self.quad_coeff * torch.dot(theta, self.quad_vec) * torch.dot(self.quad_vec, v_vec)
        return out + quad_jvp

    def vjp(self, cache, w, out_dim=None, **kwargs):
        g = super().vjp(cache, w, out_dim=out_dim, **kwargs)
        w_vec = torch.as_tensor(w, device=DEVICE, dtype=DTYPE)
        if w_vec.ndim > 1:
            w_vec = w_vec.reshape(w_vec.shape[0], -1)[:, 0]
        theta = self._theta_flat()
        scale = self.quad_coeff * torch.dot(theta, self.quad_vec) * w_vec.sum()
        return g + scale * self.quad_vec

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        del cache, out_dim
        if correction_weights is None:
            return None
        coeffs = torch.as_tensor(correction_weights, device=DEVICE, dtype=DTYPE)
        coeff = self.quad_coeff * coeffs.sum()
        vec = torch.as_tensor(v, device=DEVICE, dtype=DTYPE)
        q = self.quad_vec
        if vec.ndim == 1:
            return coeff * q * torch.dot(q, vec)
        return coeff * torch.outer(q, q) @ vec


def _single_segment_design(x: torch.Tensor) -> list[torch.Tensor]:
    x1 = x[:, :1]
    return [torch.cat([torch.ones_like(x1), x1 + 0.25 * x1.square()], dim=1)]


def _duplicated_segment_design(x: torch.Tensor) -> list[torch.Tensor]:
    x1 = x[:, :1]
    design = torch.cat([torch.ones_like(x1), x1], dim=1)
    return [design, design.clone()]


class _TestPotentialOnlyLagrangian(torch.nn.Module):
    def __init__(self, pot_provider, *, mass_coeff=1.0):
        super().__init__()
        self._pot_provider = pot_provider
        self.pot = pot_provider
        self.mass_coeff = float(mass_coeff)
        self.base_model = self
        self.segments = None
        self.Nout_size = 1

    @property
    def n_outputs(self):
        return 1

    @property
    def n_params(self):
        return self.num_parameters()

    def num_parameters(self):
        return int(self._pot_provider.num_parameters())

    def _device(self):
        p = next(self.parameters())
        return p.device

    def pre_block(self, *_, **__):
        return None

    def blocks(self, *_, **__):
        P = self.num_parameters()
        dev = self._device()
        g = torch.arange(P, device=dev, dtype=torch.long)
        d = torch.full((P,), -1, device=dev, dtype=torch.long)
        yield dict(
            segments=None,
            global_map=g,
            analytic_map=g,
            dimension_map=d,
            weight=1.0,
            owner=id(self),
        )

    @staticmethod
    def _unpack_xy(data):
        if isinstance(data, (tuple, list)) and len(data) >= 2:
            return data[0], data[1]
        raise ValueError("data must include at least (x, y)")

    @staticmethod
    def _as_bxp(J):
        if J.dim() == 3:
            return J[:, 0, :]
        return J

    @staticmethod
    def _ostp_cols_to_tsop(J, provider):
        bm = getattr(provider, "base_model", None)
        idx = getattr(bm, "all_global_map", None)
        if idx is None:
            return J
        inv = torch.argsort(idx)
        return J[..., inv]

    def _build_potential_cache(self, x):
        q = x[:, 0:1]
        y0 = torch.zeros(q.size(0), 1, dtype=x.dtype, device=x.device)
        cV = self._pot_provider.build_cache((q, y0))
        return q, cV

    def forward(self, x):
        q = x[:, 0:1]
        v = x[:, 1:2]
        V = self._pot_provider(q)
        T = 0.5 * self.mass_coeff * v * v
        return T - V

    def build_cache(self, data, **_kw):
        x, y = self._unpack_xy(data)
        _, cV = self._build_potential_cache(x)
        v = x[:, 1:2]
        V = cV.get("f", self._pot_provider(x[:, 0:1]))
        T = 0.5 * self.mass_coeff * v * v
        f = T - V
        r = y - f
        return {
            "SegmentedModel": False,
            "x": x,
            "y": y,
            "f": f,
            "r": r,
            "cache_V": cV,
            "S": 1,
            "Pseg": self.num_parameters(),
            "O": 1,
        }

    def grad(self, cache_or_x):
        if isinstance(cache_or_x, dict):
            x = cache_or_x["x"]
            cV = cache_or_x.get("cache_V")
            if cV is None:
                _, cV = self._build_potential_cache(x)
        else:
            x = cache_or_x
            _, cV = self._build_potential_cache(x)
        dV_dq = self._pot_provider.grad(cV).squeeze(1)
        grad_q = -dV_dq
        grad_v = self.mass_coeff * x[:, 1:2]
        return torch.cat((grad_q, grad_v), dim=1).unsqueeze(1)

    def grad_grad(self, cache_or_x):
        if isinstance(cache_or_x, dict):
            x = cache_or_x["x"]
            cV = cache_or_x.get("cache_V")
            if cV is None:
                _, cV = self._build_potential_cache(x)
        else:
            x = cache_or_x
            _, cV = self._build_potential_cache(x)
        d2V = self._pot_provider.grad_grad(cV).squeeze(1)
        B = x.size(0)
        H = x.new_zeros(B, 1, 2, 2)
        H[:, 0, 0, 0] = -d2V[:, 0, 0]
        H[:, 0, 1, 1] = self.mass_coeff
        return H

    def grad_analytic_jacobian(self, cache_or_x, segments=None):
        del segments
        if isinstance(cache_or_x, dict):
            x = cache_or_x["x"]
            cV = cache_or_x.get("cache_V")
            if cV is None:
                _, cV = self._build_potential_cache(x)
        else:
            x = cache_or_x
            _, cV = self._build_potential_cache(x)
        JV = self._pot_provider.grad_analytic_jacobian(cV, getattr(self._pot_provider, "segments", None))
        JV = self._ostp_cols_to_tsop(JV, self._pot_provider)
        if JV.dim() == 3:
            JV = JV.unsqueeze(1)
        B = x.size(0)
        PV = JV.size(-1)
        J = x.new_zeros(B, 1, 2, PV)
        J[:, 0, 0, :] = -JV[:, 0, 0, :]
        return J

    def jacobian(self, cache, out_dim=None):
        cV = cache["cache_V"]
        JV_res = self._as_bxp(self._pot_provider.jacobian(cV, out_dim=0))
        JV_res = self._ostp_cols_to_tsop(JV_res, self._pot_provider)
        Jr = -JV_res
        if out_dim is None:
            return Jr.unsqueeze(1)
        return Jr


def _tiny_damped_duffing_step(z, *, k_true, beta_true, damping_true, dt):
    q = z[:, 0:1]
    v = z[:, 1:2]
    acc = -(float(k_true) * q + float(beta_true) * q.pow(3) + float(damping_true) * v)
    v_n = v + float(dt) * acc
    q_n = q + float(dt) * v_n
    return torch.cat((q_n, v_n), dim=1)


def _tiny_prefix_targets(z0, n_steps, teacher_step):
    cur = z0.clone()
    ys = []
    for _ in range(int(n_steps)):
        cur = teacher_step(cur)
        ys.append(cur.unsqueeze(1))
    return torch.cat(ys, dim=1)


def _make_tiny_duffing_dssa_optimizer(
    *,
    exact_enable: bool = True,
    exact_apply_correction: bool = True,
    secant_gate_enable: bool = False,
):
    initialize_environment(seed=659)
    dt = 0.03
    num_segments = 4
    rollout_steps = 3
    k_true = 1.0
    beta_true = 20.0
    damping_true = 0.18

    torch.manual_seed(19)
    net_V = nestynet.nets.NestyNet_Model(
        "G_Model",
        Nout_size=1,
        Nx_size=1,
        num_segments=num_segments,
        model_scale=0.12,
        dtype=DTYPE,
        device=DEVICE,
    ).to(DEVICE)

    pot = SegmentedAdaptor(net_V, segments=torch.arange(num_segments, device=DEVICE))
    lag = _TestPotentialOnlyLagrangian(pot, mass_coeff=1.0)
    stages = [
        LagrangianStepAdaptor(
            lag,
            dt,
            trainable=(i == 0),
            add_kinetic_energy=False,
            reg_M=0.0,
            reg_Hvq=0.0,
        )
        for i in range(rollout_steps)
    ]
    model = DSSA(*stages, loss_mode="prefix").to(DEVICE)
    model.set_loss_mode("prefix")
    model.set_active_steps(rollout_steps)

    z0 = torch.tensor(
        [[0.35, 0.0], [0.9, 0.0], [1.4, 0.1]],
        device=DEVICE,
        dtype=DTYPE,
    )
    teacher_step = lambda z: _tiny_damped_duffing_step(
        z,
        k_true=k_true,
        beta_true=beta_true,
        damping_true=damping_true,
        dt=dt,
    )
    y_seq = _tiny_prefix_targets(z0, rollout_steps, teacher_step)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(z0, y_seq),
        batch_size=int(z0.shape[0]),
        shuffle=False,
        drop_last=False,
    )

    resmods_factory = lambda _: ResidualsModule([model], loader, DEVICE)
    cfg = LMConfig(
        verbose=False,
        iter_info=0,
        LM_strategy="direct_solve",
        max_iter=1,
        chisq_tol=1e-20,
        direct_predictor_enable=False,
        local_manifold_enable=True,
        local_manifold_warmup_iters=0,
        lm_subspace_min_n=1,
        lm_subspace_rank=4,
        lm_subspace_random_cols=2,
        lm_subspace_use_U="never",
        exact_curvature_enable=exact_enable,
        exact_curvature_apply_correction=exact_apply_correction,
        exact_curvature_probe_cols=0,
        exact_curvature_max_batches=1,
        exact_curvature_min_stable_accepts=0,
        exact_curvature_min_lomj=0.0,
        exact_curvature_max_lomj=1e6,
        exact_curvature_secant_gate_enable=secant_gate_enable,
    )
    opt = Predictive_LM_Optimizer(model.parameters(), [resmods_factory], cfg=cfg)
    return opt


def _make_controller(
    *,
    x: torch.Tensor,
    y: torch.Tensor,
    y_sigma: torch.Tensor | None,
    theta_by_segment,
    active_segments,
    design_builder,
    cfg: EvidenceConfig,
    normal_matrix: torch.Tensor,
    batch_size: int,
    normalization: str = "sum",
    x_cache_transform=None,
):
    base_model = ToyBaseModel(theta_by_segment, active_segments=active_segments)
    provider = ToyLinearSegmentedProvider(
        base_model,
        design_builder,
        segments=active_segments,
        x_cache_transform=x_cache_transform,
    )
    if y_sigma is None:
        ds = torch.utils.data.TensorDataset(x, y)
    else:
        ds = torch.utils.data.TensorDataset(x, y, y_sigma)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
    rm = ResidualsModule([provider], dataloader=loader, device=DEVICE, normalization=normalization)
    optimizer = ToyOptimizer(base_model.parameters(), normal_matrix)
    controller = EvidenceController(optimizer, cfg, [rm])
    return controller, optimizer, provider, base_model


def test_gauge_controller_noops_without_evidence_backend():
    param = torch.nn.Parameter(torch.zeros(2, device=DEVICE, dtype=DTYPE))
    optimizer = ToyOptimizer([param], torch.eye(2, device=DEVICE, dtype=DTYPE))
    gauge = GaugeController(optimizer, evidence_controller=None)

    canonical_info = {"kind": "unit_test"}
    gauge.on_active_segments_changed([0])
    gauge.on_segments_initialized([0], canonical_info=canonical_info)
    gauge.on_segment_reseeded(0)

    assert gauge.after_step(accepted=True) is False
    assert gauge.parameterwise_damping_multiplier(2, device=DEVICE, dtype=DTYPE) is None
    assert optimizer.state["gauge_last_canonical_info"] == canonical_info

    with pytest.raises(RuntimeError, match="evidence mode"):
        gauge.capture_prior_anchors([0], source="current")


def test_gauge_controller_wraps_evidence_backend_for_canonical_anchors():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta_seed = torch.tensor([1.0, 1.0], device=DEVICE, dtype=DTYPE)
    y = (_single_segment_design(x)[0] @ theta_seed).unsqueeze(-1)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        dense_logdet_max=128,
        prior_anchor_mode="canonical",
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
    )

    controller, optimizer, _, base_model = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(2, device=DEVICE, dtype=DTYPE),
        batch_size=len(x),
    )
    gauge = GaugeController(optimizer, evidence_controller=controller)

    canonical_theta = torch.tensor([3.0, -2.0], device=DEVICE, dtype=DTYPE)
    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(canonical_theta)

    canonical_info = {"_canonical_metrics": {"segments": [{"segment": 0, "delta_s": 1.0}]}}
    gauge.on_segments_initialized([0], canonical_info=canonical_info)

    torch.testing.assert_close(
        controller.prior_center(0),
        canonical_theta.to(dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )
    assert optimizer.state["gauge_last_canonical_info"] == canonical_info
    assert optimizer.state["evidence_last_canonical_info"] == canonical_info


def test_finalize_canonical_init_notifies_gauge_controller():
    class DummyGauge:
        def __init__(self) -> None:
            self.calls = []

        def on_segments_initialized(self, indices, canonical_info=None) -> None:
            self.calls.append(([int(v) for v in indices], canonical_info))

    class DummyOptimizer:
        def __init__(self) -> None:
            self.state = {}
            self.gauge_controller = DummyGauge()
            self.soft_reset_calls = 0

        def soft_reset(self) -> None:
            self.soft_reset_calls += 1

    optimizer = DummyOptimizer()
    canonical_info = {"_canonical_metrics": {"kind": "unit_test"}}
    out = _finalize_canonical_init(optimizer, [0, 2], canonical_info)

    assert out == canonical_info
    assert optimizer.gauge_controller.calls == [([0, 2], canonical_info)]
    assert optimizer.state["canonical_init_info"] == canonical_info
    assert optimizer.soft_reset_calls == 1


def test_linear_gaussian_evidence_matches_dense_closed_form():
    x = torch.tensor(
        [[-1.4], [-0.8], [-0.1], [0.7], [1.5]],
        device=DEVICE,
        dtype=DTYPE,
    )
    design = _single_segment_design(x)[0]
    theta = torch.tensor([0.35, -0.6], device=DEVICE, dtype=DTYPE)
    y = (design @ theta).unsqueeze(-1) + torch.tensor(
        [[0.10], [-0.05], [0.08], [-0.02], [0.04]],
        device=DEVICE,
        dtype=DTYPE,
    )
    alpha = 1.7
    H = design.mT @ design + alpha * torch.eye(design.shape[1], device=DEVICE, dtype=DTYPE)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=alpha,
        dense_logdet_max=128,
    )

    controller, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=H,
        batch_size=len(x),
    )

    metrics = controller.evaluate()
    residual = (design @ theta).unsqueeze(-1) - y
    chisq = float(residual.square().sum().item())
    sign_H, logdet_H = torch.linalg.slogdet(H)
    assert sign_H.item() > 0.0
    expected = -0.5 * chisq + 0.5 * (design.shape[1] * math.log(alpha)) - 0.5 * float(logdet_H.item())

    assert metrics["logdet_Q"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["prior_quad"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["log_evidence"] == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_evidence_controller_forces_target_data_module_to_sum_scaling():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta = torch.tensor([0.2, -0.4], device=DEVICE, dtype=DTYPE)
    y = (_single_segment_design(x)[0] @ theta).unsqueeze(-1)
    cfg = EvidenceConfig(enabled=True, lambda_patch=0.0, dense_logdet_max=128)

    controller, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(2, device=DEVICE, dtype=DTYPE),
        batch_size=2,
        normalization="mean",
    )

    assert controller.target_module.normalization == "sum"


def test_evidence_controller_default_prior_anchor_uses_seed_reference():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta_seed = torch.tensor([0.2, -0.4], device=DEVICE, dtype=DTYPE)
    y = (_single_segment_design(x)[0] @ theta_seed).unsqueeze(-1)
    cfg = EvidenceConfig(enabled=True, lambda_patch=0.0, dense_logdet_max=128)

    base_model = ToyBaseModel([theta_seed], active_segments=[0])
    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(torch.tensor([1.5, -2.5], device=DEVICE, dtype=DTYPE))
    provider = ToyLinearSegmentedProvider(base_model, _single_segment_design, segments=[0])
    ds = torch.utils.data.TensorDataset(x, y)
    loader = torch.utils.data.DataLoader(ds, batch_size=len(x), shuffle=False, drop_last=False)
    rm = ResidualsModule([provider], dataloader=loader, device=DEVICE, normalization="sum")
    optimizer = ToyOptimizer(base_model.parameters(), torch.eye(2, device=DEVICE, dtype=DTYPE))

    controller = EvidenceController(optimizer, cfg, [rm])

    torch.testing.assert_close(controller.prior_center(0), theta_seed, rtol=0.0, atol=0.0)


def test_evidence_controller_canonical_anchor_requires_explicit_snapshot():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta_seed = torch.tensor([0.2, -0.4], device=DEVICE, dtype=DTYPE)
    y = (_single_segment_design(x)[0] @ theta_seed).unsqueeze(-1)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        dense_logdet_max=128,
        prior_anchor_mode="canonical",
    )

    controller, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(2, device=DEVICE, dtype=DTYPE),
        batch_size=len(x),
    )

    with pytest.raises(ValueError, match="prior_anchor_mode='canonical'.*segment 0"):
        controller.prior_center(0)


def test_evidence_controller_canonical_anchor_uses_canonical_snapshot_for_center_and_scale():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta_seed = torch.tensor([1.0, 1.0], device=DEVICE, dtype=DTYPE)
    y = (_single_segment_design(x)[0] @ theta_seed).unsqueeze(-1)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        dense_logdet_max=128,
        prior_anchor_mode="canonical",
        prior_scale_mode="family_rms",
        prior_rel_scale=0.5,
        prior_abs_scale=0.1,
    )

    controller, optimizer, _, base_model = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(2, device=DEVICE, dtype=DTYPE),
        batch_size=len(x),
    )

    canonical_theta = torch.tensor([3.0, 4.0], device=DEVICE, dtype=DTYPE)
    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(canonical_theta)

    canonical_info = {"_canonical_metrics": {"segments": [{"segment": 0, "delta_s": 1.0}]}}
    controller.on_segments_initialized([0], canonical_info=canonical_info)

    expected_center = canonical_theta.to(dtype=torch.float64)
    torch.testing.assert_close(controller.prior_center(0), expected_center, rtol=0.0, atol=0.0)

    rms = math.sqrt(float(torch.mean(expected_center.square()).item()))
    expected_precision = 1.0 / (((0.5 * rms) ** 2) + (0.1 ** 2))
    expected_diag = torch.full((2,), expected_precision, device=DEVICE, dtype=torch.float64)
    torch.testing.assert_close(controller.prior_scale_diag(0), expected_diag, rtol=1e-12, atol=1e-12)

    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(torch.tensor([-7.0, 9.0], device=DEVICE, dtype=DTYPE))
    torch.testing.assert_close(controller.prior_center(0), expected_center, rtol=0.0, atol=0.0)

    assert optimizer.state["evidence_last_canonical_info"] == canonical_info


def test_evidence_controller_recaptures_selected_anchor_when_delayed_segment_enables():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta_seed = torch.tensor([1.0, 1.0], device=DEVICE, dtype=DTYPE)
    y = (_single_segment_design(x)[0] @ theta_seed).unsqueeze(-1)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        dense_logdet_max=128,
        prior_anchor_mode="canonical",
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        update_alpha_every_accepted=0,
    )

    controller, _, _, base_model = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(2, device=DEVICE, dtype=DTYPE),
        batch_size=len(x),
    )

    canonical_theta = torch.tensor([2.0, -1.0], device=DEVICE, dtype=DTYPE)
    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(canonical_theta)

    canonical_info = {
        "evidence_prior_alpha_scale_by_segment": {0: 0.5},
        "evidence_prior_enable_after_step_by_segment": {0: 2},
        "evidence_prior_family_group": {0: "lift"},
        "evidence_prior_recapture_on_enable": [0],
    }
    controller.capture_prior_anchors([0], canonical_info=canonical_info, source="current", overwrite=True)

    torch.testing.assert_close(
        controller.prior_center(0),
        canonical_theta.to(dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )
    assert controller._segment_local_family_layout(0)[0][0] == "lift.a"

    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(torch.tensor([3.0, 4.0], device=DEVICE, dtype=DTYPE))
    controller.after_step(accepted=True)
    torch.testing.assert_close(
        controller.prior_center(0),
        canonical_theta.to(dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )

    refreshed_theta = torch.tensor([-5.0, 6.0], device=DEVICE, dtype=DTYPE)
    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(refreshed_theta)
    controller.after_step(accepted=True)

    torch.testing.assert_close(
        controller.prior_center(0),
        refreshed_theta.to(dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )
    assert controller.state.prior_segment_alpha_scale[0] == pytest.approx(0.5)
    assert controller.state.prior_segment_enable_after_step[0] == 2
    assert controller.state.prior_segment_family_group[0] == "lift"
    assert controller.state.prior_segment_recaptured_on_enable == {0}


def test_evidence_controller_skips_alpha_updates_for_not_yet_enabled_segment():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta_seed = torch.tensor([1.0, 1.0], device=DEVICE, dtype=DTYPE)
    y = (_single_segment_design(x)[0] @ theta_seed).unsqueeze(-1)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        dense_logdet_max=128,
        prior_anchor_mode="canonical",
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=1.0e-6,
        update_alpha_every_accepted=1,
    )

    controller, _, _, base_model = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(2, device=DEVICE, dtype=DTYPE),
        batch_size=len(x),
    )

    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(torch.tensor([2.0, -1.0], device=DEVICE, dtype=DTYPE))
    controller.capture_prior_anchors(
        [0],
        canonical_info={"evidence_prior_enable_after_step_by_segment": {0: 3}},
        source="current",
        overwrite=True,
    )

    controller.state.accepted_steps = 1
    alpha_before = float(controller.state.segment_alphas[0])
    changed = controller.maybe_update_segment_alphas({"gamma_prior_segment": {0: 1.0}})
    alpha_after = float(controller.state.segment_alphas[0])

    assert changed is False
    assert alpha_after == pytest.approx(alpha_before)


def test_evidence_controller_capture_prior_anchors_updates_subset_and_controls():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta_seed_0 = torch.tensor([0.2, -0.4], device=DEVICE, dtype=DTYPE)
    theta_seed_1 = torch.tensor([1.0, 0.5], device=DEVICE, dtype=DTYPE)
    design = _duplicated_segment_design(x)
    y = (design[0] @ theta_seed_0 + design[1] @ theta_seed_1).unsqueeze(-1)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        dense_logdet_max=128,
        prior_anchor_mode="canonical",
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
    )

    controller, optimizer, _, base_model = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed_0, theta_seed_1],
        active_segments=[0, 1],
        design_builder=_duplicated_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(4, device=DEVICE, dtype=DTYPE),
        batch_size=len(x),
    )

    with torch.no_grad():
        base_model.a_pieces_fixed[1].copy_(torch.tensor([-3.0, 2.0], device=DEVICE, dtype=DTYPE))

    canonical_info = {
        "evidence_stage_alpha_scale": {"base": 0.75},
        "evidence_stage_enable_after_step": {"base": 3},
    }
    controller.capture_prior_anchors([1], canonical_info=canonical_info, source="current", overwrite=True)

    with pytest.raises(ValueError, match="prior_anchor_mode='canonical'.*segment 0"):
        controller.prior_center(0)

    expected_center = torch.tensor([-3.0, 2.0], device=DEVICE, dtype=torch.float64)
    torch.testing.assert_close(controller.prior_center(1), expected_center, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        controller.prior_scale_diag(1),
        torch.ones(2, device=DEVICE, dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )
    assert controller.state.prior_stage_alpha_scale["base"] == pytest.approx(0.75)
    assert controller.state.prior_stage_enable_after_step["base"] == 3
    assert optimizer.state["evidence_last_canonical_info"] == canonical_info


def test_evidence_controller_evaluate_exports_canonical_and_gauge_drift_metrics():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta_seed = torch.tensor([1.0, 1.0], device=DEVICE, dtype=DTYPE)
    y = (_single_segment_design(x)[0] @ theta_seed).unsqueeze(-1)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        dense_logdet_max=128,
        prior_anchor_mode="canonical",
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=1.0,
    )

    controller, optimizer, _, base_model = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(2, device=DEVICE, dtype=DTYPE),
        batch_size=len(x),
    )

    canonical_theta = torch.tensor([1.0, 2.0], device=DEVICE, dtype=DTYPE)
    current_theta = torch.tensor([4.0, -2.0], device=DEVICE, dtype=DTYPE)
    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(canonical_theta)
    controller.capture_prior_anchors([0], source="current", overwrite=True)
    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(current_theta)

    q_expected = float(torch.mean((current_theta - canonical_theta).square()).item())
    metrics = controller.evaluate()

    assert metrics["canonical_drift_prior_segment"][0] == pytest.approx(q_expected, rel=1e-12, abs=1e-12)
    assert metrics["canonical_drift_model_segment"][0] == pytest.approx(q_expected, rel=1e-12, abs=1e-12)
    assert metrics["canonical_drift_stage_mean"]["base"] == pytest.approx(q_expected, rel=1e-12, abs=1e-12)
    assert metrics["canonical_drift_stage_max"]["base"] == pytest.approx(q_expected, rel=1e-12, abs=1e-12)
    assert metrics["canonical_drift_total_mean"] == pytest.approx(q_expected, rel=1e-12, abs=1e-12)
    assert metrics["canonical_drift_total_max"] == pytest.approx(q_expected, rel=1e-12, abs=1e-12)
    assert metrics["gauge_drift_balance_model_segment"] == {}
    assert metrics["gauge_drift_balance_mean"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["gauge_drift_balance_max"] == pytest.approx(0.0, abs=1e-12)
    assert optimizer.state["evidence_canonical_drift"]["canonical_drift_total_max"] == pytest.approx(
        q_expected,
        rel=1e-12,
        abs=1e-12,
    )


def test_dense_hessian_gamma_remains_finite_for_nearly_singular_hessian():
    x = torch.tensor(
        [[-1.0], [0.0], [1.0]],
        device=DEVICE,
        dtype=DTYPE,
    )
    theta = torch.tensor([0.0, 0.0], device=DEVICE, dtype=DTYPE)
    y = torch.zeros(x.shape[0], 1, device=DEVICE, dtype=DTYPE)
    H = torch.diag(torch.tensor([1.0, 0.0], device=DEVICE, dtype=DTYPE))
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=1.0,
        dense_logdet_max=128,
    )

    controller, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=H,
        batch_size=len(x),
    )

    metrics = controller.evaluate()

    assert math.isfinite(metrics["logdet_H"])
    assert math.isfinite(metrics["gamma_segment"][0])


def test_evidence_controller_slq_gamma_fallback_matches_exact_local_gamma():
    x = torch.tensor(
        [[-1.4], [-0.8], [-0.1], [0.7], [1.5]],
        device=DEVICE,
        dtype=DTYPE,
    )
    design = _single_segment_design(x)[0]
    theta = torch.tensor([0.35, -0.6], device=DEVICE, dtype=DTYPE)
    y = (design @ theta).unsqueeze(-1)
    alpha = 1.7
    H = design.mT @ design + alpha * torch.eye(design.shape[1], device=DEVICE, dtype=DTYPE)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=alpha,
        dense_logdet_max=1,
    )

    controller, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=H,
        batch_size=len(x),
    )

    metrics = controller.evaluate()
    diag_inv = torch.diagonal(torch.linalg.inv(H))
    expected_gamma = float(design.shape[1] - alpha * diag_inv.sum().item())

    assert "slq" in str(metrics["logdet_H_mode"])
    assert metrics["gamma_source"] == "local_exact"
    assert metrics["gamma_prior_segment"][0] == pytest.approx(expected_gamma, rel=1e-10, abs=1e-12)
    assert metrics["gamma_segment"][0] == pytest.approx(expected_gamma, rel=1e-10, abs=1e-12)


def test_evidence_controller_slq_gamma_fallback_keeps_alpha_updates_active():
    x = torch.tensor(
        [[-1.4], [-0.8], [-0.1], [0.7], [1.5]],
        device=DEVICE,
        dtype=DTYPE,
    )
    design = _single_segment_design(x)[0]
    theta_seed = torch.tensor([0.35, -0.6], device=DEVICE, dtype=DTYPE)
    y = (design @ theta_seed).unsqueeze(-1)
    alpha0 = 0.5
    H = design.mT @ design + alpha0 * torch.eye(design.shape[1], device=DEVICE, dtype=DTYPE)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=alpha0,
        update_alpha_every_accepted=1,
        dense_logdet_max=1,
    )

    controller, _, _, base_model = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=H,
        batch_size=len(x),
    )

    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(torch.tensor([1.8, -1.3], device=DEVICE, dtype=DTYPE))

    metrics = controller.evaluate()
    controller.state.accepted_steps = 1
    alpha_before = float(controller.state.segment_alphas[0])
    changed = controller.maybe_update_segment_alphas(metrics)
    alpha_after = float(controller.state.segment_alphas[0])

    assert metrics["gamma_source"] == "local_exact"
    assert changed
    assert alpha_after != pytest.approx(alpha_before, rel=0.0, abs=1e-12)


def test_evidence_controller_slq_gamma_hutch_matches_exact_on_diagonal_local_block():
    x = torch.zeros(5, 1, device=DEVICE, dtype=DTYPE)
    theta = torch.tensor([0.0, 0.0], device=DEVICE, dtype=DTYPE)
    y = torch.zeros(x.shape[0], 1, device=DEVICE, dtype=DTYPE)
    alpha = 0.7
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=alpha,
        dense_logdet_max=1,
        local_gamma_mode="hutch",
        local_gamma_hutch_probes=1,
        local_gamma_hutch_maxit=32,
        local_gamma_hutch_rtol=1e-12,
    )

    controller, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.diag(torch.tensor([5.0 + alpha, alpha], device=DEVICE, dtype=DTYPE)),
        batch_size=len(x),
    )

    metrics = controller.evaluate()
    expected_gamma = float(2.0 - alpha * (1.0 / (5.0 + alpha) + 1.0 / alpha))

    assert "slq" in str(metrics["logdet_H_mode"])
    assert metrics["gamma_source"] == "local_hutch"
    assert metrics["gamma_prior_segment"][0] == pytest.approx(expected_gamma, rel=1e-10, abs=1e-12)
    assert metrics["gamma_segment"][0] == pytest.approx(expected_gamma, rel=1e-10, abs=1e-12)


def test_evidence_controller_slq_gamma_hutch_keeps_alpha_updates_active():
    x = torch.zeros(5, 1, device=DEVICE, dtype=DTYPE)
    theta_seed = torch.tensor([0.0, 0.0], device=DEVICE, dtype=DTYPE)
    y = torch.zeros(x.shape[0], 1, device=DEVICE, dtype=DTYPE)
    alpha0 = 0.5
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=alpha0,
        update_alpha_every_accepted=1,
        dense_logdet_max=1,
        local_gamma_mode="hutch",
        local_gamma_hutch_probes=2,
        local_gamma_hutch_maxit=32,
        local_gamma_hutch_rtol=1e-12,
    )

    controller, _, _, base_model = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.diag(torch.tensor([5.0 + alpha0, alpha0], device=DEVICE, dtype=DTYPE)),
        batch_size=len(x),
    )

    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(torch.tensor([1.8, -1.3], device=DEVICE, dtype=DTYPE))

    metrics = controller.evaluate()
    controller.state.accepted_steps = 1
    alpha_before = float(controller.state.segment_alphas[0])
    changed = controller.maybe_update_segment_alphas(metrics)
    alpha_after = float(controller.state.segment_alphas[0])

    assert metrics["gamma_source"] == "local_hutch"
    assert changed
    assert alpha_after != pytest.approx(alpha_before, rel=0.0, abs=1e-12)


def test_lam_over_medj_control_prefers_algorithmic_ratio():
    dummy = SimpleNamespace(state={"lam_over_medJ": 123.0, "lam_over_medJ_alg": 0.5})
    val = Predictive_LM_Optimizer._lam_over_medJ_control_value(dummy)
    assert val == pytest.approx(0.5, abs=0.0)


def test_block_damping_prior_quad_mode_alpha_gated_log1p_uses_live_alpha():
    x = torch.linspace(-1.0, 1.0, 5, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    theta_seed = torch.zeros(2, device=DEVICE, dtype=DTYPE)
    y = torch.zeros(x.shape[0], 1, device=DEVICE, dtype=DTYPE)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=0.5,
        dense_logdet_max=128,
    )

    controller, optimizer, _, base_model = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_seed],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(2, device=DEVICE, dtype=DTYPE),
        batch_size=len(x),
    )

    optimizer.block_damping_alpha_weight = 0.0
    optimizer.block_damping_gamma_weight = 0.0
    optimizer.block_damping_prior_quad_weight = 0.1
    optimizer.block_damping_prior_quad_mode = "alpha_gated_log1p"
    optimizer.block_damping_overlap_weight = 0.0
    optimizer.block_damping_alpha_ref = 1.0
    optimizer.block_damping_min = 1.0
    optimizer.block_damping_max = 100.0

    with torch.no_grad():
        base_model.a_pieces_fixed[0].copy_(torch.tensor([3.0, 4.0], device=DEVICE, dtype=DTYPE))

    info = controller.prior_block_damping_targets()[0]

    q_raw = 12.5
    alpha_eff = 0.5 / 1.5
    q_effective = alpha_eff * math.log1p(q_raw)
    expected_multiplier = 1.0 + 0.1 * q_effective

    assert info["q"] == pytest.approx(q_raw, rel=0.0, abs=1e-12)
    assert info["alpha_eff"] == pytest.approx(alpha_eff, rel=0.0, abs=1e-12)
    assert info["q_effective"] == pytest.approx(q_effective, rel=0.0, abs=1e-12)
    assert info["prior_quad_term"] == pytest.approx(0.1 * q_effective, rel=0.0, abs=1e-12)
    assert info["multiplier"] == pytest.approx(expected_multiplier, rel=0.0, abs=1e-12)


def test_param_sync_bumps_parameter_version_for_evidence_cache_invalidation():
    dummy = DummyParamsSync()
    param = dummy.params[0]

    v0 = int(getattr(param, "_version", 0))
    dummy._copy_into_params(
        dummy.params,
        torch.tensor([2.0, 3.0], device=DEVICE, dtype=DTYPE),
    )
    v1 = int(getattr(param, "_version", 0))

    dummy._update_param_groups(torch.tensor([4.0, 5.0], device=DEVICE, dtype=DTYPE))
    v2 = int(getattr(param, "_version", 0))

    assert v1 > v0
    assert v2 > v1
    torch.testing.assert_close(
        param.detach(),
        torch.tensor([4.0, 5.0], device=DEVICE, dtype=DTYPE),
    )


def test_prior_provider_respects_block_analytic_order():
    theta_by_segment = [
        torch.tensor([0.3, -0.4], device=DEVICE, dtype=DTYPE),
        torch.tensor([1.2, 0.8], device=DEVICE, dtype=DTYPE),
    ]
    base_model = ToyBaseModel(theta_by_segment, active_segments=[0, 1])
    provider = ToyPermutedBlockProvider(
        base_model,
        _duplicated_segment_design,
        block_order=torch.tensor([0, 2, 1, 3], device=DEVICE, dtype=torch.long),
    )
    prior = PriorResidualProvider(
        provider,
        segment_maps={
            0: torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
            1: torch.tensor([2, 3], device=DEVICE, dtype=torch.long),
        },
        alpha_getter=lambda _seg: 1.0,
        center_getter=lambda _seg: torch.zeros(2, device=DEVICE, dtype=DTYPE),
        scale_diag_getter=lambda seg: (
            torch.tensor([10.0, 11.0], device=DEVICE, dtype=DTYPE)
            if int(seg) == 0
            else torch.tensor([12.0, 13.0], device=DEVICE, dtype=DTYPE)
        ),
        active_segments_getter=lambda: torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
    )

    blk = next(iter(prior.blocks()))
    torch.testing.assert_close(
        blk["analytic_map"],
        torch.tensor([0, 2, 1, 3], device=DEVICE, dtype=torch.long),
        rtol=0.0,
        atol=0.0,
    )

    prior.pre_block(block=blk)
    cache = prior.build_cache(None)
    diag = prior.diag(cache)[0]
    torch.testing.assert_close(
        diag,
        torch.tensor([10.0, 12.0, 11.0, 13.0], device=DEVICE, dtype=DTYPE),
        rtol=1e-12,
        atol=1e-12,
    )


def test_prior_provider_uses_aligned_global_to_analytic_maps_when_they_differ():
    theta_by_segment = [
        torch.tensor([0.3, -0.4], device=DEVICE, dtype=DTYPE),
        torch.tensor([1.2, 0.8], device=DEVICE, dtype=DTYPE),
    ]
    base_model = ToyBaseModel(theta_by_segment, active_segments=[0, 1])
    provider = ToyPermutedBlockProvider(
        base_model,
        _duplicated_segment_design,
        block_order=torch.arange(4, device=DEVICE, dtype=torch.long),
    )
    prior = PriorResidualProvider(
        provider,
        segment_maps={
            0: torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
            1: torch.tensor([2, 3], device=DEVICE, dtype=torch.long),
        },
        alpha_getter=lambda _seg: 1.0,
        center_getter=lambda _seg: torch.zeros(2, device=DEVICE, dtype=DTYPE),
        scale_diag_getter=lambda seg: (
            torch.tensor([10.0, 11.0], device=DEVICE, dtype=DTYPE)
            if int(seg) == 0
            else torch.tensor([12.0, 13.0], device=DEVICE, dtype=DTYPE)
        ),
        active_segments_getter=lambda: torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
    )

    block = dict(
        segments=torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
        global_map=torch.tensor([0, 1, 2, 3], device=DEVICE, dtype=torch.long),
        analytic_map=torch.tensor([0, 2, 1, 3], device=DEVICE, dtype=torch.long),
        dimension_map=torch.full((4,), -1, device=DEVICE, dtype=torch.long),
        weight=1.0,
        owner=id(provider),
    )
    prior.pre_block(block=block)
    cache = prior.build_cache(None)
    diag = prior.diag(cache)[0]
    torch.testing.assert_close(
        diag,
        torch.tensor([10.0, 12.0, 11.0, 13.0], device=DEVICE, dtype=DTYPE),
        rtol=1e-12,
        atol=1e-12,
    )


def test_prior_provider_candidate_filter_preserves_segment_map_order():
    theta_by_segment = [
        torch.tensor([0.3, -0.4], device=DEVICE, dtype=DTYPE),
        torch.tensor([1.2, 0.8], device=DEVICE, dtype=DTYPE),
    ]
    base_model = ToyBaseModel(theta_by_segment, active_segments=[0, 1])
    provider = ToyLinearSegmentedProvider(base_model, _duplicated_segment_design, segments=[1, 0])
    prior = PriorResidualProvider(
        provider,
        segment_maps={
            0: torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
            1: torch.tensor([2, 3], device=DEVICE, dtype=torch.long),
        },
        alpha_getter=lambda _seg: 1.0,
        center_getter=lambda _seg: torch.zeros(2, device=DEVICE, dtype=DTYPE),
        scale_diag_getter=lambda _seg: torch.ones(2, device=DEVICE, dtype=DTYPE),
        active_segments_getter=lambda: torch.tensor([1, 0], device=DEVICE, dtype=torch.long),
    )

    prior.pre_block(block={"segments": torch.tensor([1, 0], device=DEVICE, dtype=torch.long)})
    cache = prior.build_cache(None)

    assert cache["segment_ids"] == [0, 1]


def test_prior_provider_diag_matches_dense_diagonal_with_row_weights():
    theta_by_segment = [
        torch.tensor([0.3, -0.4], device=DEVICE, dtype=DTYPE),
        torch.tensor([1.2, 0.8], device=DEVICE, dtype=DTYPE),
    ]
    base_model = ToyBaseModel(theta_by_segment, active_segments=[0, 1])
    provider = ToyLinearSegmentedProvider(base_model, _duplicated_segment_design, segments=[0, 1])
    prior = PriorResidualProvider(
        provider,
        segment_maps={
            0: torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
            1: torch.tensor([2, 3], device=DEVICE, dtype=torch.long),
        },
        alpha_getter=lambda _seg: 1.0,
        center_getter=lambda _seg: torch.zeros(2, device=DEVICE, dtype=DTYPE),
        scale_diag_getter=lambda seg: (
            torch.tensor([10.0, 11.0], device=DEVICE, dtype=DTYPE)
            if int(seg) == 0
            else torch.tensor([12.0, 13.0], device=DEVICE, dtype=DTYPE)
        ),
        active_segments_getter=lambda: torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
    )

    cache = prior.build_cache(None)
    cache["sample_weights"] = torch.tensor([1.5, 0.5, 2.0, 0.25], device=DEVICE, dtype=DTYPE)
    diag = prior.diag(cache)
    dense_diag = prior.dense(cache).diagonal(dim1=-2, dim2=-1)

    torch.testing.assert_close(diag, dense_diag, rtol=1e-12, atol=1e-12)


def test_evidence_mode_keeps_parameter_scaling_but_disables_other_unsafe_heuristics():
    initialize_environment(seed=123)
    device = torch.device("cpu")
    x_train = torch.randn(16, 2, device=device, dtype=DTYPE)
    y_train = torch.randn(16, 1, device=device, dtype=DTYPE)
    x_val = torch.randn(16, 2, device=device, dtype=DTYPE) + 5.0
    y_val = torch.randn(16, 1, device=device, dtype=DTYPE)
    ds_train = torch.utils.data.TensorDataset(x_train, y_train)
    ds_val = torch.utils.data.TensorDataset(x_val, y_val)
    dl_train = torch.utils.data.DataLoader(ds_train, batch_size=16, shuffle=False, drop_last=True)
    dl_val = torch.utils.data.DataLoader(ds_val, batch_size=16, shuffle=False, drop_last=True)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 4, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(dataloader):
        def factory(_opt):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model,
                segments=torch.arange(4),
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
            )
        return factory

    cfg = LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        linear_refinement=True,
        auto_enable_linear_refinement=True,
        enable_parameter_scaling=True,
        use_geodesic_acceleration=True,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=1.0e-6,
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
    )

    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory(dl_train)],
        residual_module_factories_val=[seg_factory(dl_val)],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )

    assert bool(getattr(opt, "_evidence_safety_heuristics_disabled", False))
    assert opt.linear_refinement is False
    assert opt.auto_enable_linear_refinement is False
    assert opt.enable_parameter_scaling is True
    assert opt.use_geodesic_acceleration is False


def test_evidence_mode_can_opt_into_linear_refinement_while_disabling_geodesic():
    initialize_environment(seed=123)
    device = torch.device("cpu")
    x_train = torch.randn(16, 2, device=device, dtype=DTYPE)
    y_train = torch.randn(16, 1, device=device, dtype=DTYPE)
    x_val = torch.randn(16, 2, device=device, dtype=DTYPE) + 5.0
    y_val = torch.randn(16, 1, device=device, dtype=DTYPE)
    ds_train = torch.utils.data.TensorDataset(x_train, y_train)
    ds_val = torch.utils.data.TensorDataset(x_val, y_val)
    dl_train = torch.utils.data.DataLoader(ds_train, batch_size=16, shuffle=False, drop_last=True)
    dl_val = torch.utils.data.DataLoader(ds_val, batch_size=16, shuffle=False, drop_last=True)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 4, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(dataloader):
        def factory(_opt):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model,
                segments=torch.arange(4),
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
            )
        return factory

    cfg = LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        linear_refinement=True,
        auto_enable_linear_refinement=True,
        enable_parameter_scaling=True,
        use_geodesic_acceleration=True,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=1.0e-6,
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
        allow_linear_refinement=True,
    )

    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory(dl_train)],
        residual_module_factories_val=[seg_factory(dl_val)],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )

    assert bool(getattr(opt, "_evidence_safety_heuristics_disabled", False))
    assert opt.linear_refinement is True
    assert opt.auto_enable_linear_refinement is True
    assert opt.enable_parameter_scaling is True
    assert opt.use_geodesic_acceleration is False


def test_linear_refinement_normal_equations_include_segment_prior():
    initialize_environment(seed=123)
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 1, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    with torch.no_grad():
        model.base_model.a_fit.fill_(2.0)

    x_train = torch.linspace(-1.0, 1.0, 8, device=device, dtype=DTYPE).unsqueeze(-1)
    y_train = torch.zeros(8, 1, device=device, dtype=DTYPE)
    dl_train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=8,
        shuffle=False,
        drop_last=False,
    )
    holder = {}

    def seg_factory(_opt):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(1, device=device),
        )
        holder["seg"] = seg_adapt
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dl_train,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        linear_refinement=True,
        auto_enable_linear_refinement=True,
        use_geodesic_acceleration=False,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        patch_include_mean=False,
        patch_include_slope=False,
        patch_include_quad=False,
        lambda_patch=0.0,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=100.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        prior_anchor_mode="live",
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
        allow_linear_refinement=True,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )
    seg_adapt = holder["seg"]

    with torch.no_grad():
        model.base_model.a_fit.zero_()
    idx, prior_vals = seg_adapt.linear_refinement(
        [opt.base_residual_modules[0]],
        device=device,
        lam_LM=0.0,
        ridge_val=0.0,
    )
    prior_terms = int(opt.state.get("linear_refinement_prior_terms", 0))

    opt.evidence_controller.state.segment_alphas[0] = 0.0
    idx_data, data_vals = seg_adapt.linear_refinement(
        [opt.base_residual_modules[0]],
        device=device,
        lam_LM=0.0,
        ridge_val=0.0,
    )

    assert prior_terms == 1
    assert int(opt.state.get("linear_refinement_prior_terms", 0)) == 0
    torch.testing.assert_close(idx, idx_data)
    assert float(prior_vals.item()) > 1.0
    torch.testing.assert_close(data_vals, torch.zeros_like(data_vals), rtol=0.0, atol=1.0e-12)


def test_dual_linear_refinement_normal_equations_include_stage1_segment_prior():
    initialize_environment(seed=123)
    device = torch.device("cpu")
    stage0_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 1, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    stage1_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 1, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    with torch.no_grad():
        stage1_model.base_model.a_fit.fill_(2.0)

    stage0 = nestynet.adaptors.SegmentedAdaptor(
        stage0_model,
        segments=torch.arange(1, device=device),
    )
    stage1 = nestynet.adaptors.SegmentedAdaptor(
        stage1_model,
        segments=torch.arange(1, device=device),
    )
    dual = nestynet.adaptors.DualSegmentedAdaptor(stage0, stage1)

    x_train = torch.linspace(-1.0, 1.0, 8, device=device, dtype=DTYPE).unsqueeze(-1)
    y_train = torch.zeros(8, 1, device=device, dtype=DTYPE)
    dl_train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=8,
        shuffle=False,
        drop_last=False,
    )

    def seg_factory(_opt):
        return nestynet.optimizer.ResidualsModule(
            providers=[dual],
            dataloader=dl_train,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        linear_refinement=True,
        auto_enable_linear_refinement=True,
        use_geodesic_acceleration=False,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        patch_include_mean=False,
        patch_include_slope=False,
        patch_include_quad=False,
        lambda_patch=0.0,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=100.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        prior_anchor_mode="live",
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
        allow_linear_refinement=True,
    )
    opt = Predictive_LM_Optimizer(
        list(dual.parameters()),
        [seg_factory],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )

    with torch.no_grad():
        stage1_model.base_model.a_fit.zero_()
    idx, prior_vals = dual.linear_refinement(
        [opt.base_residual_modules[0]],
        device=device,
        lam_LM=0.0,
        ridge_val=0.0,
    )
    prior_terms = int(opt.state.get("linear_refinement_prior_terms", 0))

    for seg_idx in list(opt.evidence_controller.state.segment_alphas):
        opt.evidence_controller.state.segment_alphas[int(seg_idx)] = 0.0
    idx_data, data_vals = dual.linear_refinement(
        [opt.base_residual_modules[0]],
        device=device,
        lam_LM=0.0,
        ridge_val=0.0,
    )

    assert prior_terms == 1
    assert int(opt.state.get("linear_refinement_prior_terms", 0)) == 0
    torch.testing.assert_close(idx, idx_data)
    assert float(prior_vals.item()) > 1.0
    torch.testing.assert_close(data_vals, torch.zeros_like(data_vals), rtol=0.0, atol=1.0e-12)


def test_dual_linear_refinement_prior_matches_direct_stage1_map_solve():
    initialize_environment(seed=123)
    device = torch.device("cpu")
    n_segments = 4
    seg_width = 3
    stage0_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, n_segments, 0.1, DTYPE, device, seg_width=seg_width
    ).to(device).to(DTYPE)
    stage1_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, n_segments, 0.1, DTYPE, device, seg_width=seg_width
    ).to(device).to(DTYPE)

    stage0 = nestynet.adaptors.SegmentedAdaptor(
        stage0_model,
        segments=torch.arange(n_segments, device=device),
    )
    stage1 = nestynet.adaptors.SegmentedAdaptor(
        stage1_model,
        segments=torch.arange(n_segments, device=device),
    )
    dual = nestynet.adaptors.DualSegmentedAdaptor(stage0, stage1)

    x_train = torch.linspace(-1.0, 1.0, 21, device=device, dtype=DTYPE).unsqueeze(-1)
    y_train = torch.sin(x_train)
    dl_train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=21,
        shuffle=False,
        drop_last=False,
    )

    def seg_factory(_opt):
        return nestynet.optimizer.ResidualsModule(
            providers=[dual],
            dataloader=dl_train,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        linear_refinement=True,
        auto_enable_linear_refinement=True,
        use_geodesic_acceleration=False,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        objective_normalization="data_mean",
        patch_include_mean=False,
        patch_include_slope=False,
        patch_include_quad=False,
        lambda_patch=0.0,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=7.0,
        prior_rel_scale=0.2,
        prior_abs_scale=0.01,
        prior_anchor_mode="live",
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
        allow_linear_refinement=True,
    )
    opt = Predictive_LM_Optimizer(
        list(dual.parameters()),
        [seg_factory],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )

    with torch.no_grad():
        stage1_model.base_model.a_fit.copy_(
            torch.linspace(
                -2.0,
                2.0,
                int(stage1_model.base_model.a_fit.numel()),
                device=device,
                dtype=DTYPE,
            )
        )

    idx, prior_vals = dual.linear_refinement(
        [opt.base_residual_modules[0]],
        device=device,
        lam_LM=0.0,
        ridge_val=0.0,
    )

    base1 = stage1_model.base_model
    P = int(base1.seg_width * base1.num_segments)
    STS = torch.zeros(int(base1.Nout_size), P, P, device=device, dtype=DTYPE)
    STy = torch.zeros(int(base1.Nout_size), P, 1, device=device, dtype=DTYPE)
    with torch.no_grad():
        h = stage0(x_train)
        base1.add_to_NormEqAccum_a(h, y_train, STS, STy)

    ctrl = opt.evidence_controller
    data_den = float(opt.base_residual_modules[0]._normalization_denominator(ctrl.objective_n_residuals))
    data_scale = float(opt.base_residual_modules[0].weight) / data_den
    relative_prior_scale = float(ctrl.objective_scale) / data_scale
    full_to_flat = {int(global_idx): i for i, global_idx in enumerate(idx.tolist())}
    for seg_idx in ctrl._active_prior_segments():
        if ctrl._prior_segment_stage(int(seg_idx)) != "stage1":
            continue
        alpha = float(ctrl.segment_alpha(int(seg_idx)))
        gmap = ctrl.segment_maps[int(seg_idx)].to(device=device, dtype=torch.long)
        center = ctrl.prior_center(int(seg_idx)).to(device=device, dtype=DTYPE)
        precision = ctrl.prior_scale_diag(int(seg_idx)).to(device=device, dtype=DTYPE)
        for local_i, global_idx in enumerate(gmap.tolist()):
            pos = full_to_flat.get(int(global_idx))
            if pos is None:
                continue
            out_idx = pos // P
            p_idx = pos - out_idx * P
            coeff = relative_prior_scale * alpha * precision[local_i]
            STS[out_idx, p_idx, p_idx] += coeff
            STy[out_idx, p_idx, 0] += coeff * center[local_i]

    direct_vals = torch.linalg.solve(STS, STy).squeeze(-1).flatten()
    assert int(opt.state.get("linear_refinement_prior_terms", 0)) == n_segments * seg_width
    torch.testing.assert_close(prior_vals, direct_vals, rtol=1.0e-12, atol=1.0e-12)


def test_composite_patch_provider_matches_separate_family_providers():
    initialize_environment(seed=123)
    x = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.5],
            [2.0, -0.5],
            [3.0, 1.0],
        ],
        device=DEVICE,
        dtype=DTYPE,
    )
    y = torch.tensor([[0.2], [1.1], [1.9], [3.2]], device=DEVICE, dtype=DTYPE)

    base_model = ToyBaseModel([torch.tensor([0.7, -0.2], device=DEVICE, dtype=DTYPE)], active_segments=[0])
    provider = ToyLinearSegmentedProvider(base_model, _single_segment_design, segments=[0])
    full_data = (x, y, None)

    op_mean = SparseRowOperator.from_rows(
        [
            (
                torch.tensor([0, 1], device=DEVICE, dtype=torch.long),
                torch.tensor([1.0, -1.0], device=DEVICE, dtype=DTYPE),
            )
        ],
        num_cols=int(x.shape[0]),
        device=DEVICE,
        dtype=DTYPE,
    )
    op_slope = SparseRowOperator.from_rows(
        [
            (
                torch.tensor([2, 3], device=DEVICE, dtype=torch.long),
                torch.tensor([1.0, -1.0], device=DEVICE, dtype=DTYPE),
            )
        ],
        num_cols=int(x.shape[0]),
        device=DEVICE,
        dtype=DTYPE,
    )
    lambdas = {"mean": 0.5, "slope": 2.0}

    def lam_getter(name: str) -> float:
        return float(lambdas[str(name)])

    composite = PatchResidualProvider(
        provider,
        operators={"mean": op_mean, "slope": op_slope},
        full_data=full_data,
        lambda_getter=lam_getter,
    )
    separate_mean = PatchResidualProvider(
        provider,
        operator=op_mean,
        family="mean",
        full_data=full_data,
        lambda_getter=lam_getter,
    )
    separate_slope = PatchResidualProvider(
        provider,
        operator=op_slope,
        family="slope",
        full_data=full_data,
        lambda_getter=lam_getter,
    )

    cache_comp = composite.build_cache(None)
    cache_mean = separate_mean.build_cache(None)
    cache_slope = separate_slope.build_cache(None)

    r_comp = composite.residuals(cache_comp)
    r_sep = torch.cat([separate_mean.residuals(cache_mean), separate_slope.residuals(cache_slope)], dim=0)
    torch.testing.assert_close(r_comp, r_sep)

    v = torch.tensor([0.3, -0.4], device=DEVICE, dtype=DTYPE)
    jvp_comp = composite.jvp(cache_comp, v)
    jvp_sep = torch.cat([separate_mean.jvp(cache_mean, v), separate_slope.jvp(cache_slope, v)], dim=0)
    torch.testing.assert_close(jvp_comp, jvp_sep)

    w = torch.arange(2, device=DEVICE, dtype=DTYPE).unsqueeze(-1) + 1.0
    vjp_comp = composite.vjp(cache_comp, w)
    vjp_sep = separate_mean.vjp(cache_mean, w[:1]) + separate_slope.vjp(cache_slope, w[1:])
    torch.testing.assert_close(vjp_comp, vjp_sep)

    dense_comp = composite.dense(cache_comp, out_dim=0).squeeze(0)
    dense_sep = (
        separate_mean.dense(cache_mean, out_dim=0).squeeze(0)
        + separate_slope.dense(cache_slope, out_dim=0).squeeze(0)
    )
    torch.testing.assert_close(dense_comp, dense_sep)


def test_evidence_prior_blocks_follow_base_segmented_adaptor_order():
    initialize_environment(seed=123)
    device = torch.device("cpu")
    x_train = torch.randn(16, 2, device=device, dtype=DTYPE)
    y_train = torch.randn(16, 1, device=device, dtype=DTYPE)
    x_val = torch.randn(16, 2, device=device, dtype=DTYPE) + 5.0
    y_val = torch.randn(16, 1, device=device, dtype=DTYPE)
    ds_train = torch.utils.data.TensorDataset(x_train, y_train)
    ds_val = torch.utils.data.TensorDataset(x_val, y_val)
    dl_train = torch.utils.data.DataLoader(ds_train, batch_size=16, shuffle=False, drop_last=True)
    dl_val = torch.utils.data.DataLoader(ds_val, batch_size=16, shuffle=False, drop_last=True)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 4, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(dataloader):
        def factory(_opt):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model,
                segments=torch.arange(4),
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
            )
        return factory

    cfg = LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=1.0e-6,
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
    )

    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory(dl_train)],
        residual_module_factories_val=[seg_factory(dl_val)],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )

    base_blk = next(iter(opt.base_residual_modules[0].blocks()))
    prior_rm = next(rm for rm in opt.residual_modules if any(type(pr).__name__ == "PriorResidualProvider" for pr in rm.providers))
    prior_blk = next(iter(prior_rm.blocks()))

    torch.testing.assert_close(prior_blk.analytic_map, base_blk.analytic_map, rtol=0.0, atol=0.0)
    torch.testing.assert_close(prior_blk.global_map, base_blk.global_map, rtol=0.0, atol=0.0)


def test_patch_term_is_invariant_to_batch_partition_and_row_permutation():
    x = torch.tensor(
        [
            [-1.70, 0.20],
            [-1.05, -0.80],
            [-0.30, 1.20],
            [0.15, -1.10],
            [0.90, 0.65],
            [1.35, -0.25],
            [1.85, 1.40],
        ],
        device=DEVICE,
        dtype=DTYPE,
    )
    theta = torch.tensor([0.8, -0.45], device=DEVICE, dtype=DTYPE)
    design = _single_segment_design(x)[0]
    y = (design @ theta).unsqueeze(-1) + torch.tensor(
        [[0.05], [-0.03], [0.09], [-0.06], [0.02], [0.04], [-0.01]],
        device=DEVICE,
        dtype=DTYPE,
    )
    y_sigma = torch.tensor(
        [[1.0], [1.3], [0.9], [1.1], [0.8], [1.4], [1.2]],
        device=DEVICE,
        dtype=DTYPE,
    )
    cfg = EvidenceConfig(
        enabled=True,
        patch_k=4,
        lambda_patch=0.0,
        lambda_mean=0.9,
        lambda_slope=0.35,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=1.0,
        dense_logdet_max=128,
    )
    H = torch.eye(theta.numel(), device=DEVICE, dtype=DTYPE)

    controller_a, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=y_sigma,
        theta_by_segment=[theta],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=H,
        batch_size=3,
    )

    perm = torch.tensor([4, 1, 6, 0, 5, 2, 3], device=DEVICE, dtype=torch.long)
    controller_b, _, _, _ = _make_controller(
        x=x.index_select(0, perm),
        y=y.index_select(0, perm),
        y_sigma=y_sigma.index_select(0, perm),
        theta_by_segment=[theta],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=H,
        batch_size=4,
    )

    metrics_a = controller_a.evaluate()
    metrics_b = controller_b.evaluate()

    assert metrics_a["patch_energy"]["mean"] == pytest.approx(metrics_b["patch_energy"]["mean"], rel=1e-10, abs=1e-12)
    assert metrics_a["patch_energy"]["slope"] == pytest.approx(metrics_b["patch_energy"]["slope"], rel=1e-10, abs=1e-12)
    assert metrics_a["logdet_Q"] == pytest.approx(metrics_b["logdet_Q"], rel=1e-10, abs=1e-12)


def test_logdet_spd_operator_slq_handles_full_lanczos_budget_without_shape_error():
    diag = torch.linspace(1.0, 3.0, steps=64, device=DEVICE, dtype=DTYPE)
    op = DiagMatOp(diag)
    logdet, mode = logdet_spd_operator(
        op.matvec,
        int(diag.numel()),
        device=DEVICE,
        dtype=DTYPE,
        dense_max=8,
        num_probes=4,
        num_iters=32,
        seed=123,
    )

    assert "slq" in str(mode)
    assert torch.isfinite(logdet)


def test_patch_stencil_uses_provider_transformed_input_geometry():
    x = torch.tensor(
        [[-1.4], [-0.7], [-0.2], [0.3], [0.9], [1.6]],
        device=DEVICE,
        dtype=DTYPE,
    )
    x_t = x.square() + 0.25 * x
    theta = torch.tensor([0.5, -0.2], device=DEVICE, dtype=DTYPE)
    y = (_single_segment_design(x_t)[0] @ theta).unsqueeze(-1)
    cfg = EvidenceConfig(
        enabled=True,
        patch_k=4,
        lambda_patch=0.0,
        lambda_mean=0.7,
        lambda_slope=0.3,
        dense_logdet_max=128,
    )

    controller, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta],
        active_segments=[0],
        design_builder=_single_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(2, device=DEVICE, dtype=DTYPE),
        batch_size=3,
        x_cache_transform=lambda xin: xin.square() + 0.25 * xin,
    )

    manual = PatchStencilBuilder(
        k=4,
        include_mean=True,
        include_slope=True,
        include_quad=False,
        coverage_normalize=True,
    ).build(x_t.to(dtype=torch.float64))

    torch.testing.assert_close(
        controller.patch_operators["mean"].dense(),
        manual["mean"].dense(),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        controller.patch_operators["slope"].dense(),
        manual["slope"].dense(),
        rtol=1e-12,
        atol=1e-12,
    )


def _naive_patch_stencil_build(
    x: torch.Tensor,
    *,
    k: int,
    include_mean: bool,
    include_slope: bool,
    include_quad: bool,
    coverage_normalize: bool,
) -> dict[str, SparseRowOperator]:
    x2 = torch.as_tensor(x)
    n_pts, n_dim = int(x2.shape[0]), int(x2.shape[1])
    k_eff = max(2, min(int(k), n_pts))

    family_slices: dict[str, slice] = {}
    col_start = 0
    if include_mean:
        family_slices["mean"] = slice(col_start, col_start + 1)
    col_start += 1
    if include_slope:
        family_slices["slope"] = slice(col_start, col_start + n_dim)
        col_start += n_dim
    if include_quad:
        n_quad = n_dim * (n_dim + 1) // 2
        family_slices["quad"] = slice(col_start, col_start + n_quad)
    if not family_slices:
        return {}

    d2 = torch.cdist(x2, x2, p=2.0)
    knn = torch.topk(d2, k=k_eff, dim=1, largest=False).indices
    rows: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {family: [] for family in family_slices}

    for i in range(n_pts):
        idx = knn[i]
        xc = x2[idx] - x2[i]
        basis_cols = [torch.ones(k_eff, 1, device=x2.device, dtype=x2.dtype)]
        if include_slope:
            basis_cols.append(xc)
        if include_quad:
            quad_parts = []
            for a in range(n_dim):
                for b in range(a, n_dim):
                    quad_parts.append((xc[:, a] * xc[:, b]).unsqueeze(-1))
            basis_cols.append(torch.cat(quad_parts, dim=-1))
        basis = torch.cat(basis_cols, dim=-1)
        q, _ = torch.linalg.qr(basis, mode="reduced")
        q = q.to(dtype=torch.float64)
        for family, sl in family_slices.items():
            qfam = q[:, sl]
            for j in range(int(qfam.shape[1])):
                rows[family].append((idx, qfam[:, j]))

    ops = {}
    for family, family_rows in rows.items():
        op = SparseRowOperator.from_rows(
            family_rows,
            num_cols=n_pts,
            device=x2.device,
            dtype=torch.float64,
        )
        if coverage_normalize:
            op = op.coverage_normalized()
        ops[family] = op
    return ops


def test_patch_stencil_builder_matches_naive_per_point_qr_construction():
    x = torch.randn(12, 3, device=DEVICE, dtype=DTYPE)
    configs = [
        dict(k=4, include_mean=True, include_slope=True, include_quad=False, coverage_normalize=True),
        dict(k=6, include_mean=False, include_slope=True, include_quad=False, coverage_normalize=True),
        dict(k=10, include_mean=True, include_slope=True, include_quad=True, coverage_normalize=True),
        dict(k=8, include_mean=False, include_slope=False, include_quad=True, coverage_normalize=True),
    ]

    for cfg in configs:
        fast = PatchStencilBuilder(**cfg).build(x)
        slow = _naive_patch_stencil_build(x, **cfg)
        assert set(fast) == set(slow)
        for family in fast:
            torch.testing.assert_close(
                fast[family].dense(),
                slow[family].dense(),
                rtol=1e-12,
                atol=1e-12,
            )


def test_patch_stencil_builder_chunked_exact_knn_matches_full_distance_path():
    x = torch.randn(17, 4, device=DEVICE, dtype=DTYPE)
    cfg = dict(
        k=15,
        include_mean=True,
        include_slope=True,
        include_quad=True,
        coverage_normalize=True,
    )

    full = PatchStencilBuilder(**cfg, knn_backend="bruteforce", knn_chunk_size=None, knn_memory_budget_mb=1.0e6).build(x)
    chunked = PatchStencilBuilder(**cfg, knn_backend="bruteforce", knn_chunk_size=5).build(x)

    assert set(full) == set(chunked)
    for family in full:
        torch.testing.assert_close(
            chunked[family].dense(),
            full[family].dense(),
            rtol=1e-12,
            atol=1e-12,
        )


def test_patch_stencil_builder_tree_exact_knn_matches_full_distance_path():
    x = torch.randn(17, 4, device=DEVICE, dtype=DTYPE)
    cfg = dict(
        k=15,
        include_mean=True,
        include_slope=True,
        include_quad=True,
        coverage_normalize=True,
    )

    full = PatchStencilBuilder(**cfg, knn_backend="bruteforce", knn_chunk_size=None, knn_memory_budget_mb=1.0e6).build(x)
    tree = PatchStencilBuilder(**cfg, knn_backend="tree", tree_leafsize=4).build(x)

    assert set(full) == set(tree)
    for family in full:
        torch.testing.assert_close(
            tree[family].dense(),
            full[family].dense(),
            rtol=1e-12,
            atol=1e-12,
        )


def test_patch_stencil_builder_raises_when_k_is_too_small_for_requested_basis():
    x = torch.randn(8, 3, device=DEVICE, dtype=DTYPE)

    with pytest.raises(ValueError, match="need at least 4 rows"):
        PatchStencilBuilder(
            k=3,
            include_mean=True,
            include_slope=True,
            include_quad=False,
        ).build(x)


def test_load_segment_local_vec_matches_segment_global_map_for_multi_output_blocks():
    class MultiOutputBaseModel:
        def __init__(self) -> None:
            self.dtype = DTYPE
            self.device = DEVICE
            self.num_segments = 1
            self.Nout_size = 2
            self.Na = 1
            self.Nb = 1
            self.Nc = 0
            self.NK = 2
            self.a_size = self.Na
            self.b_size = self.Nb
            self.c_size = 0
            self.K_size = self.NK
            self.a_pieces_fixed = [torch.nn.Parameter(torch.zeros(2, device=DEVICE, dtype=DTYPE))]
            self.b_pieces_fixed = [torch.nn.Parameter(torch.zeros(2, device=DEVICE, dtype=DTYPE))]
            self.c_pieces_fixed = []
            self.K_pieces_fixed = [torch.nn.Parameter(torch.zeros(4, device=DEVICE, dtype=DTYPE))]

        def get_parameters(self):
            return self.a_pieces_fixed, self.b_pieces_fixed, self.c_pieces_fixed, self.K_pieces_fixed

        def _refresh_parameters_from_fixed(self) -> None:
            return None

    controller = object.__new__(EvidenceController)
    controller.base_model = MultiOutputBaseModel()
    controller.device = DEVICE
    controller.optimizer = SimpleNamespace(params=[torch.zeros((), device=DEVICE, dtype=DTYPE)])
    controller.segment_maps = {0: controller._prior_segment_global_map(0)}

    local_vec = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], device=DEVICE, dtype=DTYPE)
    controller._load_segment_local_vec(0, local_vec)

    theta_full = _current_full_parameter_vector(controller.base_model)
    roundtrip = controller._segment_local_vec_from_theta(theta_full, 0)

    torch.testing.assert_close(roundtrip, local_vec, rtol=0.0, atol=0.0)


def test_dense_hessian_evidence_restricts_to_active_parameter_subspace():
    x = torch.tensor(
        [[-1.1], [-0.6], [0.0], [0.8], [1.4]],
        device=DEVICE,
        dtype=DTYPE,
    )
    design = _duplicated_segment_design(x)[0]
    theta_0 = torch.tensor([0.4, -0.7], device=DEVICE, dtype=DTYPE)
    theta_1 = torch.zeros_like(theta_0)
    y = (design @ theta_0).unsqueeze(-1) + torch.tensor(
        [[0.03], [-0.02], [0.04], [-0.01], [0.02]],
        device=DEVICE,
        dtype=DTYPE,
    )
    alpha = 1.3
    H_active = design.mT @ design + alpha * torch.eye(2, device=DEVICE, dtype=DTYPE)
    H_full = torch.zeros(4, 4, device=DEVICE, dtype=DTYPE)
    H_full[:2, :2] = H_active
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=alpha,
        dense_logdet_max=128,
    )

    controller, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_0, theta_1],
        active_segments=[0],
        design_builder=_duplicated_segment_design,
        cfg=cfg,
        normal_matrix=H_full,
        batch_size=len(x),
    )

    metrics = controller.evaluate()
    residual = (design @ theta_0).unsqueeze(-1) - y
    chisq = float(residual.square().sum().item())
    sign_H, logdet_H = torch.linalg.slogdet(H_active)
    assert sign_H.item() > 0.0
    expected = -0.5 * chisq + 0.5 * (2 * math.log(alpha)) - 0.5 * float(logdet_H.item())

    assert metrics["logdet_H_mode"] == "dense_active"
    assert metrics["log_evidence"] == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_redundant_candidate_segment_has_negative_local_evidence_gain():
    x = torch.tensor(
        [[-1.5], [-0.9], [-0.2], [0.4], [1.1], [1.8]],
        device=DEVICE,
        dtype=DTYPE,
    )
    theta_0 = torch.tensor([1.1, -0.35], device=DEVICE, dtype=DTYPE)
    theta_1 = torch.zeros_like(theta_0)
    design = _duplicated_segment_design(x)[0]
    y = (design @ theta_0).unsqueeze(-1)
    cfg = EvidenceConfig(
        enabled=True,
        lambda_patch=0.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        segment_alpha_init=0.8,
        dense_logdet_max=128,
    )

    controller, _, _, _ = _make_controller(
        x=x,
        y=y,
        y_sigma=None,
        theta_by_segment=[theta_0, theta_1],
        active_segments=[0],
        design_builder=_duplicated_segment_design,
        cfg=cfg,
        normal_matrix=torch.eye(4, device=DEVICE, dtype=DTYPE),
        batch_size=2,
    )

    info = controller.segment_local_evidence(1, use_live_state=False)

    assert info["segment"] == 1
    assert info["quad_gain"] == pytest.approx(0.0, abs=1e-12)
    assert info["gain"] < 0.0


def test_predictive_lm_rejects_residual_dependent_robust_scale_in_evidence_mode():
    params = [torch.nn.Parameter(torch.zeros(1, device=DEVICE, dtype=DTYPE))]
    cfg = LMConfig()

    with pytest.raises(ValueError, match="Disable robust_scale"):
        Predictive_LM_Optimizer(
            params,
            [lambda _opt: None],
            cfg=cfg,
            evidence_cfg=EvidenceConfig(enabled=True),
            robust_scale="mad",
        )


def test_predictive_lm_observability_records_structured_snapshot(tmp_path):
    initialize_environment(seed=321)
    device = torch.device("cpu")
    x = torch.randn(12, 2, device=device, dtype=DTYPE)
    y = torch.randn(12, 1, device=device, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 3, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(_opt):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(3),
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dl,
            device=device,
        )

    jsonl_path = tmp_path / "lm_observability.jsonl"
    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=1,
        iter_info=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        observability_enable=True,
        observability_every=1,
        observability_history_max=8,
        observability_jsonl=str(jsonl_path),
        verbose=False,
        val_dataset_check=False,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=1.0e-4,
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
    )

    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory],
        residual_module_factories_val=[seg_factory],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )

    loss, loss_val = opt.step()

    assert math.isfinite(float(loss))
    assert loss_val is not None and math.isfinite(float(loss_val))

    history = opt.state.get("observability_history", None)
    assert isinstance(history, list)
    assert len(history) >= 1

    snap = history[-1]
    assert snap["iter"] == 0
    assert snap["reported_kind"] in {"main", "info", "silent"}
    assert snap["solve"]["lm_strategy"] is not None
    assert snap["solve"]["union_count"] >= 1
    assert "union_solver_modes" in snap["solve"]
    assert snap["evidence"]["enabled"] is True
    assert snap["evidence"]["active_prior_blocks"] >= 1
    assert "canonical_drift_total_mean" in snap["evidence"]
    assert "gauge_drift_balance_mean" in snap["evidence"]
    assert "direct_attempts_total" in snap["predictor"]
    assert "secant" in snap

    with open(jsonl_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert rows
    assert rows[-1]["iter"] == snap["iter"]


def test_predictive_lm_latest_loss_metrics_match_plain_step_outputs():
    initialize_environment(seed=322)
    device = torch.device("cpu")
    x = torch.randn(12, 2, device=device, dtype=DTYPE)
    y = torch.randn(12, 1, device=device, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 3, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(_opt):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(3),
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dl,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=1,
        iter_info=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        verbose=False,
        val_dataset_check=False,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory],
        residual_module_factories_val=[seg_factory],
        cfg=cfg,
    )

    loss, loss_val = opt.step()
    metrics = opt.latest_loss_metrics()

    assert metrics["evidence_active"] is False
    assert metrics["objective_is_augmented"] is False
    assert metrics["train_metric_source"] == "cached_objective"
    assert metrics["val_metric_source"] == "cached_objective"
    assert metrics["train_data_mean_loss"] == pytest.approx(float(loss), rel=1e-12, abs=1e-12)
    assert metrics["val_data_mean_loss"] == pytest.approx(float(loss_val), rel=1e-12, abs=1e-12)
    assert metrics["train_objective"] == pytest.approx(float(loss), rel=1e-12, abs=1e-12)
    assert metrics["val_objective"] == pytest.approx(float(loss_val), rel=1e-12, abs=1e-12)


def test_predictive_lm_latest_loss_metrics_split_evidence_data_from_objective():
    initialize_environment(seed=323)
    device = torch.device("cpu")
    x = torch.randn(12, 2, device=device, dtype=DTYPE)
    y = torch.randn(12, 1, device=device, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 3, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(_opt):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(3),
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dl,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=1,
        iter_info=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        verbose=False,
        val_dataset_check=False,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=1.0e-4,
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory],
        residual_module_factories_val=[seg_factory],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )

    loss, loss_val = opt.step()
    metrics = opt.latest_loss_metrics()

    assert metrics["evidence_active"] is True
    assert metrics["objective_is_augmented"] is True
    assert metrics["train_metric_source"] == "evidence_terms"
    assert metrics["val_metric_source"] == "cached_objective"
    assert metrics["train_data_mean_loss"] is not None
    assert metrics["train_data_sum_loss"] is not None
    assert metrics["val_data_mean_loss"] is not None
    assert metrics["val_data_sum_loss"] is not None
    assert metrics["train_data_sum_loss"] == pytest.approx(
        metrics["train_data_mean_loss"] * metrics["train_n_residuals"],
        rel=1e-10,
        abs=1e-12,
    )
    assert metrics["val_data_sum_loss"] == pytest.approx(float(loss_val), rel=1e-12, abs=1e-12)
    assert metrics["val_data_mean_loss"] == pytest.approx(
        float(loss_val) / float(metrics["val_n_residuals"]),
        rel=1e-10,
        abs=1e-12,
    )
    assert not math.isclose(
        float(loss),
        float(metrics["train_data_mean_loss"]),
        rel_tol=1e-9,
        abs_tol=1e-12,
    )


def test_predictive_lm_objective_terms_ignore_stale_prior_block_scope():
    initialize_environment(seed=323)
    device = torch.device("cpu")
    x = torch.randn(12, 2, device=device, dtype=DTYPE)
    y = torch.randn(12, 1, device=device, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 4, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(_opt):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(4),
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dl,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=1,
        iter_info=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        verbose=False,
        val_dataset_check=False,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        objective_normalization="data_mean",
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=1.0,
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory],
        residual_module_factories_val=[seg_factory],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )

    with torch.no_grad():
        for p in model.parameters():
            p.add_(10.0)

    prior_pr = next(
        pr
        for rm in opt.evidence_controller.evidence_modules
        for pr in rm.providers
        if type(pr).__name__ == "PriorResidualProvider"
    )
    terms_ref = opt.evidence_controller.objective_terms()

    prior_pr.pre_block(
        block={"segments": torch.tensor([0], device=device, dtype=torch.long)},
        theta=None,
    )
    assert prior_pr._active_block is not None

    terms_stale = opt.evidence_controller.objective_terms()

    assert prior_pr._active_block is not None
    assert float(terms_stale["objective_scaled"]) == pytest.approx(
        float(terms_ref["objective_scaled"]), rel=1e-10, abs=1e-12
    )


def test_predictive_lm_secant_observability_records_segment_metrics():
    initialize_environment(seed=654)
    device = torch.device("cpu")
    x = torch.randn(12, 2, device=device, dtype=DTYPE)
    y = torch.randn(12, 1, device=device, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 3, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(_opt):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(3),
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dl,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=1,
        iter_info=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        observability_enable=True,
        observability_every=1,
        observability_history_max=8,
        verbose=False,
        val_dataset_check=False,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory],
        residual_module_factories_val=[seg_factory],
        cfg=cfg,
    )

    P = int(opt.total_parameters)
    step = torch.linspace(1.0, float(P), P, device=device, dtype=DTYPE) * 1e-2
    g_prev = torch.zeros(P, device=device, dtype=DTYPE)
    opt.state["_Aop_unscaled_sum"] = torch.eye(P, device=device, dtype=DTYPE)

    opt._secant_diag_stash_current(step, g_prev)
    opt._secant_diag_finalize_previous(2.0 * step)
    opt.exact_curvature_enable = True
    opt.exact_curvature_mode = "reduced_subspace"
    opt.exact_curvature_max_batches = 2
    opt.state["exact_curvature_last_reason"] = "ready"
    opt.state["exact_curvature_last_info"] = {
        "used": True,
        "provider_candidates": 2,
        "provider_hits": 1,
        "batch_hits": 3,
        "col_count": 4,
        "local_norm": 1.25,
    }
    opt.state["local_subspace_exact_correction_used"] = True
    opt.state["local_subspace_exact_correction_rank"] = 4
    opt.state["local_subspace_exact_correction_shift"] = 1e-6
    opt.state["local_subspace_exact_correction_lift"] = 1e-6
    opt.state["local_subspace_exact_correction_eigmin"] = -0.5
    opt.state["local_subspace_exact_correction_norm"] = 2.5
    opt.state["local_subspace_exact_correction_eta_corr"] = 0.125
    opt.state["local_subspace_exact_correction_eta_step"] = 0.375
    opt.state["local_subspace_exact_correction_eta_step_guard"] = 0.0625
    opt.state["local_subspace_exact_correction_eta_step_corr"] = 0.375
    opt.state["local_subspace_exact_correction_negative_eig_count"] = 2

    snap = opt._build_observability_snapshot(
        it=1,
        chisq=1.0,
        chisq_diff=0.0,
        val_chisq=1.0,
        lam=1.0,
        naccept=1,
        naccept_lin=0,
        naccept_lbfgs=0,
        total_skipped_Quad=0,
        acc_frac=1.0,
        reported_kind="main",
    )

    sec = snap["secant"]
    assert sec["global_mismatch"] == pytest.approx(0.5, rel=1e-9, abs=1e-12)
    assert sec["global_cosine"] == pytest.approx(1.0, rel=1e-9, abs=1e-12)
    assert sec["segment_count"] == 3
    assert set(sec["segment_metrics"].keys()) == {"0", "1", "2"}
    assert len(sec["top_segments"]) >= 1
    exact = snap["exact_curvature"]
    assert exact["enabled"] is True
    assert exact["gate_reason"] == "ready"
    assert exact["secant_gate_enabled"] is True
    assert exact["secant_pairs"] == 1
    assert exact["secant_median_mismatch"] == pytest.approx(0.5, rel=1e-9, abs=1e-12)
    assert exact["secant_median_cosine"] == pytest.approx(1.0, rel=1e-9, abs=1e-12)
    assert exact["assembled"] is True
    assert exact["used"] is True
    assert exact["provider_hits"] == 1
    assert exact["batch_hits"] == 3
    assert exact["column_count"] == 4
    assert exact["local_norm"] == pytest.approx(1.25, rel=1e-12, abs=1e-12)
    assert exact["correction_rank"] == 4
    assert exact["correction_shift"] == pytest.approx(1e-6, rel=1e-12, abs=1e-12)
    assert exact["applied_lift"] == pytest.approx(1e-6, rel=1e-12, abs=1e-12)
    assert exact["correction_eigmin"] == pytest.approx(-0.5, rel=1e-12, abs=1e-12)
    assert exact["correction_norm"] == pytest.approx(2.5, rel=1e-12, abs=1e-12)
    assert exact["eta_corr"] == pytest.approx(0.125, rel=1e-12, abs=1e-12)
    assert exact["eta_step"] == pytest.approx(0.375, rel=1e-12, abs=1e-12)
    assert exact["eta_step_guard"] == pytest.approx(0.0625, rel=1e-12, abs=1e-12)
    assert exact["eta_step_corr"] == pytest.approx(0.375, rel=1e-12, abs=1e-12)
    assert exact["negative_eig_count"] == 2


def test_predictive_lm_secant_tracking_runs_without_observability_when_gate_enabled():
    initialize_environment(seed=655)
    device = torch.device("cpu")
    x = torch.randn(12, 2, device=device, dtype=DTYPE)
    y = torch.randn(12, 1, device=device, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 3, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(_opt):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(3),
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dl,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=1,
        iter_info=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        observability_enable=False,
        lbfgs_warm_enable=True,
        lbfgs_warm_secant_gate_enable=True,
        verbose=False,
        val_dataset_check=False,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory],
        residual_module_factories_val=[seg_factory],
        cfg=cfg,
    )

    P = int(opt.total_parameters)
    step = torch.linspace(1.0, float(P), P, device=device, dtype=DTYPE) * 1e-2
    g_prev = torch.zeros(P, device=device, dtype=DTYPE)
    opt.state["_Aop_unscaled_sum"] = torch.eye(P, device=device, dtype=DTYPE)

    opt._secant_diag_stash_current(step, g_prev)
    opt._secant_diag_finalize_previous(2.0 * step)

    metrics = opt.state.get("secant_metrics_last", None)
    assert isinstance(metrics, dict)
    assert metrics["mismatch"] == pytest.approx(0.5, rel=1e-9, abs=1e-12)
    assert opt.state.get("secant_segment_metrics_last", {}) == {}
    assert opt.state.get("secant_top_segments_last", []) == []
    assert opt.state.get("secant_accept_count_since_reset", 0) == 1
    assert opt.state.get("secant_mismatch_window", []) == pytest.approx([0.5])


def test_predictive_lm_lbfgs_warm_secant_gate_uses_recent_global_history():
    initialize_environment(seed=656)
    device = torch.device("cpu")
    x = torch.randn(12, 2, device=device, dtype=DTYPE)
    y = torch.randn(12, 1, device=device, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 3, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(_opt):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(3),
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dl,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=1,
        iter_info=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        observability_enable=False,
        lbfgs_warm_enable=True,
        lbfgs_warm_secant_gate_enable=True,
        lbfgs_warm_secant_min_pairs=3,
        lbfgs_warm_secant_min_stable_accepts=3,
        lbfgs_warm_secant_mismatch_thresh=0.25,
        lbfgs_warm_secant_cosine_max=0.95,
        lbfgs_warm_secant_dir_curv_mismatch_thresh=0.5,
        lbfgs_warm_secant_reject_gate=2,
        lbfgs_warm_secant_rho_max=0.25,
        verbose=False,
        val_dataset_check=False,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory],
        residual_module_factories_val=[seg_factory],
        cfg=cfg,
    )

    assert opt._lbfgs_warm_secant_gate_ready(lam_increased=True, n_rej=2) is False
    assert opt.state["lbfgs_warm_secant_gate_last_reason"] == "unstable_active_set"

    opt.state["secant_accept_count_since_reset"] = 4
    opt.state["secant_mismatch_window"] = [0.31, 0.28, 0.42]
    opt.state["secant_cosine_window"] = [0.82, 0.88, 0.90]
    opt.state["secant_dir_curv_mismatch_window"] = [0.7, 0.6, 0.8]
    opt.state["last_rho"] = 0.1

    assert opt._lbfgs_warm_secant_gate_ready(lam_increased=True, n_rej=2) is True
    assert opt.state["lbfgs_warm_secant_gate_last_reason"] == "ready"
    assert opt.state["lbfgs_warm_secant_median_mismatch"] == pytest.approx(0.31)


def test_predictive_lm_exact_curvature_secant_gate_blocks_cold_start_until_history_arrives():
    initialize_environment(seed=657)
    device = torch.device("cpu")
    x = torch.randn(12, 2, device=device, dtype=DTYPE)
    y = torch.randn(12, 1, device=device, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 3, 0.1, DTYPE, device,
    ).to(device).to(DTYPE)

    def seg_factory(_opt):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(3),
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dl,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=1,
        iter_info=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        observability_enable=False,
        exact_curvature_enable=True,
        exact_curvature_min_stable_accepts=0,
        exact_curvature_min_lomj=0.0,
        exact_curvature_max_lomj=1e6,
        exact_curvature_secant_gate_enable=True,
        exact_curvature_secant_min_pairs=3,
        exact_curvature_secant_mismatch_thresh=0.25,
        exact_curvature_secant_cosine_max=0.95,
        exact_curvature_secant_dir_curv_mismatch_thresh=0.5,
        verbose=False,
        val_dataset_check=False,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory],
        residual_module_factories_val=[seg_factory],
        cfg=cfg,
    )

    opt.state["lam_over_medJ_alg"] = 1.0
    assert opt._exact_curvature_ready_for_local_subspace(n=int(opt.total_parameters)) is False
    assert opt.state["exact_curvature_last_reason"] == "secant_insufficient_history"
    assert opt.state["exact_curvature_secant_gate_last_reason"] == "insufficient_history"
    assert opt.state["exact_curvature_secant_gate_last_ready"] is False

    opt.state["secant_mismatch_window"] = [0.10, 0.15, 0.20]
    opt.state["secant_cosine_window"] = [0.80, 0.85, 0.90]
    opt.state["secant_dir_curv_mismatch_window"] = [0.70, 0.75, 0.80]
    assert opt._exact_curvature_ready_for_local_subspace(n=int(opt.total_parameters)) is False
    assert opt.state["exact_curvature_last_reason"] == "secant_mismatch_too_small"
    assert opt.state["exact_curvature_secant_gate_last_reason"] == "mismatch_too_small"

    opt.state["secant_mismatch_window"] = [0.31, 0.28, 0.42]
    opt.state["secant_cosine_window"] = [0.82, 0.88, 0.90]
    opt.state["secant_dir_curv_mismatch_window"] = [0.70, 0.60, 0.80]
    assert opt._exact_curvature_ready_for_local_subspace(n=int(opt.total_parameters)) is True
    assert opt.state["exact_curvature_last_reason"] == "ready"
    assert opt.state["exact_curvature_secant_gate_last_reason"] == "ready"
    assert opt.state["exact_curvature_secant_median_mismatch"] == pytest.approx(0.31)


def test_reduced_exact_curvature_assembly_matches_provider_correction():
    initialize_environment(seed=777)
    x = torch.tensor([[0.0], [0.5], [1.0]], device=DEVICE, dtype=DTYPE)
    y = torch.zeros(3, 1, device=DEVICE, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=3, shuffle=False, drop_last=False)

    base_model = ToyBaseModel([[0.5, -0.25]], active_segments=[0])
    quad_vec = torch.tensor([1.0, 2.0], device=DEVICE, dtype=DTYPE)
    provider = ToyNonlinearExactProvider(
        base_model,
        _single_segment_design,
        quad_vec=quad_vec,
        quad_coeff=0.75,
        segments=[0],
    )
    rm = ResidualsModule([provider], dataloader=dl, device=DEVICE, normalization="mean")
    opt = SimpleNamespace(
        residual_modules=[rm],
        provider_offsets=OptimRegistry(),
        total_parameters=provider.num_parameters(),
        device=DEVICE,
        robust_loss=None,
        robust_scale="none",
        robust_c=1.345,
        vtiny=1e-16,
        row_weight_uniform_tol=1e-10,
        _distributed_provider_scale=lambda pr, uses_dataloader=True: 1.0,
    )

    Z = torch.eye(provider.num_parameters(), device=DEVICE, dtype=DTYPE)
    EZ, info = _assemble_reduced_exact_correction_columns(
        opt,
        Z,
        union_amap=torch.arange(provider.num_parameters(), device=DEVICE, dtype=torch.long),
        S_diag_local=None,
        max_batches=1,
    )

    assert info["used"] is True
    cache = provider.build_cache((x, y))
    residual = provider.residuals(cache, (x, y))
    coeff = float(provider.quad_coeff) * float(residual.sum().item()) / float(residual.numel())
    expected = coeff * (torch.outer(quad_vec, quad_vec) @ Z)
    assert torch.allclose(EZ, expected, atol=1e-12, rtol=1e-10)


def test_local_subspace_exact_curvature_changes_reduced_step_when_enabled():
    initialize_environment(seed=778)
    x = torch.tensor([[0.0], [0.5], [1.0]], device=DEVICE, dtype=DTYPE)
    y = torch.zeros(3, 1, device=DEVICE, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=3, shuffle=False, drop_last=False)

    def _make_opt(*, exact_enable: bool):
        base_model = ToyBaseModel([[0.5, -0.25]], active_segments=[0])
        quad_vec = torch.tensor([1.0, 2.0], device=DEVICE, dtype=DTYPE)

        def factory(_opt):
            provider = ToyNonlinearExactProvider(
                base_model,
                _single_segment_design,
                quad_vec=quad_vec,
                quad_coeff=0.75,
                segments=[0],
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[provider],
                dataloader=dl,
                device=DEVICE,
                normalization="mean",
            )

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=1,
            use_backtracking=False,
            use_quadratic_extrapolation=False,
            verbose=False,
            val_dataset_check=False,
            local_manifold_enable=True,
            local_manifold_warmup_iters=0,
            lm_subspace_min_n=1,
            lm_subspace_rank=2,
            lm_subspace_include_grad=True,
            lm_subspace_use_U="never",
            lm_subspace_use_prev=1,
            lm_subspace_tau_c=1.0,
            exact_curvature_enable=exact_enable,
            exact_curvature_max_batches=1,
            exact_curvature_min_stable_accepts=0,
            exact_curvature_min_lomj=0.0,
            exact_curvature_max_lomj=1e6,
            exact_curvature_secant_gate_enable=False,
        )
        opt = Predictive_LM_Optimizer(
            list(base_model.parameters()),
            [factory],
            residual_module_factories_val=[factory],
            cfg=cfg,
        )
        opt.state["iter"] = 10
        opt.state["lam_over_medJ_alg"] = 1.0
        opt.state["secant_accept_count_since_reset"] = 10
        opt.state["h_prev"] = torch.tensor([0.0, 1.0], device=DEVICE, dtype=DTYPE)
        opt._blocks_current = [(DenseMatOp(torch.eye(2, device=DEVICE, dtype=DTYPE)), torch.arange(2, device=DEVICE, dtype=torch.long))]
        return opt

    g = torch.tensor([1.0, 0.2], device=DEVICE, dtype=DTYPE)
    D_lm = torch.ones_like(g)
    Aop = DenseMatOp(torch.eye(2, device=DEVICE, dtype=DTYPE))

    opt_plain = _make_opt(exact_enable=False)
    out_plain = opt_plain._try_local_subspace_solve(
        Aop_unscaled=Aop,
        Aop_scaled=Aop,
        g_scaled=g,
        g_unscaled=g,
        S_diag=None,
        D_lm=D_lm,
        lam=0.1,
        schur_base=None,
    )
    assert out_plain is not None

    opt_exact = _make_opt(exact_enable=True)
    out_exact = opt_exact._try_local_subspace_solve(
        Aop_unscaled=Aop,
        Aop_scaled=Aop,
        g_scaled=g,
        g_unscaled=g,
        S_diag=None,
        D_lm=D_lm,
        lam=0.1,
        schur_base=None,
    )
    assert out_exact is not None
    assert bool(opt_exact.state.get("local_subspace_exact_correction_used", False)) is True
    assert torch.allclose(out_plain[0], out_exact[0], atol=1e-12, rtol=1e-10) is False
    assert math.isfinite(float(opt_exact.state.get("local_subspace_exact_correction_eta_corr", float("nan"))))
    assert float(opt_exact.state.get("local_subspace_exact_correction_eta_corr", 0.0)) > 0.0
    assert math.isfinite(float(opt_exact.state.get("local_subspace_exact_correction_eta_step", float("nan"))))
    assert float(opt_exact.state.get("local_subspace_exact_correction_eta_step", 0.0)) > 0.0
    assert math.isfinite(float(opt_exact.state.get("local_subspace_exact_correction_eta_step_guard", float("nan"))))
    assert float(opt_exact.state.get("local_subspace_exact_correction_eta_step_guard", 0.0)) >= 0.0
    assert math.isfinite(float(opt_exact.state.get("local_subspace_exact_correction_eta_step_corr", float("nan"))))
    assert float(opt_exact.state.get("local_subspace_exact_correction_eta_step_corr", 0.0)) > 0.0
    assert opt_exact.state.get("local_subspace_exact_correction_eta_step") == pytest.approx(
        opt_exact.state.get("local_subspace_exact_correction_eta_step_corr"),
        rel=1e-12,
        abs=1e-12,
    )
    assert int(opt_exact.state.get("local_subspace_exact_correction_negative_eig_count", -1)) >= 0
    assert math.isfinite(float(opt_exact.state.get("local_subspace_exact_correction_lift", float("nan"))))


def test_predictive_lm_exact_curvature_response_sketch_reassembles_final_basis():
    initialize_environment(seed=658)
    device = torch.device("cpu")
    x = torch.randn(12, 2, device=device, dtype=DTYPE)
    y = torch.randn(12, 1, device=device, dtype=DTYPE)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = ToyBaseModel([[0.5, -0.25]], active_segments=[0])

    def factory(_opt):
        provider = ToyNonlinearExactProvider(
            model,
            _single_segment_design,
            quad_vec=torch.tensor([0.0, 1.0], device=DEVICE, dtype=DTYPE),
            quad_coeff=0.75,
            segments=[0],
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[provider],
            dataloader=dl,
            device=DEVICE,
            normalization="mean",
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        verbose=False,
        val_dataset_check=False,
        local_manifold_enable=True,
        local_manifold_warmup_iters=0,
        lm_subspace_min_n=1,
        lm_subspace_rank=2,
        lm_subspace_include_grad=True,
        lm_subspace_use_U="never",
        lm_subspace_use_prev=1,
        lm_subspace_tau_c=1.0,
        exact_curvature_enable=True,
        exact_curvature_max_batches=1,
        exact_curvature_min_stable_accepts=0,
        exact_curvature_min_lomj=0.0,
        exact_curvature_max_lomj=1e6,
        exact_curvature_secant_gate_enable=False,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [factory],
        residual_module_factories_val=[factory],
        cfg=cfg,
    )
    opt.state["iter"] = 10
    opt.state["lam_over_medJ_alg"] = 1.0
    opt.state["secant_accept_count_since_reset"] = 10
    opt.state["h_prev"] = torch.tensor([0.0, 1.0], device=DEVICE, dtype=DTYPE)
    opt._blocks_current = [
        (
            DenseMatOp(torch.eye(2, device=DEVICE, dtype=DTYPE)),
            torch.arange(2, device=DEVICE, dtype=torch.long),
        )
    ]
    opt.exact_curvature_probe_cols = 2

    import nestynet.optimizer.predictive_lm.linalg as lm_linalg

    original = lm_linalg._assemble_reduced_exact_correction_columns
    calls = []

    def _probe_exact(_self, Z, **_kwargs):
        calls.append(Z.detach().clone())
        if len(calls) == 1:
            eye = torch.eye(int(Z.shape[0]), int(Z.shape[1]), device=Z.device, dtype=Z.dtype)
            return eye, {"used": True, "reason": "probe", "provider_hits": 1, "sentinel": "probe"}
        return 0.1 * Z.clone(), {"used": True, "reason": "final", "provider_hits": 1, "sentinel": "final"}

    lm_linalg._assemble_reduced_exact_correction_columns = _probe_exact
    try:
        g = torch.tensor([1.0, 0.2], device=DEVICE, dtype=DTYPE)
        D_lm = torch.ones_like(g)
        Aop = DenseMatOp(torch.eye(2, device=DEVICE, dtype=DTYPE))
        out = opt._try_local_subspace_solve(
            Aop_unscaled=Aop,
            Aop_scaled=Aop,
            g_scaled=g,
            g_unscaled=g,
            S_diag=None,
            D_lm=D_lm,
            lam=0.1,
            schur_base=None,
        )
    finally:
        lm_linalg._assemble_reduced_exact_correction_columns = original

    assert out is not None
    info = dict(opt.state.get("exact_curvature_last_info", {}) or {})
    assert info.get("used") is True
    assert info.get("sentinel") == "final"
    assert info.get("basis_source") == "exact_augmented"
    assert int(info.get("response_rank", 0) or 0) >= 1
    assert len(calls) == 2
    assert torch.allclose(calls[0], calls[1], atol=1e-12, rtol=1e-10) is False
    assert math.isfinite(float(opt.state.get("local_subspace_exact_correction_eta_omega", float("nan"))))
    assert float(opt.state.get("local_subspace_exact_correction_eta_omega", 0.0)) > 0.0
    assert math.isfinite(float(opt.state.get("local_subspace_exact_correction_beta_blind", float("nan"))))
    assert float(opt.state.get("local_subspace_exact_correction_beta_blind", 0.0)) >= 0.0


def test_predictive_lm_exact_curvature_sketch_only_uses_guard_without_correction():
    x = torch.linspace(-0.75, 0.75, 12, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    y = 0.5 * x.square() - 0.25 * x
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=False, drop_last=False)

    model = ToyBaseModel([[0.5, -0.25]], active_segments=[0])

    def factory(_opt):
        provider = ToyNonlinearExactProvider(
            model,
            _single_segment_design,
            quad_vec=torch.tensor([0.0, 1.0], device=DEVICE, dtype=DTYPE),
            quad_coeff=0.75,
            segments=[0],
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[provider],
            dataloader=dl,
            device=DEVICE,
            normalization="mean",
        )

    cfg = LMConfig(
        LM_strategy="direct_solve",
        verbose=False,
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        val_dataset_check=False,
        direct_predictor_enable=False,
        local_manifold_enable=True,
        local_manifold_warmup_iters=0,
        lm_subspace_min_n=1,
        lm_subspace_rank=2,
        lm_subspace_include_grad=True,
        lm_subspace_use_U="never",
        lm_subspace_use_prev=1,
        lm_subspace_tau_c=1.0,
        exact_curvature_enable=True,
        exact_curvature_apply_correction=False,
        exact_curvature_probe_cols=1,
        exact_curvature_max_batches=1,
        exact_curvature_min_stable_accepts=0,
        exact_curvature_min_lomj=0.0,
        exact_curvature_max_lomj=1e6,
        exact_curvature_secant_gate_enable=False,
    )
    opt = Predictive_LM_Optimizer(
        list(model.parameters()),
        [factory],
        residual_module_factories_val=[factory],
        cfg=cfg,
    )
    opt.state["iter"] = 10
    opt.state["lam_over_medJ_alg"] = 1.0
    opt.state["secant_accept_count_since_reset"] = 10
    opt.state["h_prev"] = torch.tensor([0.0, 1.0], device=DEVICE, dtype=DTYPE)
    opt._blocks_current = [
        (
            DenseMatOp(torch.eye(2, device=DEVICE, dtype=DTYPE)),
            torch.arange(2, device=DEVICE, dtype=torch.long),
        )
    ]

    import nestynet.optimizer.predictive_lm.linalg as lm_linalg

    original = lm_linalg._assemble_reduced_exact_correction_columns
    calls = []

    def _probe_exact(_self, Z, **_kwargs):
        calls.append(Z.detach().clone())
        return torch.eye(int(Z.shape[0]), int(Z.shape[1]), device=Z.device, dtype=Z.dtype), {
            "used": True,
            "reason": "probe",
            "provider_hits": 1,
        }

    lm_linalg._assemble_reduced_exact_correction_columns = _probe_exact
    try:
        g = torch.tensor([1.0, 0.2], device=DEVICE, dtype=DTYPE)
        D_lm = torch.ones_like(g)
        Aop = DenseMatOp(torch.eye(2, device=DEVICE, dtype=DTYPE))
        out = opt._try_local_subspace_solve(
            Aop_unscaled=Aop,
            Aop_scaled=Aop,
            g_scaled=g,
            g_unscaled=g,
            S_diag=None,
            D_lm=D_lm,
            lam=0.1,
            schur_base=None,
        )
    finally:
        lm_linalg._assemble_reduced_exact_correction_columns = original

    assert out is not None
    info = dict(opt.state.get("exact_curvature_last_info", {}) or {})
    assert info.get("correction_enabled") is False
    assert info.get("basis_source") == "exact_augmented"
    assert int(info.get("response_rank", 0) or 0) >= 1
    assert len(calls) == 1
    assert bool(opt.state.get("local_subspace_exact_correction_used", True)) is False
    assert math.isfinite(float(opt.state.get("local_subspace_exact_correction_eta_step_guard", float("nan"))))
    assert float(opt.state.get("local_subspace_exact_correction_eta_step_guard", 0.0)) >= 0.0


def test_predictive_lm_observability_reset_iter_clears_transient_local_flags():
    opt = _make_tiny_duffing_dssa_optimizer(exact_enable=True, secant_gate_enable=False)
    opt.state["direct_pred_used"] = True
    opt.state["direct_pred_relres"] = 0.1
    opt.state["direct_pred_tau"] = 0.2
    opt.state["direct_pred_relres_euclid"] = 0.3
    opt.state["direct_pred_tau_legacy"] = 0.4
    opt.state["direct_pred_relres_minv"] = 0.5
    opt.state["direct_pred_tau_eff"] = 0.6
    opt.state["direct_pred_kappa_target"] = 3.0
    opt.state["direct_pred_gn_decrease"] = 1.0
    opt.state["direct_pred_lm_decrease"] = 0.75
    opt.state["direct_pred_validation"] = "both"
    opt.state["direct_pred_r"] = 3
    opt.state["local_subspace_used"] = True
    opt.state["local_subspace_dim"] = 4
    opt.state["local_subspace_relres"] = 1e-3
    opt.state["local_subspace_tau"] = 0.4
    opt.state["local_subspace_components"] = "g'+E"
    opt.state["local_subspace_basis_source"] = "heuristic"
    opt.state["exact_curvature_last_info"] = {"used": True, "provider_hits": 1}
    opt.state["local_subspace_exact_correction_used"] = True
    opt.state["local_subspace_exact_correction_rank"] = 4
    opt.state["local_subspace_exact_correction_norm"] = 1.5
    opt.state["local_subspace_exact_correction_eta_corr"] = 0.25
    opt.state["local_subspace_exact_correction_eta_step_guard"] = 0.75
    opt.state["local_subspace_exact_correction_eta_step_corr"] = 0.5
    opt.state["local_subspace_exact_correction_eta_omega"] = 0.125
    opt.state["local_subspace_exact_correction_beta_blind"] = 0.875
    opt.state["local_subspace_exact_correction_eta_cross"] = 0.0625
    opt.state["local_subspace_exact_response_rank"] = 2
    opt.state["local_subspace_exact_correction_negative_eig_count"] = 2
    opt.state["local_subspace_exact_correction_lift"] = 1e-6

    opt._observability_reset_iter()

    assert bool(opt.state.get("direct_pred_used", True)) is False
    assert opt.state.get("direct_pred_relres", 1.0) is None
    assert opt.state.get("direct_pred_tau", 1.0) is None
    assert opt.state.get("direct_pred_relres_euclid", 1.0) is None
    assert opt.state.get("direct_pred_tau_legacy", 1.0) is None
    assert opt.state.get("direct_pred_relres_minv", 1.0) is None
    assert opt.state.get("direct_pred_tau_eff", 1.0) is None
    assert opt.state.get("direct_pred_kappa_target", 1.0) is None
    assert opt.state.get("direct_pred_gn_decrease", 1.0) is None
    assert opt.state.get("direct_pred_lm_decrease", 1.0) is None
    assert opt.state.get("direct_pred_validation", "bad") is None
    assert int(opt.state.get("direct_pred_r", -1)) == 0
    assert bool(opt.state.get("local_subspace_used", True)) is False
    assert int(opt.state.get("local_subspace_dim", -1)) == 0
    assert opt.state.get("local_subspace_relres", 1.0) is None
    assert opt.state.get("local_subspace_tau", 1.0) is None
    assert opt.state.get("local_subspace_components", "bad") is None
    assert opt.state.get("local_subspace_basis_source", "bad") is None
    assert opt.state.get("exact_curvature_last_info", "bad") is None
    assert bool(opt.state.get("local_subspace_exact_correction_used", True)) is False
    assert int(opt.state.get("local_subspace_exact_correction_rank", -1)) == 0
    assert opt.state.get("local_subspace_exact_correction_norm", 1.0) is None
    assert opt.state.get("local_subspace_exact_correction_eta_corr", 1.0) is None
    assert opt.state.get("local_subspace_exact_correction_eta_step_guard", 1.0) is None
    assert opt.state.get("local_subspace_exact_correction_eta_step_corr", 1.0) is None
    assert opt.state.get("local_subspace_exact_correction_eta_omega", 1.0) is None
    assert opt.state.get("local_subspace_exact_correction_beta_blind", 1.0) is None
    assert opt.state.get("local_subspace_exact_correction_eta_cross", 1.0) is None
    assert int(opt.state.get("local_subspace_exact_response_rank", -1)) == 0
    assert int(opt.state.get("local_subspace_exact_correction_negative_eig_count", -1)) == 0
    assert opt.state.get("local_subspace_exact_correction_lift", 1.0) is None


def test_tiny_duffing_live_exact_assembly_matches_direct_helper_for_same_basis():
    opt = _make_tiny_duffing_dssa_optimizer(exact_enable=True, secant_gate_enable=False)
    out = opt.step()

    assert out is not None
    g_scaled = opt.state.get("_last_g_scaled", None)
    S_diag = opt.state.get("_last_S_diag", None)
    amap_union = opt.state.get("last_bucket_amap", None)
    assert torch.is_tensor(g_scaled)
    assert torch.is_tensor(amap_union)

    Z, basis_meta = opt._build_local_subspace_basis(
        g_scaled=g_scaled,
        S_diag=S_diag,
        amap_union=amap_union,
    )
    assert torch.is_tensor(Z)
    assert int(Z.shape[0]) == int(g_scaled.numel())

    EZ_live, info_live = opt._assemble_local_exact_for_basis(
        Z=Z,
        S_diag=S_diag,
        amap_union=amap_union,
        basis_source=str(basis_meta.get("basis_source", "heuristic")),
        precomputed_exact_EZ=basis_meta.get("precomputed_exact_EZ", None),
        precomputed_exact_info=basis_meta.get("precomputed_exact_info", None),
        update_state=False,
    )
    EZ_ref, info_ref = _assemble_reduced_exact_correction_columns(
        opt,
        Z,
        union_amap=amap_union,
        S_diag_local=S_diag,
        max_batches=getattr(opt, "exact_curvature_max_batches", 1),
    )

    assert torch.is_tensor(EZ_live)
    assert torch.is_tensor(EZ_ref)
    assert EZ_live.shape == EZ_ref.shape
    assert torch.allclose(EZ_live, EZ_ref, atol=1e-12, rtol=1e-10)
    assert int(info_live.get("provider_hits", 0) or 0) == int(info_ref.get("provider_hits", 0) or 0)
    assert int(info_live.get("batch_hits", 0) or 0) == int(info_ref.get("batch_hits", 0) or 0)
    assert info_live.get("basis_source") == basis_meta.get("basis_source")


def test_tiny_duffing_exact_assembly_matches_inside_no_grad():
    opt = _make_tiny_duffing_dssa_optimizer(exact_enable=True, secant_gate_enable=False)
    out = opt.step()

    assert out is not None
    g_scaled = opt.state.get("_last_g_scaled", None)
    S_diag = opt.state.get("_last_S_diag", None)
    amap_union = opt.state.get("last_bucket_amap", None)
    assert torch.is_tensor(g_scaled)
    assert torch.is_tensor(amap_union)

    Z = opt._exact_curvature_probe_basis(
        n=int(g_scaled.numel()),
        r_probe=2,
        dtype=g_scaled.dtype,
        device=g_scaled.device,
    )
    assert torch.is_tensor(Z)

    EZ_ref, info_ref = _assemble_reduced_exact_correction_columns(
        opt,
        Z,
        union_amap=amap_union,
        S_diag_local=S_diag,
        max_batches=getattr(opt, "exact_curvature_max_batches", 1),
    )
    with torch.no_grad():
        EZ_nograd, info_nograd = _assemble_reduced_exact_correction_columns(
            opt,
            Z,
            union_amap=amap_union,
            S_diag_local=S_diag,
            max_batches=getattr(opt, "exact_curvature_max_batches", 1),
        )

    assert torch.is_tensor(EZ_ref)
    assert torch.is_tensor(EZ_nograd)
    assert float(EZ_ref.norm().item()) > 0.0
    assert EZ_ref.shape == EZ_nograd.shape
    assert torch.allclose(EZ_ref, EZ_nograd, atol=1e-12, rtol=1e-10)
    assert int(info_ref.get("provider_hits", 0) or 0) == int(info_nograd.get("provider_hits", 0) or 0)
    assert int(info_ref.get("batch_hits", 0) or 0) == int(info_nograd.get("batch_hits", 0) or 0)


class _PriorDecayController:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def apply_prior_decay_schedule(self, iteration: int, *, sync: bool = True) -> bool:
        del sync
        self.calls.append(int(iteration))
        return True


class _PriorDecayLogger:
    def warning(self, msg: str) -> None:
        del msg


class _PriorDecayHarness(LMCoreMixin):
    def __init__(self) -> None:
        self.state = {"chisq_old": 123.0}
        self.evidence_controller = _PriorDecayController()
        self.gauge_controller = None
        self.residual_modules = [object()]
        self.residual_modules_val = None
        self.logger = _PriorDecayLogger()
        self.timing_profile_enable = False

    def soft_reset(self) -> None:
        self.state["soft_reset_called"] = True

    def _loss_cache_reset_iter(self) -> None:
        self.state["loss_cache_reset_called"] = True

    def accum_f_sq(self, modules, p):
        del modules, p
        return torch.tensor(10.0, dtype=DTYPE)


def test_evidence_prior_decay_recompute_preserves_report_baseline():
    harness = _PriorDecayHarness()
    f_sq, fval_sq = harness._apply_evidence_prior_decay_for_iter(400, torch.zeros(1, dtype=DTYPE))

    assert fval_sq is None
    assert torch.is_tensor(f_sq)
    assert float(f_sq.item()) == pytest.approx(10.0)
    assert harness.state["chisq"] == pytest.approx(10.0)
    assert harness.state["f_sq"].item() == pytest.approx(10.0)
    assert harness.state["chisq_old"] == pytest.approx(123.0)
    assert harness.state["evidence_prior_decay_recomputed_objective_iter"] == 400


def _capability_refused(obj, name):
    """A cache-sensitive capability is safe if it is absent (guard raised) or
    resolves to the LAProvider Protocol stub, which returns None ("capability
    unavailable") and never reaches the wrapped model."""
    attr = getattr(obj, name, None)
    if attr is None:
        return True
    return getattr(attr, "__qualname__", "").startswith("LAProvider.")


def test_prior_provider_does_not_delegate_batched_kernel_capabilities():
    """Regression: the segment-prior provider's __getattr__ delegated the
    wrapped model's batched-kernel capability probes (normal_matvec and the
    f0deacc normal_matvec_accepts_composite_cache flag), so MatFreeJTJ's fast
    path handed the segment-prior cache to the dual adaptor's kernel, which
    reads cache['stage0'] -> KeyError.  Capability probes must fail on the
    provider; benign delegation must keep working."""
    initialize_environment(seed=7)
    device = torch.device("cpu")
    stage0_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 3, 2, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    stage1_model = nestynet.nets.NestyNet_Model(
        "G_Model", 3, 1, 2, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    stage0 = nestynet.adaptors.SegmentedAdaptor(
        stage0_model, segments=torch.arange(2, device=device)
    )
    stage1 = nestynet.adaptors.SegmentedAdaptor(
        stage1_model, segments=torch.arange(2, device=device)
    )
    dual = nestynet.adaptors.DualSegmentedAdaptor(stage0, stage1)

    # The wrapped dual genuinely advertises the composite-cache kernel...
    assert getattr(dual, "normal_matvec_accepts_composite_cache", False) is True
    assert callable(getattr(dual, "normal_matvec", None))

    P = int(dual.num_parameters())
    pr = PriorResidualProvider(
        dual,
        segment_maps={0: torch.arange(P, device=device)},
        alpha_getter=lambda seg: 1.0,
        center_getter=lambda seg: _current_full_parameter_vector(dual).detach(),
        scale_diag_getter=lambda seg: torch.ones(P, device=device, dtype=DTYPE),
        active_segments_getter=lambda: [0],
    )

    # ...but the prior provider must not report ANY of the cache-sensitive
    # family as its own: scalar/batched normal kernels, the multi-direction
    # jvp/vjp kernels (probed by MatFreeJTJ.matmat), their capability flags,
    # and the SPLA surface.
    for capability in (
        "normal_matvec",
        "normal_matmat",
        "normal_matvec_accepts_composite_cache",
        "normal_matmat_accepts_composite_cache",
        "jvp_multi",
        "vjp_multi",
        "jvp_multi_accepts_composite_cache",
        "vjp_multi_accepts_composite_cache",
        "selected_normal",
        "segment_block_normal",
        "normal_equations",
        "jacobian",
        "spla_normal_matmat",
        "spla_selected_normal",
        "spla_hinge_columns",
    ):
        assert _capability_refused(pr, capability), capability

    # Its own linear-algebra surface and benign delegation keep working.
    assert pr.num_parameters() == P
    assert callable(pr.jvp) and callable(pr.vjp)
    assert pr.base_models() != []

    # The patch provider wraps models the same way and needs the same guard.
    op_row = SparseRowOperator.from_rows(
        [
            (
                torch.tensor([0, 1], device=device, dtype=torch.long),
                torch.tensor([1.0, -1.0], device=device, dtype=DTYPE),
            )
        ],
        num_cols=4,
        device=device,
        dtype=DTYPE,
    )
    x_toy = torch.linspace(-1.0, 1.0, 4, device=device, dtype=DTYPE).unsqueeze(-1)
    y_toy = torch.zeros(4, 1, device=device, dtype=DTYPE)
    patch = PatchResidualProvider(
        dual,
        operator=op_row,
        family="mean",
        full_data=(x_toy, y_toy, None),
        lambda_getter=lambda name: 1.0,
    )
    for capability in (
        "normal_matvec",
        "normal_matmat",
        "jvp_multi",
        "vjp_multi",
        "jvp_multi_accepts_composite_cache",
        "normal_matvec_accepts_composite_cache",
        "selected_normal",
        "segment_block_normal",
        "normal_equations",
        "jacobian",
        "spla_normal_matmat",
    ):
        assert _capability_refused(patch, capability), capability
    assert callable(patch.jvp) and callable(patch.vjp)

    # STRUCTURAL invariant: every cache-first callable on the wrapped adaptor
    # classes must be either part of the providers' own surface or refused.
    # This is what keeps the guard from silently falling behind the adaptors.
    from nestynet.adaptors._capability_guard import cache_first_adaptor_capabilities

    derived = cache_first_adaptor_capabilities()
    assert {"jacobian", "selected_normal", "normal_equations"} <= derived
    for provider_obj, provider_cls in ((pr, PriorResidualProvider), (patch, PatchResidualProvider)):
        own = set(provider_cls.__dict__)
        for name in sorted(derived):
            if name in own:
                continue
            assert _capability_refused(provider_obj, name), (
                f"{provider_cls.__name__} delegates cache-first capability {name!r}"
            )


def test_dual_evidence_matfree_step_survives_prior_blocks():
    """Regression: an LM step with evidence segment priors on a DUAL model
    under LM_strategy='matfree' raised KeyError('stage0') because the prior
    residual block's operator was routed into the dual adaptor's batched
    normal kernel with the segment-prior cache.  The step must complete and
    produce a finite loss via the provider's own jvp/vjp."""
    initialize_environment(seed=11)
    device = torch.device("cpu")
    stage0_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 2, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    stage1_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 2, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    stage0 = nestynet.adaptors.SegmentedAdaptor(
        stage0_model, segments=torch.arange(2, device=device)
    )
    stage1 = nestynet.adaptors.SegmentedAdaptor(
        stage1_model, segments=torch.arange(2, device=device)
    )
    dual = nestynet.adaptors.DualSegmentedAdaptor(stage0, stage1)

    x_train = torch.linspace(-1.0, 1.0, 16, device=device, dtype=DTYPE).unsqueeze(-1)
    y_train = torch.exp(-x_train.square())
    dl_train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=16,
        shuffle=False,
        drop_last=False,
    )

    def seg_factory(_opt):
        return nestynet.optimizer.ResidualsModule(
            providers=[dual],
            dataloader=dl_train,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="matfree",
        spla_enable=False,
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        use_geodesic_acceleration=False,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        patch_include_mean=False,
        patch_include_slope=False,
        patch_include_quad=False,
        lambda_patch=0.0,
        segment_alpha_init=1.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        prior_anchor_mode="live",
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
    )
    opt = Predictive_LM_Optimizer(
        list(dual.parameters()),
        [seg_factory],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )
    loss, val = opt.step()
    assert math.isfinite(float(loss))


def test_prior_provider_matmat_uses_own_kernels_on_dual(  # the matmat hole
):
    """Regression (second hole): MatFreeJTJ.matmat probed jvp_multi /
    vjp_multi and their composite-cache flags THROUGH the prior provider's
    delegation, pairing the dual adaptor's multi-direction kernels with the
    segment-prior cache -> KeyError('stage0').  matmat must fall through to
    the provider's own jvp/vjp column loop."""
    from nestynet.optimizer.gauss_newton_ops import MatFreeJTJ

    initialize_environment(seed=5)
    device = torch.device("cpu")
    stage0_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 2, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    stage1_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 2, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    stage0 = nestynet.adaptors.SegmentedAdaptor(
        stage0_model, segments=torch.arange(2, device=device)
    )
    stage1 = nestynet.adaptors.SegmentedAdaptor(
        stage1_model, segments=torch.arange(2, device=device)
    )
    dual = nestynet.adaptors.DualSegmentedAdaptor(stage0, stage1)
    P = int(dual.num_parameters())
    pr = PriorResidualProvider(
        dual,
        segment_maps={0: torch.arange(P, device=device)},
        alpha_getter=lambda seg: 1.0,
        center_getter=lambda seg: torch.zeros(P, device=device, dtype=DTYPE),
        scale_diag_getter=lambda seg: torch.ones(P, device=device, dtype=DTYPE),
        active_segments_getter=lambda: [0],
    )
    cache = pr.build_cache(None)
    op = MatFreeJTJ(cache, pr, pr.residuals_lm, None)
    V = torch.randn(P, 3, device=device, dtype=DTYPE)
    out = op.matmat(V)
    assert out.shape == (P, 3)
    assert torch.isfinite(out).all()
    # Sanity: matches the column-by-column matvec route exactly.
    ref = torch.stack([op.matvec(V[:, j]) for j in range(3)], dim=1)
    torch.testing.assert_close(out, ref)


def test_dual_evidence_default_spla_step_keeps_nystrom_honest():
    """Regression (Paul's finding): under the DEFAULT automatic SPLA/Nystrom
    configuration the delegated multi-direction kernels made Nystrom catch
    KeyError('stage0') internally and record
    nystrom_fallback_reason='internal_error:KeyError' -- the step completed
    but dual evidence refits silently lost their acceleration.  With the
    guard, no internal_error fallback may be recorded."""
    initialize_environment(seed=13)
    device = torch.device("cpu")
    stage0_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 2, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    stage1_model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, 2, 0.1, DTYPE, device, seg_width=1
    ).to(device).to(DTYPE)
    stage0 = nestynet.adaptors.SegmentedAdaptor(
        stage0_model, segments=torch.arange(2, device=device)
    )
    stage1 = nestynet.adaptors.SegmentedAdaptor(
        stage1_model, segments=torch.arange(2, device=device)
    )
    dual = nestynet.adaptors.DualSegmentedAdaptor(stage0, stage1)

    x_train = torch.linspace(-1.0, 1.0, 16, device=device, dtype=DTYPE).unsqueeze(-1)
    y_train = torch.exp(-x_train.square())
    dl_train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=16,
        shuffle=False,
        drop_last=False,
    )

    def seg_factory(_opt):
        return nestynet.optimizer.ResidualsModule(
            providers=[dual],
            dataloader=dl_train,
            device=device,
        )

    cfg = LMConfig(
        LM_strategy="matfree",
        max_iter=1,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        use_geodesic_acceleration=False,
    )
    evidence_cfg = EvidenceConfig(
        enabled=True,
        patch_include_mean=False,
        patch_include_slope=False,
        patch_include_quad=False,
        lambda_patch=0.0,
        segment_alpha_init=1.0,
        prior_rel_scale=0.0,
        prior_abs_scale=1.0,
        prior_anchor_mode="live",
        update_alpha_every_accepted=0,
        dense_logdet_max=64,
    )
    opt = Predictive_LM_Optimizer(
        list(dual.parameters()),
        [seg_factory],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )
    loss, _val = opt.step()
    assert math.isfinite(float(loss))
    reason = str(opt.state.get("nystrom_fallback_reason") or "")
    assert not reason.startswith("internal_error"), reason
    # And Nystrom must have genuinely engaged, not been skipped: the counters
    # record a successful fresh direct attempt on this fixture.
    counters = dict(opt.state.get("nystrom_counters") or {})
    assert counters.get("direct_ok_fresh", 0) >= 1, counters
