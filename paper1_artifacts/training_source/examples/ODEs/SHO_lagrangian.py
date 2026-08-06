# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
# ruff: noqa: E402, I001

"""
Simple Harmonic Oscillator (SHO) Lagrangian demo for users.

This example intentionally uses a canonical, interpretable architecture:

    L(q, v) = 0.5 * v^2 - V(q)

Only V(q) is learned. The kinetic term is fixed exactly, which avoids common
gauge/pathology directions and produces a robust beginner-friendly demo.

Outputs:
1) rollout accuracy metrics (1-step and multi-step)
2) potential recovery metrics
3) a 2-panel plot:
   - q(t): true vs predicted rollout
   - V(q): true vs learned potential
"""

import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

def configure_runtime_caches():
    cache_root = os.path.join(os.path.dirname(__file__), ".runtime_cache")
    mpl_dir = os.path.join(cache_root, "mpl")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


configure_runtime_caches()

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover - optional dependency handling
    plt = None
    PLOT_IMPORT_ERROR = exc
else:
    PLOT_IMPORT_ERROR = None

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.adaptors import DynamicsSequentialAdaptor, LagrangianStepAdaptor, SegmentedAdaptor
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _finite_float_or_none(value):
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _finite_int_or_none(value):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _last_or_none(values):
    return None if not values else values[-1]


def _max_or_none(values):
    return None if not values else max(values)


class PotentialOnlyLagrangian(torch.nn.Module):
    """
    Provider implementing:
        L(q,v) = 0.5*mass_coeff*v^2 - V(q)

    with exact analytic derivatives assembled from one 1D SegmentedAdaptor
    for V(q).
    """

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
        if isinstance(data, (tuple, list)):
            if len(data) >= 2:
                return data[0], data[1]
            raise ValueError("data must include at least (x, y)")
        raise TypeError("data must be tuple/list")

    @staticmethod
    def _as_bxp(J):
        if J.dim() == 3:
            # [B,1,P] -> [B,P] for single-output providers
            return J[:, 0, :]
        return J

    @staticmethod
    def _ostp_cols_to_tsop(J, provider):
        """
        SegmentedAdaptor analytic derivatives are in OSTP order; optimizer
        parameter vectors here follow TSOP tensor order. Reindex columns.
        """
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
        q, cV = self._build_potential_cache(x)
        v = x[:, 1:2]

        V = cV.get("f", self._pot_provider(q))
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

        dV_dq = self._pot_provider.grad(cV).squeeze(1)  # [B,1]

        grad_q = -dV_dq
        grad_v = self.mass_coeff * x[:, 1:2]
        g = torch.cat((grad_q, grad_v), dim=1)  # [B,2]
        return g.unsqueeze(1)  # [B,1,2]

    def grad_grad(self, cache_or_x):
        if isinstance(cache_or_x, dict):
            x = cache_or_x["x"]
            cV = cache_or_x.get("cache_V")
            if cV is None:
                _, cV = self._build_potential_cache(x)
        else:
            x = cache_or_x
            _, cV = self._build_potential_cache(x)

        d2V = self._pot_provider.grad_grad(cV).squeeze(1)  # [B,1,1]

        B = x.size(0)
        H = x.new_zeros(B, 1, 2, 2)
        H[:, 0, 0, 0] = -d2V[:, 0, 0]
        H[:, 0, 1, 1] = self.mass_coeff
        return H

    def grad_analytic_jacobian(self, cache_or_x, segments=None):
        if isinstance(cache_or_x, dict):
            x = cache_or_x["x"]
            cV = cache_or_x.get("cache_V")
            if cV is None:
                _, cV = self._build_potential_cache(x)
        else:
            x = cache_or_x
            _, cV = self._build_potential_cache(x)

        JV = self._pot_provider.grad_analytic_jacobian(
            cV, getattr(self._pot_provider, "segments", None)
        )
        JV = self._ostp_cols_to_tsop(JV, self._pot_provider)
        if JV.dim() == 3:
            JV = JV.unsqueeze(1)

        B = x.size(0)
        PV = JV.size(-1)
        J = x.new_zeros(B, 1, 2, PV)
        # d(grad_q)/dtheta_V = -d(dV/dq)/dtheta_V
        J[:, 0, 0, :] = -JV[:, 0, 0, :]
        # grad_v has no parameter dependence in this architecture
        return J

    def jacobian(self, cache, out_dim=None):
        cV = cache["cache_V"]
        JV_res = self._as_bxp(self._pot_provider.jacobian(cV, out_dim=0))
        JV_res = self._ostp_cols_to_tsop(JV_res, self._pot_provider)

        # residual r = y - (T - V) = y - T + V
        # -> dr/dtheta_V = +dV/dtheta_V = -JV_res
        Jr = -JV_res
        if out_dim is None:
            return Jr.unsqueeze(1)
        return Jr


def true_step(z, k_true, dt):
    q = z[:, 0:1]
    v = z[:, 1:2]
    acc = -k_true * q
    v_n = v + dt * acc
    q_n = q + dt * v_n
    return torch.cat((q_n, v_n), dim=1)


def true_multi_step(z, n_steps, k_true, dt):
    for _ in range(n_steps):
        z = true_step(z, k_true, dt)
    return z


def model_multi_step(step_model, z, n_steps):
    for _ in range(n_steps):
        z = step_model(z)
    return z


def rollout(step_model, z0, n_steps, k_true, dt):
    z_true = z0.clone()
    z_pred = z0.clone()
    tr_true = [z_true[0].detach().cpu()]
    tr_pred = [z_pred[0].detach().cpu()]
    with torch.no_grad():
        for _ in range(n_steps):
            z_true = true_step(z_true, k_true, dt)
            z_pred = step_model(z_pred)
            tr_true.append(z_true[0].detach().cpu())
            tr_pred.append(z_pred[0].detach().cpu())
    tr_true = torch.stack(tr_true, dim=0)
    tr_pred = torch.stack(tr_pred, dim=0)
    return tr_true, tr_pred


def _symmetrize_projection(W):
    return 0.5 * (W + W.transpose(-1, -2))


def _projected_trace_with_graph(model, z, Q, out_dim):
    with torch.enable_grad():
        z_req = z.detach().requires_grad_(True)
        f = model(z_req)[:, out_dim : out_dim + 1]
        f_sum = f.sum()
        if not f_sum.requires_grad:
            return torch.zeros(z.shape[0], 1, dtype=z.dtype, device=z.device)

        g = torch.autograd.grad(
            f_sum,
            z_req,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if g is None:
            g = torch.zeros_like(z_req)

        if Q.dim() == 4:
            Q_use = Q[:, out_dim] if Q.size(1) != 1 else Q[:, 0]
        else:
            Q_use = Q

        F = torch.einsum("bji,bj->bi", Q_use, g)
        div_terms = []
        for i in range(z.shape[1]):
            Fi_sum = F[:, i].sum()
            if not Fi_sum.requires_grad:
                div_terms.append(torch.zeros(z.shape[0], dtype=z.dtype, device=z.device))
                continue
            dFi_dz = torch.autograd.grad(
                Fi_sum,
                z_req,
                create_graph=False,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if dFi_dz is None:
                dFi_dz = torch.zeros_like(z_req)
            div_terms.append(dFi_dz[:, i])

        return torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)


def _projected_trace_all_with_graph(model, z, Q):
    rows = [_projected_trace_with_graph(model, z, Q, out_dim) for out_dim in range(model(z[:1]).shape[1])]
    return torch.cat(rows, dim=1)


def _time_eval(fn, repeats, *, dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    out = None
    for _ in range(repeats):
        out = fn()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return out, (time.perf_counter() - t0) / max(1, repeats)


def _probe_states(k_true, dt, count, *, dev):
    torch.manual_seed(1234)
    z = 1.5 * torch.randn(count, 2, dtype=torch.float64, device=dev)
    states = [z]
    for _ in range(3):
        z = true_step(z, k_true, dt)
        states.append(z)
    return torch.cat(states, dim=0)


def _report_trace_audit(name, model, z_probe, repeats, *, dev):
    y0 = torch.zeros_like(model(z_probe))

    for projection_mode in ("3d", "4d"):
        torch.manual_seed(2027 if projection_mode == "3d" else 2028)
        if projection_mode == "3d":
            W = torch.randn(z_probe.shape[0], z_probe.shape[1], z_probe.shape[1], dtype=z_probe.dtype, device=dev)
        else:
            W = torch.randn(
                z_probe.shape[0],
                model(z_probe[:1]).shape[1],
                z_probe.shape[1],
                z_probe.shape[1],
                dtype=z_probe.dtype,
                device=dev,
            )
        W = _symmetrize_projection(W)

        def eval_exact():
            cache = model.build_cache((z_probe, y0))
            cache["trace_projection"] = W
            return model.grad_grad_trace_from_cache(cache, out_dim=None).detach()

        def eval_ref():
            return _projected_trace_all_with_graph(model, z_probe, W).detach()

        exact, t_exact = _time_eval(eval_exact, repeats, dev=dev)
        ref, t_ref = _time_eval(eval_ref, 1, dev=dev)
        diff = exact - ref
        abs_max = diff.abs().max().item()
        abs_rms = torch.sqrt(diff.square().mean()).item()
        ref_rms = torch.sqrt(ref.square().mean()).item()
        rel_rms = abs_rms / max(ref_rms, 1e-16)
        speedup = t_ref / max(t_exact, 1e-16)
        print(
            f"[trace-audit:{name}] mode={projection_mode}  "
            f"abs_max={abs_max:.3e}  abs_rms={abs_rms:.3e}  rel_rms={rel_rms:.3e}  "
            f"exact={1e3*t_exact:.2f} ms  autograd={1e3*t_ref:.2f} ms  speedup={speedup:.2f}x"
        )


def run_trace_audit(step, lag, k_true, dt):
    probe_batch = int(os.environ.get("SHO_TRACE_AUDIT_BATCH", "24"))
    dyn_steps = int(os.environ.get("SHO_TRACE_AUDIT_DYN_STEPS", "8"))
    timing_repeats = int(os.environ.get("SHO_TRACE_AUDIT_REPEATS", "5"))

    z_probe = _probe_states(k_true, dt, probe_batch, dev=device)
    print("-" * 60)
    print("Projected-trace scientific audit")
    print(f"probe states = {z_probe.shape[0]}  (batch={probe_batch}, rollout depth=4)")
    if not step._has_exact_stage_trace():
        print("Note: this demo uses a custom potential-only lagrangian wrapper,")
        print("so the audit below exercises the fallback projected-trace path,")
        print("not the generic exact SegmentedAdaptor lagrangian fast path.")
    _report_trace_audit("lag-step", step, z_probe, timing_repeats, dev=device)

    dyn_stages = [
        LagrangianStepAdaptor(
            lag,
            dt,
            trainable=(i == 0),
            add_kinetic_energy=False,
            reg_M=0.0,
            reg_Hvq=0.0,
        )
        for i in range(dyn_steps)
    ]
    dyn = DynamicsSequentialAdaptor(*dyn_stages).to(device)
    _report_trace_audit("dyn-seq", dyn, z_probe[:probe_batch], timing_repeats, dev=device)
    print("-" * 60)


def run_sho_lagrangian_experiment(
    *,
    k_true=4.0,
    dt=1e-2,
    N_steps_val=50,
    plot_steps=300,
    num_segments=16,
    max_iter=250,
    N_samples=4096,
    model_scale_V=0.12,
    use_zero_anchor=True,
    plot_path=None,
    show_plot=False,
    run_trace_science_audit=False,
    exact_curvature_enable=False,
    local_manifold_enable=True,
    local_manifold_warmup_iters=0,
    lm_subspace_min_n=128,
    lm_subspace_rank=16,
    exact_curvature_max_batches=1,
    exact_curvature_min_stable_accepts=3,
    exact_curvature_min_lomj=1e-4,
    exact_curvature_max_lomj=1e3,
    exact_curvature_eig_floor_rel=1e-8,
    exact_curvature_shift_rel=1e-8,
    direct_predictor_enable=True,
    model_seed=2,
    data_seed=42,
    lm_verbose=True,
    iter_info=25,
    save_plot=True,
):
    k_true = float(k_true)
    dt = float(dt)
    N_steps_val = int(N_steps_val)
    plot_steps = int(plot_steps)
    num_segments = int(num_segments)
    max_iter = int(max_iter)
    N_samples = int(N_samples)
    model_scale_V = float(model_scale_V)
    use_zero_anchor = bool(use_zero_anchor)
    show_plot = bool(show_plot)
    run_trace_science_audit = bool(run_trace_science_audit)
    exact_curvature_enable = bool(exact_curvature_enable)
    local_manifold_enable = bool(local_manifold_enable)
    local_manifold_warmup_iters = int(local_manifold_warmup_iters)
    lm_subspace_min_n = int(lm_subspace_min_n)
    lm_subspace_rank = int(lm_subspace_rank)
    exact_curvature_max_batches = int(exact_curvature_max_batches)
    exact_curvature_min_stable_accepts = int(exact_curvature_min_stable_accepts)
    exact_curvature_min_lomj = float(exact_curvature_min_lomj)
    exact_curvature_max_lomj = float(exact_curvature_max_lomj)
    exact_curvature_eig_floor_rel = float(exact_curvature_eig_floor_rel)
    exact_curvature_shift_rel = float(exact_curvature_shift_rel)
    direct_predictor_enable = bool(direct_predictor_enable)
    model_seed = int(model_seed)
    data_seed = int(data_seed)
    lm_verbose = bool(lm_verbose)
    iter_info = int(iter_info)
    save_plot = bool(save_plot)

    g_model_name = "G_Model_ZeroAtOrigin" if use_zero_anchor else "G_Model"
    if plot_path is None:
        plot_path = os.path.join(os.path.dirname(__file__), "SHO_lagrangian_plot.png")

    if lm_verbose:
        print(f"Using device: {device}")
        print("-" * 60)
        print("Canonical SHO Lagrangian demo")
        print(f"k_true = {k_true}")
        print(f"dt = {dt}")
        print(f"num_segments = {num_segments}")
        print(f"samples = {N_samples}")
        print(f"model_seed = {model_seed}")
        print(f"data_seed = {data_seed}")
        print(f"model V = {g_model_name}, scale={model_scale_V}")
        print("Architecture: L = 0.5*v^2 - V(q)")
        print("Kinetic term fixed exactly; only V(q) is learned.")
        print(
            "Exact Curvature: "
            f"{'enabled' if exact_curvature_enable else 'disabled'}"
        )
        if exact_curvature_enable:
            print(
                f"local manifold warmup={local_manifold_warmup_iters}, "
                f"lm_subspace_min_n={lm_subspace_min_n}, rank={lm_subspace_rank}, "
                f"stable_accepts={exact_curvature_min_stable_accepts}, "
                f"max_batches={exact_curvature_max_batches}"
            )
        print("-" * 60)

    torch.manual_seed(model_seed)
    net_V = nestynet.nets.NestyNet_Model(
        g_model_name,
        Nout_size=1,
        Nx_size=1,
        num_segments=num_segments,
        model_scale=model_scale_V,
        dtype=torch.float64,
        device=device,
    ).to(device)

    pot = SegmentedAdaptor(net_V, segments=torch.arange(num_segments, device=device))
    lag = PotentialOnlyLagrangian(pot, mass_coeff=1.0)
    step = LagrangianStepAdaptor(
        lag,
        dt,
        trainable=True,
        add_kinetic_energy=False,  # kinetic baseline is explicit in lag.forward()
        reg_M=0.0,
        reg_Hvq=0.0,
    )

    if lm_verbose:
        print(f"V parameters: {pot.num_parameters()}")
        print(f"Total trainable parameters: {step.num_parameters()}")
        print("-" * 60)

    torch.manual_seed(data_seed)
    z0 = 2.0 * torch.randn(N_samples, 2, dtype=torch.float64, device=device)
    zT = true_step(z0, k_true, dt)
    loader = DataLoader(TensorDataset(z0, zT), batch_size=N_samples, shuffle=False)

    resmods_factory = lambda _: ResidualsModule([step], loader, device)
    cfg = LMConfig(
        verbose=lm_verbose,
        iter_info=iter_info,
        LM_strategy="direct_solve",
        max_iter=max_iter,
        chisq_tol=1e-20,
        max_lam_at_cap_rejects=20,
        direct_predictor_enable=direct_predictor_enable,
        local_manifold_enable=local_manifold_enable,
        local_manifold_warmup_iters=local_manifold_warmup_iters,
        lm_subspace_min_n=lm_subspace_min_n,
        lm_subspace_rank=lm_subspace_rank,
        exact_curvature_enable=exact_curvature_enable,
        exact_curvature_max_batches=exact_curvature_max_batches,
        exact_curvature_min_stable_accepts=exact_curvature_min_stable_accepts,
        exact_curvature_min_lomj=exact_curvature_min_lomj,
        exact_curvature_max_lomj=exact_curvature_max_lomj,
        exact_curvature_eig_floor_rel=exact_curvature_eig_floor_rel,
        exact_curvature_shift_rel=exact_curvature_shift_rel,
    )
    opt = Predictive_LM_Optimizer(step.parameters(), [resmods_factory], cfg=cfg)

    if lm_verbose:
        print("Starting optimization...")
        print("=" * 60)
    exact_assembled_hits = 0
    exact_accepted_hits = 0
    exact_assembled_iters = []
    exact_accepted_iters = []
    exact_eta_corr_assembled = []
    exact_eta_corr_accepted = []
    exact_eta_step_assembled = []
    exact_eta_step_accepted = []
    exact_negative_eig_count_assembled = []
    exact_negative_eig_count_accepted = []
    exact_applied_lift_assembled = []
    exact_applied_lift_accepted = []
    exact_reasons = {}
    last = (None, None)
    halt_epoch = None
    t0 = time.perf_counter()
    for epoch in range(max_iter):
        last = opt.step()
        reason = str(opt.state.get("exact_curvature_last_reason", "n/a"))
        exact_reasons[reason] = 1 + int(exact_reasons.get(reason, 0))
        if bool(opt.state.get("local_subspace_exact_correction_used", False)):
            exact_assembled_hits += 1
            exact_assembled_iters.append(int(epoch))
            eta_corr = _finite_float_or_none(opt.state.get("local_subspace_exact_correction_eta_corr", None))
            eta_step = _finite_float_or_none(opt.state.get("local_subspace_exact_correction_eta_step", None))
            negative_eig_count = _finite_int_or_none(
                opt.state.get("local_subspace_exact_correction_negative_eig_count", None)
            )
            applied_lift = _finite_float_or_none(opt.state.get("local_subspace_exact_correction_lift", None))
            if eta_corr is not None:
                exact_eta_corr_assembled.append(float(eta_corr))
            if eta_step is not None:
                exact_eta_step_assembled.append(float(eta_step))
            if negative_eig_count is not None:
                exact_negative_eig_count_assembled.append(int(negative_eig_count))
            if applied_lift is not None:
                exact_applied_lift_assembled.append(float(applied_lift))
            if bool(opt.state.get("local_subspace_used", False)):
                exact_accepted_hits += 1
                exact_accepted_iters.append(int(epoch))
                if eta_corr is not None:
                    exact_eta_corr_accepted.append(float(eta_corr))
                if eta_step is not None:
                    exact_eta_step_accepted.append(float(eta_step))
                if negative_eig_count is not None:
                    exact_negative_eig_count_accepted.append(int(negative_eig_count))
                if applied_lift is not None:
                    exact_applied_lift_accepted.append(float(applied_lift))
        if opt.state.get("halt", False):
            halt_epoch = int(epoch)
            if lm_verbose:
                print(f"Optimization halted at epoch {epoch}")
            break
    elapsed = time.perf_counter() - t0
    if lm_verbose:
        print("=" * 60)
    if exact_curvature_enable and lm_verbose:
        info = opt.state.get("exact_curvature_last_info", {}) or {}
        print(
            "Exact-curvature summary: "
            f"assembled={exact_assembled_hits}, "
            f"accepted={exact_accepted_hits}, "
            f"local_subspace_success={int(opt.state.get('lm_subspace_success', 0) or 0)}/"
            f"{int(opt.state.get('lm_subspace_attempts', 0) or 0)}, "
            f"last_reason={opt.state.get('exact_curvature_last_reason', 'n/a')}, "
            f"last_provider_hits={info.get('provider_hits', 0)}, "
            f"last_batch_hits={info.get('batch_hits', 0)}"
        )
        if exact_assembled_iters:
            print(
                "Exact-curvature assembled iterations: "
                f"{exact_assembled_iters[:12]}{'...' if len(exact_assembled_iters) > 12 else ''}"
            )
        else:
            print("Exact-curvature assembled iterations: none")
        if exact_accepted_iters:
            print(
                "Exact-curvature accepted iterations: "
                f"{exact_accepted_iters[:12]}{'...' if len(exact_accepted_iters) > 12 else ''}"
            )
        else:
            print("Exact-curvature accepted iterations: none")
        print(f"Exact-curvature reasons: {exact_reasons}")

    with torch.no_grad():
        z_pred_1 = step(z0)
        mse_1 = ((z_pred_1 - zT) ** 2).mean().item()
        if lm_verbose:
            print(f"1-step MSE: {mse_1:.3e}")

    zT_val = true_multi_step(z0, N_steps_val, k_true, dt)
    with torch.no_grad():
        z_pred_val = model_multi_step(step, z0, N_steps_val)
        mse_val = ((z_pred_val - zT_val) ** 2).mean().item()
        if lm_verbose:
            print(f"{N_steps_val}-step MSE: {mse_val:.3e}")

    with torch.no_grad():
        q_grid = torch.linspace(-2, 2, 401, dtype=torch.float64, device=device).unsqueeze(1)
        V_pred = pot(q_grid).squeeze(-1)
        V_true = 0.5 * k_true * q_grid.squeeze(-1).square()
        V_mse_abs = ((V_pred - V_true) ** 2).mean().item()

        # Centered metric is robust to additive-gauge differences when using G_Model.
        V_pred_c = V_pred - V_pred.mean()
        V_true_c = V_true - V_true.mean()
        V_mse_centered = ((V_pred_c - V_true_c) ** 2).mean().item()

        Q, VV = torch.meshgrid(
            torch.linspace(-2, 2, 81, dtype=torch.float64, device=device),
            torch.linspace(-2, 2, 81, dtype=torch.float64, device=device),
            indexing="ij",
        )
        qv = torch.stack((Q.reshape(-1), VV.reshape(-1)), dim=1)
        c = lag.build_cache((qv, torch.zeros(qv.size(0), 1, dtype=qv.dtype, device=qv.device)))
        H = lag.grad_grad(c).squeeze(1)
        hvq_rms = torch.sqrt((H[:, 1, 0].square()).mean()).item()
        mass_err_rms = torch.sqrt(((H[:, 1, 1] - 1.0).square()).mean()).item()

        if lm_verbose:
            print(f"V(q) MSE (absolute): {V_mse_abs:.3e}")
            print(f"V(q) MSE (centered): {V_mse_centered:.3e}")
            print(f"H_vq RMS (should be 0 by construction): {hvq_rms:.3e}")
            print(f"Mass error RMS |d2L/dv2 - 1|: {mass_err_rms:.3e}")

    if run_trace_science_audit:
        run_trace_audit(step, lag, k_true, dt)

    plot_saved = False
    if save_plot:
        if plt is None:
            if lm_verbose:
                print(f"Plot skipped: matplotlib unavailable ({PLOT_IMPORT_ERROR})")
        else:
            z0_plot = torch.tensor([[1.5, 0.0]], dtype=torch.float64, device=device)
            tr_true, tr_pred = rollout(step, z0_plot, plot_steps, k_true, dt)

            t = dt * torch.arange(plot_steps + 1, dtype=torch.float64).numpy()
            q_true = tr_true[:, 0].numpy()
            q_pred = tr_pred[:, 0].numpy()
            q_plot = q_grid.squeeze(-1).detach().cpu().numpy()
            V_true_plot = V_true.detach().cpu().numpy()
            V_pred_plot = V_pred.detach().cpu().numpy()

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

            axes[0].plot(t, q_true, color="#0b3c5d", linewidth=2.2, label="True q(t)")
            axes[0].plot(t, q_pred, color="#e76f51", linestyle="--", linewidth=2.0, label="Predicted q(t)")
            axes[0].set_title("Rollout (single initial condition)")
            axes[0].set_xlabel("time")
            axes[0].set_ylabel("q")
            axes[0].grid(alpha=0.25)
            axes[0].legend()

            axes[1].plot(q_plot, V_true_plot, color="#0b3c5d", linewidth=2.2, label="True V(q)")
            axes[1].plot(q_plot, V_pred_plot, color="#e76f51", linestyle="--", linewidth=2.0, label="Learned V(q)")
            axes[1].set_title("Potential Recovery")
            axes[1].set_xlabel("q")
            axes[1].set_ylabel("V(q)")
            axes[1].grid(alpha=0.25)
            axes[1].legend()

            fig.suptitle(
                f"SHO Lagrangian Demo: L=0.5*v^2-V(q) | 1-step MSE={mse_1:.2e}, {N_steps_val}-step MSE={mse_val:.2e}",
                fontsize=11,
            )

            out_dir = os.path.dirname(plot_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            fig.savefig(plot_path, dpi=160)
            plot_saved = True
            if lm_verbose:
                print(f"Saved plot: {plot_path}")

            if show_plot:
                plt.show()
            else:
                plt.close(fig)

    info = opt.state.get("exact_curvature_last_info", {}) or {}
    return {
        "k_true": k_true,
        "dt": dt,
        "num_segments": num_segments,
        "n_samples": N_samples,
        "model_scale_V": model_scale_V,
        "use_zero_anchor": use_zero_anchor,
        "model_seed": model_seed,
        "data_seed": data_seed,
        "exact_curvature_enable": exact_curvature_enable,
        "elapsed_sec": float(elapsed),
        "halt_epoch": halt_epoch,
        "train_loss": None if last[0] is None else float(last[0]),
        "val_loss": None if last[1] is None else float(last[1]),
        "step1_mse": float(mse_1),
        "multi_step_mse": float(mse_val),
        "multi_step_horizon": int(N_steps_val),
        "V_mse_absolute": float(V_mse_abs),
        "V_mse_centered": float(V_mse_centered),
        "hvq_rms": float(hvq_rms),
        "mass_err_rms": float(mass_err_rms),
        "exact_assembled_hits": int(exact_assembled_hits),
        "exact_accepted_hits": int(exact_accepted_hits),
        "exact_assembled_iters": [int(x) for x in exact_assembled_iters],
        "exact_accepted_iters": [int(x) for x in exact_accepted_iters],
        "exact_reasons": {str(k): int(v) for k, v in exact_reasons.items()},
        "exact_last_reason": str(opt.state.get("exact_curvature_last_reason", "n/a")),
        "exact_last_provider_hits": int(info.get("provider_hits", 0) or 0),
        "exact_last_batch_hits": int(info.get("batch_hits", 0) or 0),
        "exact_last_local_norm": None if info.get("local_norm", None) is None else float(info.get("local_norm")),
        "exact_last_used": bool(opt.state.get("local_subspace_exact_correction_used", False)),
        "exact_correction_rank_last": int(opt.state.get("local_subspace_exact_correction_rank", 0) or 0),
        "exact_correction_norm_last": (
            None
            if opt.state.get("local_subspace_exact_correction_norm", None) is None
            else float(opt.state.get("local_subspace_exact_correction_norm"))
        ),
        "exact_eta_corr_last_assembled": _last_or_none(exact_eta_corr_assembled),
        "exact_eta_corr_last_accepted": _last_or_none(exact_eta_corr_accepted),
        "exact_eta_corr_max_assembled": _max_or_none(exact_eta_corr_assembled),
        "exact_eta_corr_max_accepted": _max_or_none(exact_eta_corr_accepted),
        "exact_eta_step_last_assembled": _last_or_none(exact_eta_step_assembled),
        "exact_eta_step_last_accepted": _last_or_none(exact_eta_step_accepted),
        "exact_eta_step_max_assembled": _max_or_none(exact_eta_step_assembled),
        "exact_eta_step_max_accepted": _max_or_none(exact_eta_step_accepted),
        "exact_negative_eig_count_last_assembled": _last_or_none(exact_negative_eig_count_assembled),
        "exact_negative_eig_count_last_accepted": _last_or_none(exact_negative_eig_count_accepted),
        "exact_negative_eig_count_max_assembled": _max_or_none(exact_negative_eig_count_assembled),
        "exact_negative_eig_count_max_accepted": _max_or_none(exact_negative_eig_count_accepted),
        "exact_applied_lift_last_assembled": _last_or_none(exact_applied_lift_assembled),
        "exact_applied_lift_last_accepted": _last_or_none(exact_applied_lift_accepted),
        "exact_applied_lift_max_assembled": _max_or_none(exact_applied_lift_assembled),
        "exact_applied_lift_max_accepted": _max_or_none(exact_applied_lift_accepted),
        "lm_subspace_attempts": int(opt.state.get("lm_subspace_attempts", 0) or 0),
        "lm_subspace_success": int(opt.state.get("lm_subspace_success", 0) or 0),
        "lm_strategy_last": opt.state.get("lm_strategy_last", None),
        "plot_saved": bool(plot_saved),
        "plot_path": plot_path,
    }


def main():
    result = run_sho_lagrangian_experiment(
        k_true=float(os.environ.get("SHO_K", "4.0")),
        dt=float(os.environ.get("SHO_DT", "1e-2")),
        N_steps_val=int(os.environ.get("SHO_VAL_STEPS", "50")),
        plot_steps=int(os.environ.get("SHO_PLOT_STEPS", "300")),
        num_segments=int(os.environ.get("SHO_NUM_SEGMENTS", "16")),
        max_iter=int(os.environ.get("SHO_MAX_ITER", "250")),
        N_samples=int(os.environ.get("SHO_NSAMPLES", "4096")),
        model_scale_V=float(os.environ.get("SHO_MODEL_SCALE_V", "0.12")),
        use_zero_anchor=os.environ.get("SHO_USE_G_ZERO_ANCHOR", "1") == "1",
        plot_path=os.environ.get(
            "SHO_PLOT_PATH",
            os.path.join(os.path.dirname(__file__), "SHO_lagrangian_plot.png"),
        ),
        show_plot=os.environ.get("SHO_SHOW_PLOT", "0") == "1",
        run_trace_science_audit=os.environ.get("SHO_TRACE_AUDIT", "0") == "1",
        exact_curvature_enable=os.environ.get("SHO_EXACT_CURVATURE", "0") == "1",
        local_manifold_enable=os.environ.get("SHO_LOCAL_MANIFOLD_ENABLE", "1") == "1",
        local_manifold_warmup_iters=int(os.environ.get("SHO_LOCAL_MANIFOLD_WARMUP_ITERS", "0")),
        lm_subspace_min_n=int(os.environ.get("SHO_LM_SUBSPACE_MIN_N", "128")),
        lm_subspace_rank=int(os.environ.get("SHO_LM_SUBSPACE_RANK", "16")),
        exact_curvature_max_batches=int(os.environ.get("SHO_EXACT_CURVATURE_MAX_BATCHES", "1")),
        exact_curvature_min_stable_accepts=int(os.environ.get("SHO_EXACT_CURVATURE_MIN_STABLE_ACCEPTS", "3")),
        exact_curvature_min_lomj=float(os.environ.get("SHO_EXACT_CURVATURE_MIN_LOMJ", "1e-4")),
        exact_curvature_max_lomj=float(os.environ.get("SHO_EXACT_CURVATURE_MAX_LOMJ", "1e3")),
        exact_curvature_eig_floor_rel=float(os.environ.get("SHO_EXACT_CURVATURE_EIG_FLOOR_REL", "1e-8")),
        exact_curvature_shift_rel=float(os.environ.get("SHO_EXACT_CURVATURE_SHIFT_REL", "1e-8")),
        direct_predictor_enable=os.environ.get("SHO_DIRECT_PREDICTOR_ENABLE", "1") == "1",
        model_seed=int(os.environ.get("SHO_MODEL_SEED", "2")),
        data_seed=int(os.environ.get("SHO_DATA_SEED", "42")),
        lm_verbose=True,
        iter_info=25,
        save_plot=True,
    )
    return result


if __name__ == "__main__":
    main()
