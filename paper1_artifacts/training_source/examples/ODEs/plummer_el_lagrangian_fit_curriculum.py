# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Plummer orbit fitting with Euler-Lagrange constrained dynamics in NestyNet.

This example keeps the physics structure explicit:
    L(q, v) = 0.5 * |v|^2 - V(r),  r = sqrt(x^2 + y^2 + r_soft^2)

where V(r) is represented by a 1D segmented model and lifted to 2D.
Trajectory fitting is done through LagrangianStepAdaptor, so accelerations
are always derived from Euler-Lagrange equations.

What this demonstrates:
1) constrained function learning (learn V only, fixed kinetic term)
2) integration capabilities (multi-step prefix-supervised fit plus long rollouts)
3) action-form diagnostics (int p.dq, int p_r dr + int p_phi dphi, int H dt)
"""

import math
import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.adaptors import LagrangianStepAdaptor, SegmentedAdaptor
from nestynet.adaptors.dynamics_adaptors import DynamicsStageSequentialAdaptor as DSSA
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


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


def getenv_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def getenv_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def plummer_potential(q: torch.Tensor, gm: float, soft_b: float) -> torch.Tensor:
    r2 = (q * q).sum(dim=-1)
    return -gm / torch.sqrt(r2 + soft_b * soft_b)


def plummer_grad_v(q: torch.Tensor, gm: float, soft_b: float) -> torch.Tensor:
    r2 = (q * q).sum(dim=-1)
    denom = torch.pow(r2 + soft_b * soft_b, 1.5).unsqueeze(-1)
    return gm * q / denom


def true_acc(q: torch.Tensor, gm: float, soft_b: float) -> torch.Tensor:
    return -plummer_grad_v(q, gm, soft_b)


COEF = [
    0.5153528374311229364,
    -0.085782019412973646,
    0.4415830236164665242,
    0.1288461583653841854,
]


def propagate_suzuki(z: torch.Tensor, dt_step: float, sub_steps: int, gm: float, soft_b: float) -> torch.Tensor:
    h = dt_step / float(sub_steps)
    z = z.clone()
    for _ in range(sub_steps):
        for c in COEF:
            q, v = z[..., :2], z[..., 2:]
            v = v + 0.5 * c * h * true_acc(q, gm, soft_b)
            q = q + c * h * v
            v = v + 0.5 * c * h * true_acc(q, gm, soft_b)
            z = torch.cat((q, v), dim=-1)
    return z


def true_multi_step(z: torch.Tensor, n_steps: int, dt_step: float, sub_steps: int, gm: float, soft_b: float):
    for _ in range(n_steps):
        z = propagate_suzuki(z, dt_step, sub_steps, gm, soft_b)
    return z


@torch.no_grad()
def rollout_true(z0: torch.Tensor, n_steps: int, dt_step: float, sub_steps: int, gm: float, soft_b: float):
    z = z0.clone()
    seq = [z.clone()]
    for _ in range(n_steps):
        z = propagate_suzuki(z, dt_step, sub_steps, gm, soft_b)
        seq.append(z.clone())
    return torch.stack(seq, dim=1)


@torch.no_grad()
def teacher_rollout(
    z0: torch.Tensor, dt_step: float, n_steps: int, sub_steps: int, gm: float, soft_b: float
):
    z = z0.clone()
    seq = []
    for _ in range(n_steps):
        z = propagate_suzuki(z, dt_step, sub_steps, gm, soft_b)
        seq.append(z.clone())
    return torch.stack(seq, dim=1)


@torch.no_grad()
def rollout_model_one_step_dssa(model, z0: torch.Tensor, n_steps: int):
    prev_active = getattr(model, "_N_active", None)
    model.set_active_steps(1)
    z = z0.clone()
    seq = [z.clone()]
    for _ in range(n_steps):
        z = model(z)
        seq.append(z.clone())
    if prev_active is not None:
        model.set_active_steps(prev_active)
    return torch.stack(seq, dim=1)


def prefix_residual_mse(model, z0, y_seq):
    with torch.no_grad():
        cache = model.build_cache((z0, y_seq))
        r = model.residuals(cache)
        return float((r * r).mean())


def clone_state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def restore_state(module, snapshot):
    module.load_state_dict(snapshot, strict=True)


def make_step_schedule(final_steps: int, schedule_env: str):
    if final_steps < 1:
        raise ValueError("PLFC_STEPS must be >= 1.")
    if schedule_env.strip():
        vals = [int(s.strip()) for s in schedule_env.split(",") if s.strip()]
        if not vals:
            raise ValueError("PLFC_STEP_SCHEDULE was provided but empty after parsing.")
        vals = sorted(set(vals))
        if vals[-1] != final_steps:
            vals.append(final_steps)
    else:
        vals = [1]
        k = 1
        while k < final_steps:
            k = min(final_steps, 2 * k)
            if k != vals[-1]:
                vals.append(k)
    if vals[0] != 1:
        vals = [1] + vals
    if vals[-1] != final_steps:
        vals.append(final_steps)
    vals = sorted(set(vals))
    return vals


def sample_ic(
    n_samples: int,
    gm: float,
    soft_b: float,
    r_min: float,
    r_max: float,
    tangential_jitter: float,
    radial_jitter: float,
    device: torch.device,
):
    r = torch.empty(n_samples, dtype=torch.float64, device=device).uniform_(r_min, r_max)
    phi = torch.empty(n_samples, dtype=torch.float64, device=device).uniform_(0.0, 2.0 * math.pi)
    er = torch.stack((torch.cos(phi), torch.sin(phi)), dim=1)
    et = torch.stack((-torch.sin(phi), torch.cos(phi)), dim=1)
    pos = r.unsqueeze(1) * er

    vcirc = torch.sqrt(gm * r * r / torch.pow(r * r + soft_b * soft_b, 1.5))
    vt = vcirc * (
        1.0 + torch.empty(n_samples, dtype=torch.float64, device=device).uniform_(-tangential_jitter, tangential_jitter)
    )
    vr = vcirc * torch.empty(n_samples, dtype=torch.float64, device=device).uniform_(-radial_jitter, radial_jitter)
    vel = vt.unsqueeze(1) * et + vr.unsqueeze(1) * er
    return torch.cat((pos, vel), dim=1)


def unwrap_angle(phi: torch.Tensor) -> torch.Tensor:
    d = phi[1:] - phi[:-1]
    d = (d + math.pi) % (2.0 * math.pi) - math.pi
    out = torch.empty_like(phi)
    out[0] = phi[0]
    out[1:] = phi[0] + torch.cumsum(d, dim=0)
    return out


def action_components(q: torch.Tensor, v: torch.Tensor, dt_step: float, potential_fn):
    pot = potential_fn(q)
    kin = 0.5 * (v * v).sum(dim=-1)
    ham = kin + pot
    lag = kin - pot

    dq = q[1:] - q[:-1]
    p_mid = 0.5 * (v[1:] + v[:-1])
    w_cart_steps = (p_mid * dq).sum(dim=-1)
    w_cart = float(w_cart_steps.sum())

    r = torch.sqrt((q * q).sum(dim=-1).clamp_min(1e-16))
    pr = (q * v).sum(dim=-1) / r
    phi = unwrap_angle(torch.atan2(q[:, 1], q[:, 0]))
    lz = q[:, 0] * v[:, 1] - q[:, 1] * v[:, 0]
    dr = r[1:] - r[:-1]
    dphi = phi[1:] - phi[:-1]
    pr_mid = 0.5 * (pr[1:] + pr[:-1])
    lz_mid = 0.5 * (lz[1:] + lz[:-1])

    w_r_steps = pr_mid * dr
    w_phi_steps = lz_mid * dphi
    w_r = float(w_r_steps.sum())
    w_phi = float(w_phi_steps.sum())

    h_mid = 0.5 * (ham[1:] + ham[:-1])
    l_mid = 0.5 * (lag[1:] + lag[:-1])
    h_dt = float((h_mid * dt_step).sum())
    s_td = float((l_mid * dt_step).sum())

    return {
        "W_cart": w_cart,
        "W_r": w_r,
        "W_phi": w_phi,
        "H_dt": h_dt,
        "S_td": s_td,
        "action_identity_error": abs(s_td - (w_cart - h_dt)),
        "coord_form_error": abs(w_cart - (w_r + w_phi)),
        "cum_w_cart": torch.cumsum(w_cart_steps, dim=0),
        "cum_w_polar": torch.cumsum(w_r_steps + w_phi_steps, dim=0),
    }


class RadialPotentialAdaptor(torch.nn.Module):
    """
    Lift a 1D radial potential V(r) to a 2D central potential V(x,y)=V(||q||).
    Provides analytic grad/Hessian and parameter Jacobian for downstream adaptors.
    """

    def __init__(self, radial_provider, *, r_soft=1e-9):
        super().__init__()
        self.radial = radial_provider
        self.pot = radial_provider
        self.r_soft = float(r_soft)
        self.segments = getattr(radial_provider, "segments", None)

    def num_parameters(self):
        return int(self.radial.num_parameters())

    def parameters(self, *a, **k):
        return self.radial.parameters(*a, **k)

    def named_parameters(self, *a, **k):
        return self.radial.named_parameters(*a, **k)

    def named_buffers(self, *a, **k):
        return self.radial.named_buffers(*a, **k)

    def blocks(self, *a, **k):
        for blk in self.radial.blocks(*a, **k):
            out = dict(blk)
            out["owner"] = id(self)
            yield out

    def pre_block(self, theta, **kw):
        if hasattr(self.radial, "pre_block"):
            return self.radial.pre_block(theta, **kw)
        return None

    def _radius(self, q):
        return torch.sqrt((q * q).sum(dim=1, keepdim=True) + self.r_soft * self.r_soft)

    @staticmethod
    def _ostp_cols_to_tsop(J, provider):
        bm = getattr(provider, "base_model", None)
        idx = getattr(bm, "all_global_map", None)
        if idx is None:
            return J
        inv = torch.argsort(idx)
        return J[..., inv]

    def _build_radial_cache(self, q):
        r = self._radius(q)
        y0 = torch.zeros(r.size(0), 1, dtype=q.dtype, device=q.device)
        cr = self.radial.build_cache((r, y0))
        return r, cr

    def forward(self, q):
        r = self._radius(q)
        return self.radial(r)

    def build_cache(self, data, **kw):
        q, y = data
        r, cr = self._build_radial_cache(q)
        V = cr.get("f", self.radial(r))
        cache = {
            "x": q,
            "y": y,
            "f": V,
            "r": y - V,
            "radii": r,
            "cache_r": cr,
        }
        for k in ("SegmentedModel", "segments", "S", "Pseg", "OSTP", "TSOP", "segment_offsets"):
            if k in cr:
                cache[k] = cr[k]
        if "segments" not in cache:
            cache["segments"] = self.segments
        if "S" not in cache:
            if self.segments is None:
                ns = getattr(self.radial.base_model, "num_segments", None)
                cache["S"] = int(ns) if ns is not None else 1
            else:
                cache["S"] = int(self.segments.numel()) if torch.is_tensor(self.segments) else len(self.segments)
        if "Pseg" not in cache:
            cache["Pseg"] = self.num_parameters() // max(1, int(cache["S"]))
        if "SegmentedModel" not in cache:
            cache["SegmentedModel"] = True
        return cache

    def grad(self, cache_or_x):
        if isinstance(cache_or_x, dict):
            q = cache_or_x["x"]
            r = cache_or_x.get("radii")
            cr = cache_or_x.get("cache_r")
            if r is None or cr is None:
                r, cr = self._build_radial_cache(q)
        else:
            q = cache_or_x
            r, cr = self._build_radial_cache(q)

        dVdr = self.radial.grad(cr).squeeze(1).squeeze(-1)
        e = q / r
        g = dVdr.unsqueeze(1) * e
        return g.unsqueeze(1)

    def grad_grad(self, cache_or_x):
        if isinstance(cache_or_x, dict):
            q = cache_or_x["x"]
            r = cache_or_x.get("radii")
            cr = cache_or_x.get("cache_r")
            if r is None or cr is None:
                r, cr = self._build_radial_cache(q)
        else:
            q = cache_or_x
            r, cr = self._build_radial_cache(q)

        dVdr = self.radial.grad(cr).squeeze(1).squeeze(-1)
        d2Vdr2 = self.radial.grad_grad(cr).squeeze(1).squeeze(-1).squeeze(-1)

        B = q.size(0)
        I = torch.eye(2, dtype=q.dtype, device=q.device).unsqueeze(0).expand(B, 2, 2)
        e = q / r
        ee = torch.einsum("bi,bj->bij", e, e)
        Hr = (I - ee) / r.unsqueeze(-1)
        H = d2Vdr2.view(B, 1, 1) * ee + dVdr.view(B, 1, 1) * Hr
        return H.unsqueeze(1)

    def grad_analytic_jacobian(self, cache_or_x, segments=None):
        if isinstance(cache_or_x, dict):
            q = cache_or_x["x"]
            r = cache_or_x.get("radii")
            cr = cache_or_x.get("cache_r")
            if r is None or cr is None:
                r, cr = self._build_radial_cache(q)
        else:
            q = cache_or_x
            r, cr = self._build_radial_cache(q)

        Jr = self.radial.grad_analytic_jacobian(cr, segments)
        Jr = self._ostp_cols_to_tsop(Jr, self.radial)
        if Jr.dim() == 4:
            d_dVdr = Jr[:, 0, 0, :]
        elif Jr.dim() == 3:
            d_dVdr = Jr[:, 0, :]
        else:
            raise ValueError(f"Unexpected radial Jacobian shape: {tuple(Jr.shape)}")

        B, P = d_dVdr.shape
        e = q / r
        J = q.new_zeros(B, 1, 2, P)
        J[:, 0, 0, :] = d_dVdr * e[:, 0:1]
        J[:, 0, 1, :] = d_dVdr * e[:, 1:2]
        return J


class RadialPotentialOnlyLagrangian(torch.nn.Module):
    """
    L(q,v) = 0.5 * mass_coeff * |v|^2 - V(r),
    with V learned by a radial potential provider.
    """

    def __init__(self, pot_provider, *, mass_coeff=1.0):
        super().__init__()
        self._pot_provider = pot_provider
        self.pot = pot_provider  # allow adaptor traversal to the underlying SegmentedAdaptor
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

    def _build_potential_cache(self, x):
        q = x[:, :2]
        y0 = torch.zeros(q.size(0), 1, dtype=x.dtype, device=x.device)
        cV = self._pot_provider.build_cache((q, y0))
        return q, cV

    def forward(self, x):
        q = x[:, :2]
        v = x[:, 2:]
        V = self._pot_provider(q)
        T = 0.5 * self.mass_coeff * (v * v).sum(dim=1, keepdim=True)
        return T - V

    def build_cache(self, data, **_kw):
        x, y = self._unpack_xy(data)
        _, cV = self._build_potential_cache(x)
        v = x[:, 2:]

        V = cV.get("f", self._pot_provider(x[:, :2]))
        T = 0.5 * self.mass_coeff * (v * v).sum(dim=1, keepdim=True)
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

        dVdq = self._pot_provider.grad(cV).squeeze(1)
        grad_q = -dVdq
        grad_v = self.mass_coeff * x[:, 2:]
        g = torch.cat((grad_q, grad_v), dim=1)
        return g.unsqueeze(1)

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
        H = x.new_zeros(B, 1, 4, 4)
        H[:, 0, :2, :2] = -d2V
        H[:, 0, 2, 2] = self.mass_coeff
        H[:, 0, 3, 3] = self.mass_coeff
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

        JV = self._pot_provider.grad_analytic_jacobian(cV, segments)
        if JV.dim() == 4:
            JV = JV.squeeze(1)
        B, _, P = JV.shape
        J = x.new_zeros(B, 1, 4, P)
        J[:, 0, :2, :] = -JV
        return J


def main():
    seed_model = getenv_int("PLFC_SEED_MODEL", 11)
    seed_data = getenv_int("PLFC_SEED_DATA", 42)
    initialize_environment(seed=seed_model)
    torch.set_default_dtype(dtype)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    gm_true = getenv_float("PLFC_GM", 1.0)
    b_true = getenv_float("PLFC_B", 0.3)
    r_soft = getenv_float("PLFC_R_SOFT", 1e-9)

    dt_model = getenv_float("PLFC_DT_MODEL", 4e-3)
    dt_data = getenv_float("PLFC_DT_DATA", 4e-4)
    n_steps_final = getenv_int("PLFC_STEPS", 8)
    step_schedule_env = os.environ.get("PLFC_STEP_SCHEDULE", "")
    n_steps_eval = getenv_int("PLFC_EVAL_STEPS", 20)
    n_rollout_plot = getenv_int("PLFC_PLOT_ROLLOUT_STEPS", 300)
    teacher_sub_steps = max(1, int(round(dt_model / dt_data)))

    n_train = getenv_int("PLFC_NTRAIN", 96)
    n_val = getenv_int("PLFC_NVAL", 64)
    batch_size = getenv_int("PLFC_BATCH_SIZE", n_train)

    num_segments = getenv_int("PLFC_NUM_SEGMENTS", 8)
    model_scale = getenv_float("PLFC_MODEL_SCALE", 0.12)
    use_zero_anchor = os.environ.get("PLFC_USE_G_ZERO_ANCHOR", "1") == "1"
    g_model_name = "G_Model_ZeroAtOrigin" if use_zero_anchor else "G_Model"

    warmup_iters = getenv_int("PLFC_WARMUP_ITERS", 12)
    warmup_points = getenv_int("PLFC_WARMUP_POINTS", 128)
    warmup_r_min = getenv_float("PLFC_WARMUP_R_MIN", 0.4)
    warmup_r_max = getenv_float("PLFC_WARMUP_R_MAX", 2.0)

    phase_max_iter = getenv_int("PLFC_PHASE_MAX_ITER", 20)
    phase_patience = getenv_int("PLFC_PHASE_PATIENCE", 8)
    phase_min_iter = getenv_int("PLFC_PHASE_MIN_ITER", 8)
    phase_accept_ratio = getenv_float("PLFC_PHASE_ACCEPT_RATIO", 1.5)
    print_every = getenv_int("PLFC_PRINT_EVERY", 5)
    max_lam_cap_rejects = getenv_int("PLFC_MAX_LAM_CAP_REJECTS", 80)
    reg_mass = getenv_float("PLFC_REG_MASS", 1e-8)

    r_min = getenv_float("PLFC_R_MIN", 0.6)
    r_max = getenv_float("PLFC_R_MAX", 1.8)
    tangential_jitter = getenv_float("PLFC_TANGENTIAL_JITTER", 0.35)
    radial_jitter = getenv_float("PLFC_RADIAL_JITTER", 0.25)

    plot_path = os.environ.get(
        "PLFC_PLOT_PATH",
        os.path.join(os.path.dirname(__file__), "plummer_el_lagrangian_fit_curriculum.png"),
    )
    show_plot = os.environ.get("PLFC_SHOW_PLOT", "0") == "1"

    if dt_model <= 0.0 or dt_data <= 0.0:
        raise ValueError("PLFC_DT_MODEL and PLFC_DT_DATA must be > 0.")
    if phase_patience < 1:
        raise ValueError("PLFC_PHASE_PATIENCE must be >= 1.")
    if phase_min_iter < 1:
        raise ValueError("PLFC_PHASE_MIN_ITER must be >= 1.")
    if phase_accept_ratio <= 0.0:
        raise ValueError("PLFC_PHASE_ACCEPT_RATIO must be > 0.")

    step_schedule = make_step_schedule(n_steps_final, step_schedule_env)

    print("=" * 76)
    print("Plummer Lagrangian Fit Curriculum (Euler-Lagrange Constrained)")
    print("=" * 76)
    print(f"device={device}")
    print(
        f"GM={gm_true:.4f}, b={b_true:.4f}, dt_model={dt_model:.3e}, dt_data={dt_data:.3e}, "
        f"teacher_sub_steps={teacher_sub_steps}"
    )
    print(
        f"steps_final={n_steps_final}, step_schedule={step_schedule}, eval_steps={n_steps_eval}, "
        f"n_train={n_train}, n_val={n_val}, batch_size={batch_size}"
    )
    print(
        f"model={g_model_name}, segments={num_segments}, scale={model_scale}, r_soft={r_soft}, "
        f"warmup_iters={warmup_iters}"
    )
    print(
        f"phase_max_iter={phase_max_iter}, phase_patience={phase_patience}, "
        f"phase_min_iter={phase_min_iter}, phase_accept_ratio={phase_accept_ratio}"
    )
    print("-" * 76)

    torch.manual_seed(seed_model)
    net_v = nestynet.nets.NestyNet_Model(
        g_model_name,
        Nout_size=1,
        Nx_size=1,
        num_segments=num_segments,
        model_scale=model_scale,
        dtype=torch.float64,
        device=device,
    ).to(device)
    pot_r = SegmentedAdaptor(net_v, segments=torch.arange(num_segments, device=device))
    pot = RadialPotentialAdaptor(pot_r, r_soft=r_soft)
    lag = RadialPotentialOnlyLagrangian(pot, mass_coeff=1.0)

    def make_step(trainable: bool):
        return LagrangianStepAdaptor(
            lag,
            dt_model,
            trainable=trainable,
            reg_mass=reg_mass,
            add_kinetic_energy=False,
            reg_M=0.0,
            reg_Hvq=0.0,
        )

    stages = [make_step(trainable=(i == 0)) for i in range(n_steps_final)]
    model = DSSA(*stages, loss_mode="prefix").to(device)
    model.set_loss_mode("prefix")
    model.set_active_steps(n_steps_final)
    print(f"Potential parameters: {pot.num_parameters()}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters())}")
    print("-" * 76)

    if warmup_iters > 0:
        rw = torch.linspace(
            warmup_r_min, warmup_r_max, warmup_points, device=device, dtype=torch.float64
        ).unsqueeze(1)
        yw = -gm_true / torch.sqrt(rw * rw + b_true * b_true)
        warm_loader = DataLoader(TensorDataset(rw, yw), batch_size=warmup_points, shuffle=False)
        warm_provider = SegmentedAdaptor(net_v, segments=torch.arange(num_segments, device=device))

        def warmup_factory(_optim):
            return ResidualsModule(providers=[warm_provider], dataloader=warm_loader, device=device)

        warm_cfg = LMConfig(
            verbose=False,
            iter_info=max(1, warmup_iters // 4),
            max_iter=warmup_iters,
            LM_strategy="direct_solve",
            chisq_tol=1e-12,
            max_lam_at_cap_rejects=max_lam_cap_rejects,
        )
        warm_opt = Predictive_LM_Optimizer(list(net_v.parameters()), [warmup_factory], cfg=warm_cfg)
        for it in range(warmup_iters):
            warm_loss, _ = warm_opt.step()
            if it % max(1, warmup_iters // 4) == 0:
                print(f"[warmup] iter={it:4d}  chi2={float(warm_loss):.6e}")
            if warm_opt.state.get("halt", False):
                break
        print("-" * 76)

    torch.manual_seed(seed_data)
    z0_train = sample_ic(
        n_train, gm_true, b_true, r_min, r_max, tangential_jitter, radial_jitter, device
    )
    z0_val = sample_ic(n_val, gm_true, b_true, r_min, r_max, tangential_jitter, radial_jitter, device)

    y_train_by_steps = {
        k: teacher_rollout(z0_train, dt_model, k, teacher_sub_steps, gm_true, b_true) for k in step_schedule
    }
    y_val_by_steps = {
        k: teacher_rollout(z0_val, dt_model, k, teacher_sub_steps, gm_true, b_true) for k in step_schedule
    }

    zt_val_step = y_val_by_steps[1][:, -1, :]
    zt_val_eval = true_multi_step(z0_val, n_steps_eval, dt_model, teacher_sub_steps, gm_true, b_true)

    print(
        f"Train z0 shape: {z0_train.shape}, final target shape: {y_train_by_steps[n_steps_final].shape}"
    )
    print(
        f"Val z0 shape:   {z0_val.shape}, final target shape:   {y_val_by_steps[n_steps_final].shape}"
    )
    print("-" * 76)

    print("Starting curriculum optimization...")
    print("=" * 76)

    accepted_steps = 1
    for i_phase, k_phase in enumerate(step_schedule):
        model.set_active_steps(k_phase)
        mse_before = prefix_residual_mse(model, z0_val, y_val_by_steps[k_phase])
        snapshot_start = clone_state(pot)
        snapshot_best = snapshot_start
        mse_best = mse_before
        no_improve = 0

        dl_train = DataLoader(
            TensorDataset(z0_train, y_train_by_steps[k_phase]),
            batch_size=min(batch_size, n_train),
            shuffle=True,
        )

        def resmods_factory(_optim, _dl=dl_train):
            return ResidualsModule(providers=[model], dataloader=_dl, device=device)

        cfg = LMConfig(
            verbose=False,
            iter_info=print_every,
            LM_strategy="direct_solve",
            max_iter=phase_max_iter,
            chisq_tol=1e-12,
            max_lam_at_cap_rejects=max_lam_cap_rejects,
            use_rho_with_marquardt=True,
            rho_hi=0.6,
            rho_lo=0.1,
        )
        opt = Predictive_LM_Optimizer(list(model.parameters()), [resmods_factory], cfg=cfg)

        print(f"\nPhase {i_phase + 1}/{len(step_schedule)}: horizon={k_phase}")
        print(f"  Prefix val MSE before phase: {mse_before:.3e}")
        phase_halted = False
        for epoch in range(phase_max_iter):
            loss_train, _ = opt.step()
            mse_epoch = prefix_residual_mse(model, z0_val, y_val_by_steps[k_phase])
            improved = math.isfinite(mse_epoch) and mse_epoch < mse_best
            if improved:
                mse_best = mse_epoch
                snapshot_best = clone_state(pot)
                no_improve = 0
            else:
                no_improve += 1

            if epoch % print_every == 0:
                print(
                    f"  iter={epoch:3d} chi2={float(loss_train):.3e} val_prefix={mse_epoch:.3e}"
                )

            if opt.state.get("halt", False):
                phase_halted = True
                print(f"  Halted at phase iter {epoch}")
                break
            if (epoch + 1) >= phase_min_iter and no_improve >= phase_patience:
                print(
                    f"  Early stop at phase iter {epoch}: no val improvement for {phase_patience} iters."
                )
                break

        restore_state(pot, snapshot_best)
        mse_after = prefix_residual_mse(model, z0_val, y_val_by_steps[k_phase])
        print(f"  Prefix val MSE best in phase: {mse_best:.3e}")
        print(f"  Prefix val MSE after phase:  {mse_after:.3e}")

        accepted = (
            math.isfinite(mse_after) and mse_after <= phase_accept_ratio * max(mse_before, 1e-30)
        )
        if accepted:
            accepted_steps = k_phase
            print("  Phase accepted.")
        else:
            restore_state(pot, snapshot_start)
            model.set_active_steps(accepted_steps)
            print(
                f"  Phase rejected (ratio>{phase_accept_ratio}); restored previous parameters."
            )
            break

        if not phase_halted and (epoch + 1) >= phase_max_iter:
            print(f"  Reached max phase iterations ({phase_max_iter}).")

    effective_steps = accepted_steps
    if effective_steps < n_steps_final:
        print(
            f"\nRequested PLFC_STEPS={n_steps_final}, but stable training reached {effective_steps}."
        )

    model.set_active_steps(effective_steps)
    print("=" * 76)
    print("Curriculum training complete.")

    with torch.no_grad():
        prefix_mse = prefix_residual_mse(model, z0_val, y_val_by_steps[effective_steps])
        z_pred_train_horizon = model(z0_val)
        target_train_horizon = y_val_by_steps[effective_steps][:, -1, :]
        mse_train_horizon = ((z_pred_train_horizon - target_train_horizon) ** 2).mean().item()

        prev_active = getattr(model, "_N_active", effective_steps)
        model.set_active_steps(1)
        z_pred_step = model(z0_val)
        mse_step = ((z_pred_step - zt_val_step) ** 2).mean().item()
        model.set_active_steps(prev_active)

        z_pred_eval = rollout_model_one_step_dssa(model, z0_val, n_steps_eval)[:, -1, :]
        mse_eval = ((z_pred_eval - zt_val_eval) ** 2).mean().item()

    print("-" * 76)
    print(f"prefix MSE ({effective_steps} steps) = {prefix_mse:.3e}")
    print(f"{effective_steps}-step final-state MSE = {mse_train_horizon:.3e}")
    print(f"1-step MSE = {mse_step:.3e}")
    print(f"{n_steps_eval}-step MSE = {mse_eval:.3e}")

    torch.manual_seed(123)
    n_force = 2048
    rr = torch.empty(n_force, dtype=torch.float64, device=device).uniform_(r_min, r_max)
    th = torch.empty(n_force, dtype=torch.float64, device=device).uniform_(0.0, 2.0 * math.pi)
    q_force = torch.stack((rr * torch.cos(th), rr * torch.sin(th)), dim=1)

    with torch.no_grad():
        c_force = pot.build_cache((q_force, torch.zeros(n_force, 1, dtype=torch.float64, device=device)))
        a_pred = -pot.grad(c_force).squeeze(1)
        a_true = true_acc(q_force, gm_true, b_true)
        force_rel = (
            torch.norm(a_pred - a_true, dim=1) / (torch.norm(a_true, dim=1) + 1e-12)
        ).mean().item()
        force_mse = ((a_pred - a_true) ** 2).mean().item()
    print(f"force MSE = {force_mse:.3e}")
    print(f"force relative error (mean) = {force_rel:.3e}")

    with torch.no_grad():
        r_grid = torch.linspace(r_min, r_max, 240, dtype=torch.float64, device=device).unsqueeze(1)
        q_grid = torch.cat((r_grid, torch.zeros_like(r_grid)), dim=1)
        v_true = -gm_true / torch.sqrt(r_grid * r_grid + b_true * b_true)
        v_pred = pot_r(r_grid)
        v_true_c = v_true - v_true.mean()
        v_pred_c = v_pred - v_pred.mean()
        v_centered_mse = ((v_pred_c - v_true_c) ** 2).mean().item()

        c_grid = pot.build_cache((q_grid, torch.zeros_like(r_grid)))
        a_grid = -pot.grad(c_grid).squeeze(1)
        a_r_pred = -(a_grid[:, 0])
        a_r_true = gm_true * r_grid.squeeze(1) / torch.pow(r_grid.squeeze(1) ** 2 + b_true * b_true, 1.5)
        force_profile_rel = ((a_r_pred - a_r_true).abs() / (a_r_true.abs() + 1e-12)).mean().item()

    print(f"V(r) centered MSE = {v_centered_mse:.3e}")
    print(f"radial force profile relative error = {force_profile_rel:.3e}")
    print("-" * 76)

    z0_plot = z0_val[:1]
    tr_true = rollout_true(z0_plot, n_rollout_plot, dt_model, teacher_sub_steps, gm_true, b_true)[0]
    tr_pred = rollout_model_one_step_dssa(model, z0_plot, n_rollout_plot)[0]

    q_true = tr_true[:, :2]
    v_true_roll = tr_true[:, 2:]
    q_pred = tr_pred[:, :2]
    v_pred_roll = tr_pred[:, 2:]

    with torch.no_grad():
        ac_true = action_components(
            q_true, v_true_roll, dt_model, lambda q: plummer_potential(q, gm_true, b_true)
        )
        ac_pred = action_components(q_pred, v_pred_roll, dt_model, lambda q: pot(q).squeeze(-1))

        if q_pred.size(0) >= 3:
            qdd_pred = (q_pred[2:] - 2.0 * q_pred[1:-1] + q_pred[:-2]) / (dt_model * dt_model)
            c_mid = pot.build_cache(
                (q_pred[1:-1], torch.zeros(q_pred.size(0) - 2, 1, device=device, dtype=torch.float64))
            )
            grad_mid = pot.grad(c_mid).squeeze(1)
            el_res_pred = qdd_pred + grad_mid
            el_norm_pred = torch.sqrt((el_res_pred * el_res_pred).sum(dim=-1))
            el_rms_pred = float(torch.sqrt((el_norm_pred * el_norm_pred).mean()))
            el_max_pred = float(el_norm_pred.max())
        else:
            el_rms_pred = float("nan")
            el_max_pred = float("nan")

    print("Action diagnostics on one learned rollout:")
    print(f"true  |S-(W-Hdt)| = {ac_true['action_identity_error']:.3e}")
    print(f"learn |S-(W-Hdt)| = {ac_pred['action_identity_error']:.3e}")
    print(f"true  |W-(Wr+Wphi)| = {ac_true['coord_form_error']:.3e}")
    print(f"learn |W-(Wr+Wphi)| = {ac_pred['coord_form_error']:.3e}")
    print(f"learned-rollout EL residual RMS = {el_rms_pred:.3e}, max = {el_max_pred:.3e}")
    print("=" * 76)

    if plt is None:
        print(f"Plot skipped: matplotlib unavailable ({PLOT_IMPORT_ERROR})")
        return

    t_plot = dt_model * torch.arange(n_rollout_plot + 1, dtype=torch.float64).cpu().numpy()
    q_true_np = q_true.detach().cpu().numpy()
    q_pred_np = q_pred.detach().cpu().numpy()
    r_np = r_grid.squeeze(1).detach().cpu().numpy()
    v_true_np = v_true.squeeze(1).detach().cpu().numpy()
    v_pred_np = v_pred.squeeze(1).detach().cpu().numpy()
    a_true_np = a_r_true.detach().cpu().numpy()
    a_pred_np = a_r_pred.detach().cpu().numpy()
    cum_w_true = ac_true["cum_w_cart"].detach().cpu().numpy()
    cum_w_pred = ac_pred["cum_w_cart"].detach().cpu().numpy()
    cum_polar_pred = ac_pred["cum_w_polar"].detach().cpu().numpy()

    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    ax1, ax2, ax3, ax4 = axs.reshape(-1)

    ax1.plot(q_true_np[:, 0], q_true_np[:, 1], label="true orbit", linewidth=1.8)
    ax1.plot(q_pred_np[:, 0], q_pred_np[:, 1], "--", label="learned orbit", linewidth=1.5)
    ax1.scatter([0.0], [0.0], c="k", s=25)
    ax1.set_aspect("equal")
    ax1.set_title("Orbit Rollout")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    ax2.plot(r_np, v_true_np, label="true V(r)", linewidth=1.8)
    ax2.plot(r_np, v_pred_np, "--", label="learned V(r)", linewidth=1.6)
    ax2.set_title("Potential Recovery")
    ax2.set_xlabel("r")
    ax2.set_ylabel("V")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    ax3.plot(r_np, a_true_np, label="true a_r", linewidth=1.8)
    ax3.plot(r_np, a_pred_np, "--", label="learned a_r", linewidth=1.6)
    ax3.set_title("Radial Force Profile")
    ax3.set_xlabel("r")
    ax3.set_ylabel("a_r")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="best")

    ax4.plot(t_plot[1:], cum_w_true, label="true cumulative int p.dq", linewidth=1.6)
    ax4.plot(t_plot[1:], cum_w_pred, "--", label="learned cumulative int p.dq", linewidth=1.6)
    ax4.plot(
        t_plot[1:],
        cum_polar_pred,
        ":",
        label="learned cumulative int p_r dr + int p_phi dphi",
        linewidth=1.4,
    )
    ax4.set_title("Action Components")
    ax4.set_xlabel("t")
    ax4.set_ylabel("cumulative action")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="best")

    fig.suptitle(
        (
            f"Plummer EL Curriculum | steps={effective_steps}/{n_steps_final}, "
            f"{n_steps_eval}-step MSE={mse_eval:.2e}, force_rel={force_rel:.2e}"
        ),
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    print(f"Saved plot: {plot_path}")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
