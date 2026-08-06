# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
2D simple harmonic oscillator with curriculum learning in
DynamicsStageSequentialAdaptor.

This example emphasizes robust training and diagnostics:
- learn V(q) from trajectory supervision
- default to a staged hybrid recipe: learn a quadratic baseline, then only add a
  small segmented residual if it improves long-rollout validation
- use a horizon curriculum with per-phase validation rollback
- keep checkpoints by blended rollout/endpoint validation, not only residual MSE
- report endpoint, rollout, force-field, Hessian, and energy-drift quality
- visualize orbit overlays, Poincare section, and potential mismatch
"""

import math
import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.adaptors import AutogradAdaptor, SegmentedAdaptor
from nestynet.adaptors.dynamics_adaptors import DynamicsStageSequentialAdaptor as DSSA
from nestynet.adaptors.integration_adaptors import LeapfrogStepAdaptor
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
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover - optional dependency handling
    plt = None
    PLOT_IMPORT_ERROR = exc
else:
    PLOT_IMPORT_ERROR = None


torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def getenv_int(name, default):
    return int(os.environ.get(name, str(default)))


def getenv_float(name, default):
    return float(os.environ.get(name, str(default)))


def getenv_str(name, default):
    return str(os.environ.get(name, default))


def make_A(omega_x=1.0, omega_y=1.0, angle=0.0):
    c = math.cos(angle)
    s = math.sin(angle)
    R = torch.tensor([[c, -s], [s, c]], dtype=torch.float64, device=device)
    D = torch.tensor([[omega_x**2, 0.0], [0.0, omega_y**2]], dtype=torch.float64, device=device)
    return R @ D @ R.T


def preset_easy():
    return dict(
        omega_x=1.0,
        omega_y=1.0,
        angle=0.0,
        E=1.0 / 12.0,
        dt_model=2.0e-3,
        dt_data=4.0e-5,
        steps=16,
        num_segments=16,
        model_scale=0.05,
        N_train=1024,
        N_val=256,
        batch_size=1024,
        phase_max_iter=100,
        rollout_steps=600,
        poincare_steps=2800,
        poincare_batch=256,
    )


def preset_medium():
    return dict(
        omega_x=1.0,
        omega_y=1.8,
        angle=math.pi / 6.0,
        E=0.125,
        dt_model=4.0e-3,
        dt_data=8.0e-5,
        steps=20,
        num_segments=16,
        model_scale=0.05,
        N_train=1536,
        N_val=384,
        batch_size=1536,
        phase_max_iter=140,
        rollout_steps=800,
        poincare_steps=3600,
        poincare_batch=320,
    )


def preset_hard():
    return dict(
        omega_x=1.0,
        omega_y=2.2,
        angle=math.pi / 5.0,
        E=0.15,
        dt_model=4.0e-3,
        dt_data=8.0e-5,
        steps=20,
        num_segments=16,
        model_scale=0.05,
        N_train=2048,
        N_val=512,
        batch_size=2048,
        phase_max_iter=180,
        rollout_steps=900,
        poincare_steps=4200,
        poincare_batch=384,
    )


def preset_accuracy():
    # Accuracy-first profile: fine timestep, longish horizon, and gentle residual init.
    return dict(
        omega_x=1.0,
        omega_y=1.6,
        angle=math.pi / 7.0,
        E=0.10,
        dt_model=1.5e-3,
        dt_data=3.0e-5,
        steps=24,
        num_segments=16,
        model_scale=0.05,
        N_train=4096,
        N_val=1024,
        batch_size=4096,
        phase_max_iter=220,
        rollout_steps=120,
        poincare_steps=1800,
        poincare_batch=384,
    )


PRESETS = {
    "easy": preset_easy,
    "medium": preset_medium,
    "hard": preset_hard,
    "accuracy": preset_accuracy,
}


preset_name = getenv_str("SHO_PRESET", "easy").strip().lower()
if preset_name not in PRESETS:
    raise ValueError(f"Unsupported SHO_PRESET='{preset_name}'. Choose from {sorted(PRESETS.keys())}.")

D = PRESETS[preset_name]()

omega_x = getenv_float("SHO_OMEGA_X", D["omega_x"])
omega_y = getenv_float("SHO_OMEGA_Y", D["omega_y"])
angle = getenv_float("SHO_ANGLE", D["angle"])
A = make_A(omega_x=omega_x, omega_y=omega_y, angle=angle)

energy_shell = getenv_float("SHO_E", D["E"])
dt_data = getenv_float("SHO_DT_DATA", D["dt_data"])
dt_model = getenv_float("SHO_DT_MODEL", D["dt_model"])
N_steps = getenv_int("SHO_STEPS", D["steps"])
num_segments = getenv_int("SHO_NUM_SEGMENTS", D["num_segments"])
model_scale = getenv_float("SHO_MODEL_SCALE", D["model_scale"])
N_train = getenv_int("SHO_NTRAIN", D["N_train"])
N_val = getenv_int("SHO_NVAL", D["N_val"])
batch_size = getenv_int("SHO_BATCH_SIZE", min(N_train, D["batch_size"]))
phase_max_iter = getenv_int("SHO_PHASE_MAX_ITER", D["phase_max_iter"])
phase_accept_ratio = getenv_float("SHO_PHASE_ACCEPT_RATIO", 1.5)
phase_patience = getenv_int("SHO_PHASE_PATIENCE", max(10, phase_max_iter // 4))
phase_min_iter = getenv_int("SHO_PHASE_MIN_ITER", max(20, phase_patience))
max_lam_cap_rejects = getenv_int("SHO_MAX_LAM_CAP_REJECTS", 60)
rollout_steps = getenv_int("SHO_ROLLOUT_STEPS", D["rollout_steps"])
poincare_steps = getenv_int("SHO_POINCARE_STEPS", D["poincare_steps"])
poincare_batch = getenv_int("SHO_POINCARE_BATCH", D["poincare_batch"])
default_plot_orbits = 0.25 if preset_name == "accuracy" else 0.8
default_plot_steps_cap = 400 if preset_name == "accuracy" else 3000
default_plot_pool_size = 96 if preset_name == "accuracy" else 256
default_plot_select_steps = 96 if preset_name == "accuracy" else 128
plot_orbits = getenv_float("SHO_PLOT_ORBITS", default_plot_orbits)
plot_steps_cap = getenv_int("SHO_PLOT_STEPS_CAP", default_plot_steps_cap)
plot_select_mode = getenv_str("SHO_PLOT_SELECT_MODE", "representative").strip().lower()
plot_select_best_legacy = getenv_str("SHO_PLOT_SELECT_BEST", "").strip()
plot_pool_size = getenv_int("SHO_PLOT_POOL_SIZE", default_plot_pool_size)
plot_select_steps = getenv_int("SHO_PLOT_SELECT_STEPS", default_plot_select_steps)
plot_grid_n = getenv_int("SHO_PLOT_GRID_N", 121)
plot_margin = getenv_float("SHO_PLOT_MARGIN", 0.20)
seed_model = getenv_int("SHO_SEED_MODEL", 21)
seed_data = getenv_int("SHO_SEED_DATA", 42)
step_schedule_env = getenv_str("SHO_STEP_SCHEDULE", "")
loss_mode = getenv_str("SHO_LOSS_MODE", "prefix").strip().lower()
potential_family = getenv_str("SHO_POTENTIAL_FAMILY", "hybrid").strip().lower()
use_zero_anchor_model = getenv_str("SHO_USE_G_ZERO_ANCHOR", "1") == "1"
g_model_name = "G_Model_ZeroAtOrigin" if use_zero_anchor_model else "G_Model"
learn_residual = getenv_str("SHO_LEARN_RESIDUAL", "1") == "1"
quad_init_scale = getenv_float("SHO_QUAD_INIT_SCALE", 1.0)
energy_min_factor = getenv_float("SHO_ENERGY_MIN_FACTOR", 0.5)
energy_max_factor = getenv_float("SHO_ENERGY_MAX_FACTOR", 1.5)
plot_path = getenv_str(
    "SHO_PLOT_PATH", os.path.join(os.path.dirname(__file__), "sho_curriculum_diagnostics.png")
)
show_plot = getenv_str("SHO_SHOW_PLOT", "0") == "1"
target_max_rel = getenv_float("SHO_TARGET_MAX_REL", 0.01 if preset_name == "accuracy" else -1.0)
phase_score_endpoint_weight = getenv_float("SHO_PHASE_SCORE_ENDPOINT_WEIGHT", 1.0)
phase_score_rollout_weight = getenv_float("SHO_PHASE_SCORE_ROLLOUT_WEIGHT", 0.25)
phase_score_batch = getenv_int("SHO_PHASE_SCORE_BATCH", min(64, N_val))
final_refine_iters = getenv_int("SHO_FINAL_REFINE_ITERS", 12)
final_refine_patience = getenv_int(
    "SHO_FINAL_REFINE_PATIENCE", max(4, min(final_refine_iters, final_refine_iters // 2))
)
final_refine_mode = getenv_str("SHO_FINAL_REFINE_MODE", "terminal").strip().lower()
final_refine_accept_ratio = getenv_float("SHO_FINAL_REFINE_ACCEPT_RATIO", 1.0)
final_refine_rollout_steps_env = getenv_int("SHO_FINAL_REFINE_ROLLOUT_STEPS", -1)
hybrid_accept_ratio = getenv_float("SHO_HYBRID_ACCEPT_RATIO", 0.995)
hybrid_skip_score = getenv_float("SHO_HYBRID_SKIP_SCORE", 1.0e-5)
model_select_batch = getenv_int("SHO_MODEL_SELECT_BATCH", min(128, N_val))
model_select_steps_env = getenv_int("SHO_MODEL_SELECT_STEPS", -1)

if dt_model <= 0.0 or dt_data <= 0.0:
    raise ValueError("SHO_DT_MODEL and SHO_DT_DATA must be > 0.")
if N_steps < 2:
    raise ValueError("SHO_STEPS must be >= 2.")
if energy_shell <= 0.0:
    raise ValueError("SHO_E must be > 0.")
if phase_accept_ratio <= 0.0:
    raise ValueError("SHO_PHASE_ACCEPT_RATIO must be > 0.")
if phase_patience < 1:
    raise ValueError("SHO_PHASE_PATIENCE must be >= 1.")
if phase_min_iter < 1:
    raise ValueError("SHO_PHASE_MIN_ITER must be >= 1.")
if poincare_steps < 2:
    raise ValueError("SHO_POINCARE_STEPS must be >= 2.")
if poincare_batch < 1:
    raise ValueError("SHO_POINCARE_BATCH must be >= 1.")
if plot_pool_size < 3:
    raise ValueError("SHO_PLOT_POOL_SIZE must be >= 3.")
if plot_select_steps < 0:
    raise ValueError("SHO_PLOT_SELECT_STEPS must be >= 0.")
if plot_grid_n < 21:
    raise ValueError("SHO_PLOT_GRID_N must be >= 21.")
if loss_mode not in {"prefix", "terminal"}:
    raise ValueError("SHO_LOSS_MODE must be 'prefix' or 'terminal'.")
if potential_family not in {"hybrid", "quadratic", "segmented"}:
    raise ValueError("SHO_POTENTIAL_FAMILY must be 'hybrid', 'quadratic', or 'segmented'.")
if final_refine_mode not in {"off", "prefix", "terminal"}:
    raise ValueError("SHO_FINAL_REFINE_MODE must be one of: off, prefix, terminal.")
if phase_score_endpoint_weight < 0.0 or phase_score_rollout_weight < 0.0:
    raise ValueError("SHO phase score weights must be >= 0.")
if phase_score_batch < 1:
    raise ValueError("SHO_PHASE_SCORE_BATCH must be >= 1.")
if final_refine_iters < 0 or final_refine_patience < 1:
    raise ValueError("SHO final refinement settings must satisfy iters>=0 and patience>=1.")
if final_refine_accept_ratio <= 0.0:
    raise ValueError("SHO_FINAL_REFINE_ACCEPT_RATIO must be > 0.")
if final_refine_rollout_steps_env == 0 or final_refine_rollout_steps_env < -1:
    raise ValueError("SHO_FINAL_REFINE_ROLLOUT_STEPS must be -1 or >= 1.")
if quad_init_scale <= 0.0:
    raise ValueError("SHO_QUAD_INIT_SCALE must be > 0.")
if energy_min_factor <= 0.0 or energy_max_factor <= 0.0 or energy_max_factor < energy_min_factor:
    raise ValueError("SHO energy factors must satisfy 0 < min <= max.")
if hybrid_accept_ratio <= 0.0:
    raise ValueError("SHO_HYBRID_ACCEPT_RATIO must be > 0.")
if hybrid_skip_score <= 0.0:
    raise ValueError("SHO_HYBRID_SKIP_SCORE must be > 0.")
if model_select_batch < 1:
    raise ValueError("SHO_MODEL_SELECT_BATCH must be >= 1.")
if model_select_steps_env == 0 or model_select_steps_env < -1:
    raise ValueError("SHO_MODEL_SELECT_STEPS must be -1 or >= 1.")

if plot_select_best_legacy in {"0", "1"}:
    plot_select_mode = "best" if plot_select_best_legacy == "1" else "none"
if plot_select_mode == "quantile":
    plot_select_mode = "representative"
if plot_select_mode not in {"representative", "best", "random", "none"}:
    raise ValueError("SHO_PLOT_SELECT_MODE must be one of: representative, best, random, none.")

eigvals = torch.linalg.eigvalsh(A)
if float(eigvals.min().item()) <= 0.0:
    raise ValueError("A must be SPD (all eigenvalues > 0).")
omega_min = math.sqrt(float(eigvals.min().item()))
teacher_sub_steps = max(1, int(round(dt_model / dt_data)))


def make_step_schedule(final_steps, schedule_env):
    if schedule_env.strip():
        vals = [int(s.strip()) for s in schedule_env.split(",") if s.strip()]
        if not vals:
            raise ValueError("SHO_STEP_SCHEDULE was provided but empty after parsing.")
        vals = sorted(set(vals))
        if vals[-1] != final_steps:
            vals.append(final_steps)
        return vals

    sched = [1]
    k = 1
    while k < final_steps:
        k = min(final_steps, 2 * k)
        if k != sched[-1]:
            sched.append(k)
    return sched


step_schedule = make_step_schedule(N_steps, step_schedule_env)
if step_schedule[0] != 1:
    step_schedule = [1] + step_schedule
if step_schedule[-1] != N_steps:
    step_schedule.append(N_steps)
step_schedule = sorted(set(step_schedule))

print(f"Using device: {device}")
print("-" * 72)
print("SHO Curriculum Demo")
print(f"Preset = {preset_name}")
print(f"omega_x = {omega_x}, omega_y = {omega_y}, angle = {angle}")
print(f"A =\n{A.detach().cpu()}")
print(f"Energy shell E = {energy_shell}")
print(f"dt_model = {dt_model}, teacher sub-steps = {teacher_sub_steps}")
print(f"N_steps = {N_steps}, step curriculum = {step_schedule}")
print(f"loss_mode = {loss_mode}")
print(f"potential_family = {potential_family}")
print(f"quadratic init scale = {quad_init_scale}")
print(
    f"training energy range = [{energy_min_factor:.3f}, {energy_max_factor:.3f}] x E_shell"
)
if potential_family in {"segmented", "hybrid"}:
    print(f"num_segments = {num_segments}, model_scale = {model_scale}")
    print(f"base potential model = {g_model_name}")
if potential_family == "hybrid":
    print(
        f"hybrid residual stage = {learn_residual}, "
        f"complexity accept ratio = {hybrid_accept_ratio}, "
        f"skip score = {hybrid_skip_score:.3e}"
    )
print(f"N_train = {N_train}, N_val = {N_val}, batch_size = {batch_size}")
print(
    f"phase_max_iter = {phase_max_iter}, phase_patience = {phase_patience}, "
    f"phase_min_iter = {phase_min_iter}, phase_accept_ratio = {phase_accept_ratio}"
)
print(
    f"phase score weights: endpoint={phase_score_endpoint_weight}, "
    f"rollout={phase_score_rollout_weight}, score_batch={phase_score_batch}"
)
print(
    f"final refine: mode={final_refine_mode}, iters={final_refine_iters}, "
    f"patience={final_refine_patience}, accept_ratio={final_refine_accept_ratio}, "
    f"rollout_steps={final_refine_rollout_steps_env}"
)
print(
    f"model selection: batch={model_select_batch}, "
    f"rollout_steps={model_select_steps_env if model_select_steps_env > 0 else 'auto'}"
)
print(f"rollout_steps = {rollout_steps}, poincare_steps = {poincare_steps}, poincare_batch = {poincare_batch}")
print(
    f"plot_orbits = {plot_orbits}, plot_steps_cap = {plot_steps_cap}, "
    f"plot_select_mode = {plot_select_mode}, plot_pool_size = {plot_pool_size}, "
    f"plot_select_steps = {plot_select_steps}"
)
print("-" * 72)


def sho_potential(q):
    Aq = q @ A.T
    return 0.5 * (Aq * q).sum(dim=-1)


def sho_gradV(q):
    return q @ A.T


def sho_force(q):
    return -sho_gradV(q)


def ho_rhs(z):
    q = z[..., :2]
    p = z[..., 2:]
    return torch.cat((p, sho_force(q)), dim=-1)


def rk4_step(z, h):
    k1 = ho_rhs(z)
    k2 = ho_rhs(z + 0.5 * h * k1)
    k3 = ho_rhs(z + 0.5 * h * k2)
    k4 = ho_rhs(z + h * k3)
    return z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def propagate_true(z, dt, sub):
    h = dt / float(sub)
    z = z.clone()
    for _ in range(sub):
        z = rk4_step(z, h)
    return z


def teacher_rollout(z0, n_steps):
    z = z0.clone()
    seq = []
    for _ in range(n_steps):
        z = propagate_true(z, dt_model, teacher_sub_steps)
        seq.append(z.clone())
    return torch.stack(seq, dim=1)


def sample_ic(B, E_min, E_max=None):
    if E_max is None:
        E = torch.full((B,), float(E_min), device=device, dtype=torch.float64)
    else:
        E_lo = float(E_min)
        E_hi = float(E_max)
        if E_hi < E_lo:
            raise ValueError("sample_ic expected E_max >= E_min.")
        if abs(E_hi - E_lo) < 1e-15:
            E = torch.full((B,), E_lo, device=device, dtype=torch.float64)
        else:
            E = E_lo + (E_hi - E_lo) * torch.rand(B, device=device, dtype=torch.float64)

    u = torch.rand(B, device=device, dtype=torch.float64)
    phi_q = 2.0 * math.pi * torch.rand(B, device=device, dtype=torch.float64)
    uq = torch.stack((torch.cos(phi_q), torch.sin(phi_q)), dim=-1)
    Aq = (uq @ A) * uq
    denom_q = Aq.sum(dim=-1).clamp_min(1e-12)
    rq = torch.sqrt(2.0 * E * u / denom_q)
    q = rq.unsqueeze(-1) * uq

    phi_p = 2.0 * math.pi * torch.rand(B, device=device, dtype=torch.float64)
    up = torch.stack((torch.cos(phi_p), torch.sin(phi_p)), dim=-1)
    rp = torch.sqrt(2.0 * E * (1.0 - u))
    p = rp.unsqueeze(-1) * up
    return torch.cat((q, p), dim=-1)


def hamiltonian(z):
    q = z[..., :2]
    p = z[..., 2:]
    T = 0.5 * (p * p).sum(dim=-1)
    V = sho_potential(q)
    return T + V


def clone_state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def restore_state(module, snapshot):
    module.load_state_dict(snapshot, strict=False)


class FixedQuadraticResidualPotentialAdaptor(torch.nn.Module):
    """
    V(q) = 0.5 q^T A0 q + V_res(q), where A0 is fixed and V_res is learned.

    The residual remains fully generic; only the low-order baseline is fixed.
    Linear-algebra provider methods are delegated to the residual because the
    quadratic baseline has no trainable parameters during this stage.
    """

    def __init__(self, residual_provider, quad_matrix):
        super().__init__()
        self.residual = residual_provider
        self.pot = residual_provider
        self.segments = getattr(residual_provider, "segments", None)
        self.register_buffer("quad_matrix", quad_matrix.detach().clone())

    def num_parameters(self):
        return int(self.residual.num_parameters())

    def parameters(self, *a, **k):
        return self.residual.parameters(*a, **k)

    def named_parameters(self, *a, **k):
        return self.residual.named_parameters(*a, **k)

    def named_buffers(self, *a, **k):
        return self.residual.named_buffers(*a, **k)

    def blocks(self, *a, **k):
        for blk in self.residual.blocks(*a, **k):
            out = dict(blk)
            out["owner"] = id(self)
            yield out

    def pre_block(self, theta, **kw):
        if hasattr(self.residual, "pre_block"):
            return self.residual.pre_block(theta, **kw)
        return None

    def _quad_value(self, q):
        Aq = q @ self.quad_matrix.T
        return 0.5 * (Aq * q).sum(dim=1, keepdim=True)

    def _quad_grad(self, q):
        return q @ self.quad_matrix.T

    def _quad_hessian(self, q):
        return self.quad_matrix.unsqueeze(0).expand(q.shape[0], -1, -1)

    @staticmethod
    def _q_from_cache_or_x(cache_or_x):
        if isinstance(cache_or_x, dict):
            if "_sho_q" in cache_or_x:
                return cache_or_x["_sho_q"]
            if "x" in cache_or_x:
                return cache_or_x["x"]
            raise KeyError("Expected '_sho_q' or 'x' in cache.")
        return cache_or_x

    def forward(self, cache_or_x):
        q = self._q_from_cache_or_x(cache_or_x)
        if isinstance(cache_or_x, dict):
            if "_sho_f" not in cache_or_x:
                f_res = self.residual(cache_or_x)
                cache_or_x["_sho_f"] = f_res + self._quad_value(q)
            return cache_or_x["_sho_f"]
        return self.residual(q) + self._quad_value(q)

    def build_cache(self, data, **kw):
        if isinstance(data, (tuple, list)) and len(data) >= 2:
            x, y = data[0], data[1]
            y_shift = y - self._quad_value(x)
            c = self.residual.build_cache((x, y_shift), **kw)
            c["_sho_q"] = x
            f_res = c["f"] if "f" in c else self.residual(x)
            c["_sho_f"] = f_res + self._quad_value(x)
            c["x"] = x
            c["y"] = y
            c["f"] = c["_sho_f"]
            c["r"] = y - c["f"]
            return c

        c = self.residual.build_cache(data, **kw)
        if isinstance(c, dict) and "x" in c:
            q = c["x"]
        elif isinstance(data, (tuple, list)) and len(data) >= 1:
            q = data[0]
        else:
            q = data
        c["_sho_q"] = q
        c["_sho_f"] = c["f"] + self._quad_value(q)
        c["f"] = c["_sho_f"]
        return c

    def grad(self, cache_or_x):
        q = self._q_from_cache_or_x(cache_or_x)
        g_res = self.residual.grad(cache_or_x)
        if g_res.ndim == 3 and g_res.shape[1] == 1:
            return g_res + self._quad_grad(q).unsqueeze(1)
        if g_res.ndim == 2:
            return g_res + self._quad_grad(q)
        raise ValueError(f"Unexpected grad shape {tuple(g_res.shape)}")

    def grad_grad(self, cache_or_x):
        q = self._q_from_cache_or_x(cache_or_x)
        H_res = self.residual.grad_grad(cache_or_x)
        H0 = self._quad_hessian(q)
        if H_res.ndim == 4 and H_res.shape[1] == 1:
            return H_res + H0.unsqueeze(1)
        if H_res.ndim == 3:
            return H_res + H0
        raise ValueError(f"Unexpected Hessian shape {tuple(H_res.shape)}")

    def grad_analytic_jacobian(self, x, segments=None):
        seg = self.segments if segments is None else segments
        return self.residual.grad_analytic_jacobian(x, seg)

    def jvp(self, cache, v, out_dim=None):
        return self.residual.jvp(cache, v, out_dim=out_dim)

    def vjp(self, cache, w, out_dim=None):
        return self.residual.vjp(cache, w, out_dim=out_dim)

    def hvp(self, cache, v, out_dim=None):
        return self.residual.hvp(cache, v, out_dim=out_dim)

    def diag(self, cache, out_dim=None):
        return self.residual.diag(cache, out_dim=out_dim)

    def dense(self, cache, out_dim=None):
        return self.residual.dense(cache, out_dim=out_dim)


class TrainableQuadraticSPDModel(torch.nn.Module):
    """
    V(q) = 0.5 q^T A q with A parameterized as L L^T + eps I.

    This is a transferable low-order baseline: the matrix A is learned from
    trajectory data, but the potential is constrained to remain quadratic and
    positive definite. Initialization is intentionally generic and does not use
    the teacher matrix A.
    """

    def __init__(self, dim=2, dtype=torch.float64, device=None, eps=1.0e-6, init_scale=1.0):
        super().__init__()
        if dim != 2:
            raise ValueError("TrainableQuadraticSPDModel currently supports dim=2 only.")
        if init_scale <= 0.0:
            raise ValueError("TrainableQuadraticSPDModel init_scale must be > 0.")
        self.dim = int(dim)
        self.eps = float(eps)
        self.Nout_size = 1
        self.num_segments = 1
        self.register_buffer("all_global_map", torch.arange(3, dtype=torch.long, device=device))
        init_diag = math.sqrt(float(init_scale))
        init_diag_t = torch.tensor(init_diag, dtype=dtype, device=device)
        raw_diag = torch.log(torch.expm1((init_diag_t - self.eps).clamp_min(1.0e-12)))
        self.l11_raw = torch.nn.Parameter(raw_diag.detach().clone())
        self.l21 = torch.nn.Parameter(torch.zeros((), dtype=dtype, device=device))
        self.l22_raw = torch.nn.Parameter(raw_diag.detach().clone())

    @property
    def dtype(self):
        return self.l11_raw.dtype

    @property
    def device(self):
        return self.l11_raw.device

    def num_parameters(self):
        return 3

    def build_global_map_for_all_segments(self, all_segments, block_size):
        # Single unsegmented block: OSTP and TSOP order are identical.
        self.all_global_map = torch.arange(self.num_parameters(), dtype=torch.long, device=self.device)

    def update_model_parameters(self, vec):
        vec = vec.to(device=self.device, dtype=self.dtype).reshape(-1)
        if vec.numel() != self.num_parameters():
            raise ValueError(
                f"TrainableQuadraticSPDModel expected {self.num_parameters()} parameters, got {vec.numel()}."
            )
        with torch.no_grad():
            self.l11_raw.copy_(vec[0])
            self.l21.copy_(vec[1])
            self.l22_raw.copy_(vec[2])

    def _refresh_parameters_from_fixed(self):
        # NestyNet segmented models sync Parameter views from fixed tensors here.
        # This quadratic model stores the trainable tensors directly as Parameters,
        # so there is nothing to refresh.
        return

    def _diag_from_raw(self, raw):
        return torch.nn.functional.softplus(raw) + self.eps

    def factor(self):
        L = torch.zeros(self.dim, self.dim, dtype=self.l11_raw.dtype, device=self.l11_raw.device)
        L[0, 0] = self._diag_from_raw(self.l11_raw)
        L[1, 0] = self.l21
        L[1, 1] = self._diag_from_raw(self.l22_raw)
        return L

    def matrix(self):
        L = self.factor()
        return L @ L.T

    def forward(self, q):
        Aeff = self.matrix()
        Aq = q @ Aeff.T
        return 0.5 * (Aq * q).sum(dim=-1, keepdim=True)


class QuadraticPotentialAdaptor(AutogradAdaptor):
    def __init__(self, net: TrainableQuadraticSPDModel):
        super().__init__(net)
        self.segments = None

    @staticmethod
    def _x_from_cache_or_x(cache_or_x):
        return cache_or_x["x"] if isinstance(cache_or_x, dict) else cache_or_x

    def grad(self, cache_or_x, out_dim=None, allow_unused=False):
        x = self._x_from_cache_or_x(cache_or_x)
        g = x @ self.model.matrix().T
        if out_dim is None:
            return g.unsqueeze(1)
        return g

    def grad_grad(self, cache_or_x, out_dim=None, allow_unused=False):
        x = self._x_from_cache_or_x(cache_or_x)
        Aeff = self.model.matrix()
        H = Aeff.unsqueeze(0).expand(x.shape[0], -1, -1)
        if out_dim is None:
            return H.unsqueeze(1)
        return H

    def grad_analytic_jacobian(self, cache_or_x, segments=None):
        if isinstance(cache_or_x, dict):
            x = cache_or_x["x"]
        else:
            x = cache_or_x

        qx = x[:, 0]
        qy = x[:, 1]
        d1 = self.model._diag_from_raw(self.model.l11_raw)
        d2 = self.model._diag_from_raw(self.model.l22_raw)
        s1 = torch.sigmoid(self.model.l11_raw)
        s2 = torch.sigmoid(self.model.l22_raw)
        l21 = self.model.l21

        # d(grad V)/dtheta = (dA/dtheta) q, with theta = [l11_raw, l21, l22_raw].
        j_r1 = torch.stack(
            (
                2.0 * d1 * s1 * qx + l21 * s1 * qy,
                l21 * s1 * qx,
            ),
            dim=1,
        )
        j_l21 = torch.stack(
            (
                d1 * qy,
                d1 * qx + 2.0 * l21 * qy,
            ),
            dim=1,
        )
        j_r2 = torch.stack(
            (
                torch.zeros_like(qx),
                2.0 * d2 * s2 * qy,
            ),
            dim=1,
        )
        J = torch.stack((j_r1, j_l21, j_r2), dim=-1)  # [B, 2, 3]
        return J.unsqueeze(1)  # [B, 1, 2, 3]


def build_dynamics_model(pot):
    stages = [LeapfrogStepAdaptor(pot, dt_model, trainable=(i == 0)) for i in range(N_steps)]
    model = DSSA(*stages, loss_mode=loss_mode).to(device)
    if hasattr(model, "set_loss_mode"):
        model.set_loss_mode(loss_mode)
    model.set_active_steps(N_steps)

    with torch.no_grad():
        for p in model.parameters():
            if p.dtype.is_floating_point:
                p.add_(1e-8 * torch.randn_like(p))

    return model


def make_segmented_residual_potential():
    net = nestynet.nets.NestyNet_Model(
        g_model_name,
        Nout_size=1,
        Nx_size=2,
        num_segments=num_segments,
        model_scale=model_scale,
        dtype=torch.float64,
        device=device,
    ).to(device)
    return SegmentedAdaptor(net, segments=torch.arange(num_segments, device=device))


def make_model_and_potential(family=None, *, baseline_matrix=None, seed_offset=0):
    family = potential_family if family is None else family
    torch.manual_seed(seed_model + int(seed_offset))

    if family == "quadratic":
        quad_model = TrainableQuadraticSPDModel(
            dtype=torch.float64,
            device=device,
            init_scale=quad_init_scale,
        ).to(device)
        pot = QuadraticPotentialAdaptor(quad_model).to(device)
    elif family == "segmented":
        pot = make_segmented_residual_potential()
    elif family == "hybrid":
        if baseline_matrix is None:
            raise ValueError("Hybrid potential construction requires a learned baseline matrix.")
        pot_res = make_segmented_residual_potential()
        pot = FixedQuadraticResidualPotentialAdaptor(pot_res, baseline_matrix).to(device)
    else:
        raise ValueError(f"Unsupported potential family '{family}'.")

    return build_dynamics_model(pot), pot


def objective_mse(model, z0, targets):
    with torch.no_grad():
        cache = model.build_cache((z0, targets))
        r = model.residuals(cache)
        return (r * r).mean().item()


def phase_targets_for(y_seq, mode):
    if mode == "prefix":
        return y_seq
    return y_seq[:, -1, :]


def phase_targets(y_seq):
    return phase_targets_for(y_seq, loss_mode)


@torch.no_grad()
def rollout_model_one_step(model, z0, n_steps):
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


def final_state_mse(model, z0, y_final):
    with torch.no_grad():
        z_pred_final = model(z0)
        return ((z_pred_final - y_final) ** 2).mean().item()


def rollout_seq_mse(model, z0, y_seq):
    with torch.no_grad():
        tr_pred = rollout_model_one_step(model, z0, y_seq.shape[1])[:, 1:, :]
        return ((tr_pred - y_seq) ** 2).mean().item()


def phase_validation_score(model, z0, y_seq, mode):
    targets = phase_targets_for(y_seq, mode)
    obj = objective_mse(model, z0, targets)
    endpoint = final_state_mse(model, z0, y_seq[:, -1, :])
    rollout = None
    score = obj + phase_score_endpoint_weight * endpoint
    if phase_score_rollout_weight > 0.0 and y_seq.shape[1] > 1:
        rollout = rollout_seq_mse(model, z0, y_seq)
        score = score + phase_score_rollout_weight * rollout
    return score, obj, endpoint, rollout


@torch.no_grad()
def choose_overlay_ics(model, n_plot, n_pool, n_steps, E_plot, select_steps, mode):
    z0_pool = sample_ic(n_pool, E_plot)
    sel = int(select_steps)
    if sel <= 0:
        sel = max(1, n_steps // 2)
    sel = min(sel, n_steps)
    # Score on short rollouts for speed, then plot selected ICs on the full horizon.
    tr_true_pool = teacher_rollout(z0_pool, sel)
    tr_pred_pool = rollout_model_one_step(model, z0_pool, sel)[:, 1:, :]
    rel = (
        torch.norm(tr_pred_pool - tr_true_pool, dim=-1)
        / (torch.norm(tr_true_pool, dim=-1) + 1e-12)
    ).mean(dim=1)
    order = torch.argsort(rel)

    if mode == "best":
        chosen = order[:n_plot]
    elif mode == "random":
        chosen = torch.randperm(n_pool, device=rel.device)[:n_plot]
    else:
        quantiles = torch.linspace(0.2, 0.8, n_plot, device=rel.device)
        q_idx = torch.clamp((quantiles * float(n_pool - 1)).round().long(), 0, n_pool - 1)
        chosen = order[q_idx]

    rank = torch.empty_like(order)
    rank[order] = torch.arange(n_pool, device=order.device)
    pct = rank[chosen].to(torch.float64) / float(max(1, n_pool - 1))
    return z0_pool[chosen], rel[chosen], rel, sel, pct


def _grad_to_vec(g):
    if g.ndim == 3 and g.shape[1] == 1:
        return g[:, 0, :]
    if g.ndim == 2:
        return g
    raise ValueError(f"Unexpected gradient shape {tuple(g.shape)}")


def fit_force_diagnostics(pot_provider, E_diag, n_points=4096):
    z = sample_ic(n_points, E_diag)
    q = z[:, :2]

    with torch.no_grad():
        dV_pred = _grad_to_vec(pot_provider.grad(q))
        F_pred = -dV_pred
        F_true = sho_force(q)

        force_mse = ((F_pred - F_true) ** 2).mean().item()
        force_rel = (
            torch.norm(F_pred - F_true, dim=1) / (torch.norm(F_true, dim=1) + 1e-12)
        ).mean().item()

        V_true = sho_potential(q)
        V_pred = pot_provider(q).squeeze(-1)
        V_centered_mse = (
            ((V_pred - V_pred.mean()) - (V_true - V_true.mean())) ** 2
        ).mean().item()

        H_pred = pot_provider.grad_grad(q)
        if H_pred.ndim == 4 and H_pred.shape[1] == 1:
            H_pred = H_pred[:, 0, :, :]
        H_mean = H_pred.mean(dim=0)
        H_rel = (
            torch.norm(H_mean - A) / (torch.norm(A) + 1e-12)
        ).item()

    return force_mse, force_rel, V_centered_mse, H_rel, H_mean


@torch.no_grad()
def poincare_section_model(model, z0, n_steps):
    prev_active = getattr(model, "_N_active", None)
    model.set_active_steps(1)

    z = z0.clone()
    hits = []
    for _ in range(n_steps):
        z_prev = z.clone()
        z = model(z)
        y_prev = z_prev[:, 1]
        y_curr = z[:, 1]
        mask = (y_prev < 0.0) & (y_curr >= 0.0) & (z[:, 3] > 0.0)
        if mask.any():
            a = y_prev[mask]
            b = y_curr[mask]
            w = (-a) / (b - a + 1e-12)
            x_cross = (1.0 - w) * z_prev[mask, 0] + w * z[mask, 0]
            px_cross = (1.0 - w) * z_prev[mask, 2] + w * z[mask, 2]
            hits.append(torch.stack((x_cross, px_cross), dim=-1))

    if prev_active is not None:
        model.set_active_steps(prev_active)

    if hits:
        return torch.cat(hits, dim=0)
    return torch.empty(0, 2, dtype=torch.float64, device=device)


@torch.no_grad()
def poincare_section_true(z0, n_steps):
    z = z0.clone()
    hits = []
    for _ in range(n_steps):
        z_prev = z.clone()
        z = propagate_true(z, dt_model, teacher_sub_steps)
        y_prev = z_prev[:, 1]
        y_curr = z[:, 1]
        mask = (y_prev < 0.0) & (y_curr >= 0.0) & (z[:, 3] > 0.0)
        if mask.any():
            a = y_prev[mask]
            b = y_curr[mask]
            w = (-a) / (b - a + 1e-12)
            x_cross = (1.0 - w) * z_prev[mask, 0] + w * z[mask, 0]
            px_cross = (1.0 - w) * z_prev[mask, 2] + w * z[mask, 2]
            hits.append(torch.stack((x_cross, px_cross), dim=-1))

    if hits:
        return torch.cat(hits, dim=0)
    return torch.empty(0, 2, dtype=torch.float64, device=device)


@torch.no_grad()
def potential_grid_eval(pot_provider, q_lim, n_grid):
    xs = torch.linspace(-q_lim, q_lim, n_grid, dtype=torch.float64, device=device)
    ys = torch.linspace(-q_lim, q_lim, n_grid, dtype=torch.float64, device=device)
    X, Y = torch.meshgrid(xs, ys, indexing="xy")
    q = torch.stack((X.reshape(-1), Y.reshape(-1)), dim=-1)

    V_true = sho_potential(q).reshape(n_grid, n_grid)
    V_pred = pot_provider(q).squeeze(-1).reshape(n_grid, n_grid)
    dV = V_pred - V_true
    return X, Y, V_true, V_pred, dV


def run_final_refinement(model, pot, z0_train, y_train_seq, z0_val, y_val_seq, effective_steps):
    if final_refine_mode == "off" or final_refine_iters == 0:
        return None

    prev_loss_mode = getattr(model, "loss_mode", loss_mode)
    if hasattr(model, "set_loss_mode"):
        model.set_loss_mode(final_refine_mode)
    model.set_active_steps(effective_steps)

    train_targets = phase_targets_for(y_train_seq, final_refine_mode)
    dl_train = DataLoader(
        TensorDataset(z0_train, train_targets),
        batch_size=min(batch_size, len(z0_train)),
        shuffle=True,
    )
    resmods_factory = lambda _, _dl=dl_train: ResidualsModule([model], _dl, device)
    cfg = LMConfig(
        verbose=True,
        iter_info=10,
        LM_strategy="direct_solve",
        max_iter=final_refine_iters,
        chisq_tol=1e-20,
        max_lam_at_cap_rejects=max_lam_cap_rejects,
        use_rho_with_marquardt=True,
        rho_hi=0.6,
        rho_lo=0.1,
        backtrack_max_tries=10,
    )
    opt = Predictive_LM_Optimizer(model.parameters(), [resmods_factory], cfg=cfg)
    refine_rollout_steps = (
        min(rollout_steps, max(64, 4 * effective_steps))
        if final_refine_rollout_steps_env < 0
        else max(effective_steps, final_refine_rollout_steps_env)
    )
    y_val_roll_seq = (
        y_val_seq
        if refine_rollout_steps == y_val_seq.shape[1]
        else teacher_rollout(z0_val, refine_rollout_steps)
    )

    def refine_score():
        obj = objective_mse(model, z0_val, phase_targets_for(y_val_seq, final_refine_mode))
        endpoint = final_state_mse(model, z0_val, y_val_seq[:, -1, :])
        rollout_probe = rollout_seq_mse(model, z0_val, y_val_roll_seq)
        score = obj + phase_score_endpoint_weight * endpoint + phase_score_rollout_weight * rollout_probe
        return score, obj, endpoint, rollout_probe

    score_before, obj_before, end_before, roll_before = refine_score()
    snapshot_start = clone_state(pot)
    snapshot_best = snapshot_start
    score_best = score_before
    no_improve = 0

    print("\nFinal refinement")
    print("-" * 72)
    print(
        f"mode={final_refine_mode}, score_before={score_before:.3e}, "
        f"objective={obj_before:.3e}, endpoint={end_before:.3e}"
        + f", rollout={roll_before:.3e}, rollout_steps={refine_rollout_steps}"
    )

    for epoch in range(final_refine_iters):
        _loss_train, _ = opt.step()
        score_epoch, _, _, _ = refine_score()
        improved = math.isfinite(score_epoch) and score_epoch < score_best
        if improved:
            score_best = score_epoch
            snapshot_best = clone_state(pot)
            no_improve = 0
        else:
            no_improve += 1

        if opt.state.get("halt", False):
            print(f"  Halted at refine iter {epoch}")
            break
        if no_improve >= final_refine_patience:
            print(
                f"  Early stop at refine iter {epoch}: "
                f"no score improvement for {final_refine_patience} steps."
            )
            break

    restore_state(pot, snapshot_best)
    score_after, obj_after, end_after, roll_after = refine_score()
    accepted = (
        math.isfinite(score_after)
        and score_after <= final_refine_accept_ratio * max(score_before, 1e-30)
    )
    if accepted:
        print(
            f"accepted: score_after={score_after:.3e}, objective={obj_after:.3e}, "
            f"endpoint={end_after:.3e}, rollout={roll_after:.3e}"
        )
    else:
        restore_state(pot, snapshot_start)
        score_after, obj_after, end_after, roll_after = refine_score()
        print(
            f"rejected: kept pre-refine parameters with score={score_after:.3e}, "
            f"objective={obj_after:.3e}, endpoint={end_after:.3e}, rollout={roll_after:.3e}"
        )

    if hasattr(model, "set_loss_mode"):
        model.set_loss_mode(prev_loss_mode)

    return accepted


@torch.no_grad()
def rollout_relative_stats(model, z0, n_steps, true_seq=None):
    tr_true = teacher_rollout(z0, n_steps) if true_seq is None else true_seq
    tr_pred = rollout_model_one_step(model, z0, n_steps)[:, 1:, :]
    rel_bt = torch.norm(tr_pred - tr_true, dim=-1) / (torch.norm(tr_true, dim=-1) + 1e-12)
    per_ic = rel_bt.mean(dim=1)
    return dict(
        tr_true=tr_true,
        tr_pred=tr_pred,
        mse=((tr_pred - tr_true) ** 2).mean().item(),
        mean=rel_bt.mean().item(),
        max_ic=per_ic.max().item(),
        q95_ic=torch.quantile(per_ic, 0.95).item(),
    )


def model_selection_score(model, z0, n_steps, true_seq=None):
    stats = rollout_relative_stats(model, z0, n_steps, true_seq=true_seq)
    score = stats["mean"] + 0.5 * stats["q95_ic"]
    return score, stats


def train_curriculum_stage(stage_label, model, pot, z0_train, z0_val, y_train_by_steps, y_val_by_steps):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    score_batch = min(phase_score_batch, len(z0_val))
    z0_val_score = z0_val[:score_batch]
    y_val_score_by_steps = {k: y[:score_batch] for k, y in y_val_by_steps.items()}

    print(f"\nTraining stage: {stage_label}")
    print("=" * 72)
    print(f"Total trainable parameters: {total_params}")
    print(f"Model: {model}")
    print("-" * 72)

    accepted_steps = 1
    for i_phase, k_phase in enumerate(step_schedule):
        model.set_active_steps(k_phase)
        score_before, obj_before, end_before, roll_before = phase_validation_score(
            model, z0_val_score, y_val_score_by_steps[k_phase], loss_mode
        )
        snapshot_start = clone_state(pot)
        snapshot_best = snapshot_start
        score_best = score_before
        no_improve = 0

        dl_train = DataLoader(
            TensorDataset(z0_train, phase_targets(y_train_by_steps[k_phase])),
            batch_size=min(batch_size, len(z0_train)),
            shuffle=True,
        )
        resmods_factory = lambda _, _dl=dl_train: ResidualsModule([model], _dl, device)
        cfg = LMConfig(
            verbose=True,
            iter_info=10,
            LM_strategy="direct_solve",
            max_iter=phase_max_iter,
            chisq_tol=1e-20,
            max_lam_at_cap_rejects=max_lam_cap_rejects,
            use_rho_with_marquardt=True,
            rho_hi=0.6,
            rho_lo=0.1,
            backtrack_max_tries=10,
        )
        opt = Predictive_LM_Optimizer(model.parameters(), [resmods_factory], cfg=cfg)

        print(f"\nPhase {i_phase + 1}/{len(step_schedule)}: horizon={k_phase}")
        print(
            f"  Val score before phase: {score_before:.3e} "
            f"(objective={obj_before:.3e}, endpoint={end_before:.3e}"
            + (f", rollout={roll_before:.3e}" if roll_before is not None else "")
            + ")"
        )

        phase_halted = False
        for epoch in range(phase_max_iter):
            _loss_train, _ = opt.step()
            score_epoch, _, _, _ = phase_validation_score(
                model, z0_val_score, y_val_score_by_steps[k_phase], loss_mode
            )
            improved = math.isfinite(score_epoch) and score_epoch < score_best
            if improved:
                score_best = score_epoch
                snapshot_best = clone_state(pot)
                no_improve = 0
            else:
                no_improve += 1

            if opt.state.get("halt", False):
                print(f"  Halted at phase iter {epoch}")
                phase_halted = True
                break
            if (epoch + 1) >= phase_min_iter and no_improve >= phase_patience:
                print(
                    f"  Early stop at phase iter {epoch}: "
                    f"no validation improvement for {phase_patience} steps."
                )
                break

        restore_state(pot, snapshot_best)
        score_after, obj_after, end_after, roll_after = phase_validation_score(
            model, z0_val_score, y_val_score_by_steps[k_phase], loss_mode
        )
        print(f"  Best val score in phase: {score_best:.3e}")
        print(
            f"  Val score after phase:  {score_after:.3e} "
            f"(objective={obj_after:.3e}, endpoint={end_after:.3e}"
            + (f", rollout={roll_after:.3e}" if roll_after is not None else "")
            + ")"
        )

        accepted = (
            math.isfinite(score_after)
            and score_after <= phase_accept_ratio * max(score_before, 1e-30)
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

        if not phase_halted:
            print(f"  Reached max phase iterations ({phase_max_iter})")

    effective_steps = accepted_steps
    if effective_steps < N_steps:
        print(f"\nRequested SHO_STEPS={N_steps}, stable curriculum reached {effective_steps}.")

    model.set_active_steps(effective_steps)
    print("=" * 72)
    print(f"Stage complete: {stage_label}")

    run_final_refinement(
        model=model,
        pot=pot,
        z0_train=z0_train,
        y_train_seq=y_train_by_steps[effective_steps],
        z0_val=z0_val_score,
        y_val_seq=y_val_score_by_steps[effective_steps],
        effective_steps=effective_steps,
    )

    return {
        "label": stage_label,
        "model": model,
        "pot": pot,
        "effective_steps": effective_steps,
        "total_params": total_params,
    }


def main():
    train_energy_min = energy_shell * energy_min_factor
    train_energy_max = energy_shell * energy_max_factor
    model_select_steps = (
        max(rollout_steps, 6 * N_steps) if model_select_steps_env < 0 else model_select_steps_env
    )

    torch.manual_seed(seed_data)
    z0_train = sample_ic(N_train, train_energy_min, train_energy_max)
    z0_val = sample_ic(N_val, train_energy_min, train_energy_max)
    y_train_by_steps = {k: teacher_rollout(z0_train, k) for k in step_schedule}
    y_val_by_steps = {k: teacher_rollout(z0_val, k) for k in step_schedule}

    torch.manual_seed(seed_data + 1)
    z0_select = sample_ic(min(model_select_batch, N_val), train_energy_min, train_energy_max)
    y_select_roll = teacher_rollout(z0_select, model_select_steps)

    q_data_max = max(
        z0_train[:, :2].abs().max().item(),
        z0_val[:, :2].abs().max().item(),
        z0_select[:, :2].abs().max().item(),
    )
    q_plot_lim = (1.0 + plot_margin) * q_data_max

    print(
        f"Train z0 shape: {z0_train.shape}, final target shape: {y_train_by_steps[N_steps].shape}"
    )
    print(
        f"Val z0 shape:   {z0_val.shape}, final target shape:   {y_val_by_steps[N_steps].shape}"
    )
    print(
        f"Selection holdout: {z0_select.shape}, rollout steps = {model_select_steps}"
    )
    print(f"Potential-map plot limit q_lim = {q_plot_lim:.3f}")
    print("-" * 72)

    if potential_family == "hybrid":
        baseline_model, baseline_pot = make_model_and_potential("quadratic", seed_offset=0)
        baseline_result = train_curriculum_stage(
            "quadratic baseline",
            baseline_model,
            baseline_pot,
            z0_train,
            z0_val,
            y_train_by_steps,
            y_val_by_steps,
        )
        with torch.no_grad():
            baseline_matrix = baseline_pot.model.matrix().detach().clone()
        baseline_score, baseline_sel_stats = model_selection_score(
            baseline_result["model"], z0_select, model_select_steps, true_seq=y_select_roll
        )
        print("Learned quadratic baseline matrix:")
        print(baseline_matrix.detach().cpu())
        print(
            f"Baseline holdout score={baseline_score:.3e} "
            f"(mean={baseline_sel_stats['mean']:.3e}, q95={baseline_sel_stats['q95_ic']:.3e})"
        )

        final_result = baseline_result
        final_family_label = "quadratic baseline"
        if learn_residual:
            if baseline_score <= hybrid_skip_score:
                print(
                    "Skipped residual stage; quadratic baseline already satisfies "
                    "the holdout rollout threshold."
                )
            else:
                hybrid_model, hybrid_pot = make_model_and_potential(
                    "hybrid",
                    baseline_matrix=baseline_matrix,
                    seed_offset=1000,
                )
                hybrid_result = train_curriculum_stage(
                    "quadratic baseline + segmented residual",
                    hybrid_model,
                    hybrid_pot,
                    z0_train,
                    z0_val,
                    y_train_by_steps,
                    y_val_by_steps,
                )

                hybrid_score, hybrid_sel_stats = model_selection_score(
                    hybrid_result["model"], z0_select, model_select_steps, true_seq=y_select_roll
                )

                print("\nHybrid model selection")
                print("-" * 72)
                print(
                    f"baseline score={baseline_score:.3e} "
                    f"(mean={baseline_sel_stats['mean']:.3e}, q95={baseline_sel_stats['q95_ic']:.3e})"
                )
                print(
                    f"hybrid   score={hybrid_score:.3e} "
                    f"(mean={hybrid_sel_stats['mean']:.3e}, q95={hybrid_sel_stats['q95_ic']:.3e})"
                )

                accept_hybrid = (
                    math.isfinite(hybrid_score)
                    and hybrid_score <= hybrid_accept_ratio * max(baseline_score, 1e-30)
                )
                if accept_hybrid:
                    final_result = hybrid_result
                    final_family_label = "hybrid"
                    print("Accepted hybrid residual stage.")
                else:
                    print(
                        "Kept quadratic baseline; residual stage did not earn enough "
                        "rollout improvement."
                    )
        else:
            print("Hybrid residual stage disabled; using quadratic baseline only.")
    else:
        model, pot = make_model_and_potential(potential_family, seed_offset=0)
        final_result = train_curriculum_stage(
            potential_family,
            model,
            pot,
            z0_train,
            z0_val,
            y_train_by_steps,
            y_val_by_steps,
        )
        final_family_label = potential_family

    model = final_result["model"]
    pot = final_result["pot"]
    effective_steps = final_result["effective_steps"]
    model.set_active_steps(effective_steps)

    y_val_seq = y_val_by_steps[effective_steps]
    y_val_final = y_val_seq[:, -1, :]
    with torch.no_grad():
        z_pred_final = model(z0_val)
        state_mse = ((z_pred_final - y_val_final) ** 2).mean().item()
        state_rel = (
            torch.norm(z_pred_final - y_val_final, dim=1)
            / (torch.norm(y_val_final, dim=1) + 1e-12)
        ).mean().item()
    objective_mse_val = objective_mse(model, z0_val, phase_targets(y_val_seq))

    force_mse, force_rel, V_centered_mse, H_rel, H_mean = fit_force_diagnostics(
        pot, energy_shell
    )

    roll_B = min(192, N_val)
    z0_roll = z0_val[:roll_B]
    rollout_stats = rollout_relative_stats(model, z0_roll, rollout_steps)
    tr_true = rollout_stats["tr_true"]
    tr_pred = rollout_stats["tr_pred"]
    traj_mse = rollout_stats["mse"]
    traj_rel = rollout_stats["mean"]
    traj_rel_max_ic = rollout_stats["max_ic"]
    traj_rel_q95_ic = rollout_stats["q95_ic"]

    E_true = hamiltonian(tr_true)
    E_pred = hamiltonian(tr_pred)
    E_true_drift = E_true - E_true[:, :1]
    E_pred_drift = E_pred - E_pred[:, :1]
    E_true_drift_rms = torch.sqrt((E_true_drift.square()).mean()).item()
    E_pred_drift_rms = torch.sqrt((E_pred_drift.square()).mean()).item()

    print("\nValidation summary")
    print("-" * 72)
    print(f"Selected model family:                            {final_family_label}")
    print(f"Final-state MSE ({effective_steps} steps):           {state_mse:.3e}")
    print(f"Final-state relative L2 mean:                      {state_rel:.3e}")
    print(f"{loss_mode.capitalize()} objective MSE ({effective_steps} steps):      {objective_mse_val:.3e}")
    print(f"Force MSE on random points:                        {force_mse:.3e}")
    print(f"Force relative L2 mean:                            {force_rel:.3e}")
    print(f"Centered potential MSE:                            {V_centered_mse:.3e}")
    print(f"Hessian relative error (mean d2V vs A):            {H_rel:.3e}")
    print(f"Rollout trajectory MSE ({rollout_steps} steps):        {traj_mse:.3e}")
    print(f"Rollout relative L2 mean:                          {traj_rel:.3e}")
    print(f"Rollout relative L2 max over IC means:             {traj_rel_max_ic:.3e}")
    print(f"Rollout relative L2 95th-pct over IC means:        {traj_rel_q95_ic:.3e}")
    print(f"True energy-drift RMS:                             {E_true_drift_rms:.3e}")
    print(f"Pred energy-drift RMS:                             {E_pred_drift_rms:.3e}")
    if target_max_rel > 0.0:
        pass_fail = "PASS" if traj_rel_max_ic <= target_max_rel else "FAIL"
        print(
            f"Target max-IC rollout rel <= {target_max_rel:.3e}:           "
            f"{pass_fail}"
        )
    print("Mean learned Hessian (d2V):")
    print(H_mean.detach().cpu())

    print("\nComputing Poincare sections...")
    z0_poincare = sample_ic(poincare_batch, energy_shell)
    P_true = poincare_section_true(z0_poincare, poincare_steps)
    P_pred = poincare_section_model(model, z0_poincare, poincare_steps)
    print(f"Poincare points (true):   {P_true.shape[0]}")
    print(f"Poincare points (learned): {P_pred.shape[0]}")

    approx_period = 2.0 * math.pi / omega_min
    plot_steps = min(
        plot_steps_cap,
        max(300, int(round(plot_orbits * approx_period / dt_model))),
    )
    t_plot = plot_steps * dt_model
    print(
        f"Plot horizon: steps={plot_steps}, physical time={t_plot:.3f}, "
        f"~{t_plot / approx_period:.2f} slow-mode orbit(s)"
    )

    n_orbits_plot = 3
    if plot_select_mode != "none":
        z0_plot, rel_sel, rel_pool, sel_steps, pct_sel = choose_overlay_ics(
            model=model,
            n_plot=n_orbits_plot,
            n_pool=max(plot_pool_size, n_orbits_plot),
            n_steps=plot_steps,
            E_plot=energy_shell,
            select_steps=plot_select_steps,
            mode=plot_select_mode,
        )
        tr_true_plot = teacher_rollout(z0_plot, plot_steps)
        tr_pred_plot = rollout_model_one_step(model, z0_plot, plot_steps)[:, 1:, :]
        print(
            f"Orbit overlay selection mode='{plot_select_mode}' over "
            f"{max(plot_pool_size, n_orbits_plot)} ICs, scored on first {sel_steps} steps."
        )
        print(
            f"Selected rollout-relative errors: "
            f"{', '.join(f'{v:.3e}' for v in rel_sel.tolist())}"
        )
        print(
            f"Selected error percentiles in pool: "
            f"{', '.join(f'{100.0 * p:.1f}%' for p in pct_sel.tolist())}; "
            f"pool median={rel_pool.median().item():.3e}, "
            f"pool 90th={rel_pool.quantile(0.90).item():.3e}"
        )
    else:
        z0_plot = sample_ic(n_orbits_plot, energy_shell)
        tr_true_plot = teacher_rollout(z0_plot, plot_steps)
        tr_pred_plot = rollout_model_one_step(model, z0_plot, plot_steps)[:, 1:, :]

    with torch.no_grad():
        Xg, Yg, Vt, Vp, dV = potential_grid_eval(pot, q_plot_lim, plot_grid_n)

    if plt is None:
        print(f"Plot skipped: matplotlib unavailable ({PLOT_IMPORT_ERROR})")
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    ax = axes[0, 0]
    colors = ["C0", "C1", "C2"]
    for i in range(tr_true_plot.size(0)):
        ax.plot(
            tr_true_plot[i, :, 0].cpu(),
            tr_true_plot[i, :, 1].cpu(),
            "--",
            color=colors[i % len(colors)],
            lw=1.2,
            alpha=0.8,
            label="teacher" if i == 0 else None,
        )
        ax.plot(
            tr_pred_plot[i, :, 0].cpu(),
            tr_pred_plot[i, :, 1].cpu(),
            "-",
            color=colors[i % len(colors)],
            lw=1.2,
            alpha=0.9,
            label="learned" if i == 0 else None,
        )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Orbit Overlay: teacher (--) vs learned (-)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    if P_true.numel():
        ax.scatter(
            P_true[:, 0].cpu(),
            P_true[:, 1].cpu(),
            s=5,
            alpha=0.40,
            label="teacher",
        )
    if P_pred.numel():
        ax.scatter(
            P_pred[:, 0].cpu(),
            P_pred[:, 1].cpu(),
            s=5,
            alpha=0.40,
            label="learned",
        )
    ax.set_xlabel("x (y=0, p_y>0)")
    ax.set_ylabel("p_x")
    ax.set_title("Poincare Section")
    ax.grid(True, alpha=0.3)
    if P_true.numel() or P_pred.numel():
        ax.legend(fontsize=8)

    ax = axes[1, 0]
    t_idx = torch.arange(E_true_drift.shape[1], dtype=torch.float64) * dt_model
    med_true = E_true_drift.median(dim=0).values.cpu()
    med_pred = E_pred_drift.median(dim=0).values.cpu()
    q90_pred = torch.quantile(E_pred_drift, 0.90, dim=0).cpu()
    ax.plot(t_idx, med_true, "--", lw=1.1, label="true median dE")
    ax.plot(t_idx, med_pred, "-", lw=1.2, label="learned median dE")
    ax.plot(t_idx, q90_pred, "-", lw=1.0, alpha=0.7, label="learned 90th dE")
    ax.set_xlabel("time")
    ax.set_ylabel("Delta E")
    ax.set_title("Energy Drift")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    im = ax.contourf(Xg.cpu(), Yg.cpu(), dV.cpu(), levels=31, cmap="coolwarm")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("V_pred - V_true")
    ax.contour(Xg.cpu(), Yg.cpu(), Vt.cpu(), levels=10, colors="k", linewidths=0.4, alpha=0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Potential Mismatch")
    ax.set_aspect("equal", "box")

    fig.suptitle(
        f"SHO curriculum | family={final_family_label}, steps={effective_steps}/{N_steps}, "
        f"rollout rel={traj_rel:.2e}, force rel={force_rel:.2e}",
        fontsize=11,
    )

    out_dir = os.path.dirname(plot_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=170)
    print(f"Saved diagnostics to {plot_path}")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
