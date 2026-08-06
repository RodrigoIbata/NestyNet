# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Joint Plummer density and conditional-velocity DF fit.

This is the next step after ``fit_plummer_conditional_velocity.py``.  The DF is

    f(x, v) = rho_alpha(x) v_esc(x)^-3 q_beta(v / v_esc(x)),

where ``rho_alpha`` is a normalized, rotationally invariant
``Spherical_Density_Model`` over Cartesian ``(x,y,z)`` and ``q_beta`` is the
same normalized 3D ``P_Model``/``T_Model`` used in the conditional-velocity
experiment.  The Plummer potential is still fixed in this first joint test.

The LM provider assembles the likelihood and optional CBE residual from the
analytic value, input-gradient, and parameter-Jacobian APIs of the two models.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

MPL_CACHE_DIR = Path(tempfile.gettempdir()) / "nestynet_plummer_mpl_cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

EXAMPLE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXAMPLE_DIR))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import fit_plummer_conditional_velocity as condvel  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plummer_utils as base  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

import nestynet  # noqa: E402
from nestynet.adaptors._protocols import LAProvider  # noqa: E402

dtype = base.dtype
device = base.device


def make_loader(z):
    y = torch.ones(z.shape[0], 1, dtype=dtype, device=device)
    return DataLoader(TensorDataset(z, y), batch_size=z.shape[0], shuffle=False, drop_last=False)


def _safe_quantile(values, q):
    q_t = torch.as_tensor(float(q), dtype=values.dtype, device=values.device).clamp(0.0, 1.0)
    return torch.quantile(values.reshape(-1), q_t)


def _jac_ostp_to_param_order(jac, leaf):
    """Convert per-segment analytic columns to ``leaf.parameters()`` order."""
    if jac.numel() == 0:
        return jac
    sizes = [
        int(getattr(leaf, "a_size", 0)),
        int(getattr(leaf, "b_size", 0)),
        int(getattr(leaf, "c_size", 0)),
        int(getattr(leaf, "K_size", 0)),
    ]
    pseg = sum(sizes)
    segments = int(getattr(leaf, "num_segments", 1))
    if jac.shape[-1] != segments * pseg:
        raise ValueError(f"Jacobian has {jac.shape[-1]} columns, expected {segments * pseg}")
    pieces = []
    offset = 0
    for size in sizes:
        if size:
            pieces.append(torch.cat([jac[..., s * pseg + offset : s * pseg + offset + size] for s in range(segments)], dim=-1))
        offset += size
    return torch.cat(pieces, dim=-1) if pieces else jac[..., :0]


@torch.no_grad()
def spherical_density_grad_jacobian_from_cache(leaf, cache):
    """Analytic parameter Jacobian of ``grad_x rho`` for Spherical_Density_Model."""
    alpha = cache["alpha"]
    normal = cache["normal"]
    eta1 = cache["eta1"]
    eta2 = cache["eta2"]
    grad_t = cache["grad_t"]
    t = cache["t"]
    bsz, segments, _ = grad_t.shape

    h_comp = normal.view(1, segments, 1) * eta1.unsqueeze(-1) * grad_t
    grad_rho = torch.einsum("s,bsi->bi", alpha, h_comp)
    d_a = alpha.view(1, segments, 1) * (h_comp - grad_rho.view(bsz, 1, 3))
    blocks = [d_a.permute(0, 2, 1).unsqueeze(-1)]

    if leaf.spherical_kernel == "student-t":
        nu = cache["nu"]
        beta = 0.5 * (nu + 3.0)
        log_q = torch.log1p(t / nu.view(1, -1))
        dlog_normal = 0.5 * (torch.special.digamma(beta) - torch.special.digamma(0.5 * nu)) - 1.5 / nu
        dlog_eta = -0.5 * log_q + beta.view(1, -1) * t / (nu.view(1, -1) * (nu.view(1, -1) + t))
        dlog_eta1 = 1.0 / (nu.view(1, -1) + 3.0) - 1.0 / (nu.view(1, -1) + t) + dlog_eta
        d_h_dc = h_comp * (dlog_normal.view(1, segments, 1) + dlog_eta1.unsqueeze(-1))
        d_h_dc = d_h_dc * cache["dnudc"].view(1, segments, 1)
        d_c = alpha.view(1, segments, 1) * d_h_dc
        blocks.append(d_c.permute(0, 2, 1).unsqueeze(-1))

    d_t_du = 2.0 * t
    d_h_du = normal.view(1, segments, 1) * (5.0 * eta1 + eta2 * d_t_du).unsqueeze(-1) * grad_t
    d_k = alpha.view(1, segments, 1) * d_h_du
    blocks.append(d_k.permute(0, 2, 1).unsqueeze(-1))

    return torch.cat(blocks, dim=-1).reshape(bsz, 3, segments * int(leaf.Psm)).contiguous()


def make_density_model(args):
    return nestynet.nets.NestyNet_Model(
        "Spherical_Density_Model",
        1,
        3,
        int(args.density_segments),
        float(args.density_model_scale),
        dtype,
        device,
        kernel=args.density_kernel,
        nu_floor=float(args.density_nu_floor),
        student_nu=float(args.density_student_nu),
        outer_radius=float(args.density_bump_outer_radius),
        quadrature_nodes=int(args.density_bump_quadrature),
    ).to(device).to(dtype)


@torch.no_grad()
def configure_density_model(model, z_samples, args):
    leaf = model.base_model
    segments = int(leaf.num_segments)

    if bool(args.density_exact_plummer_init):
        if leaf.spherical_kernel != "student-t" or segments != 1:
            raise ValueError("--density-exact-plummer-init requires --density-kernel student-t --density-segments 1")
        nu_floor = torch.as_tensor(float(args.density_nu_floor), dtype=dtype, device=device)
        c = condvel.softplus_inverse(torch.as_tensor(2.0, dtype=dtype, device=device) - nu_floor).reshape(1)
        leaf.set_segment_parameters(
            0,
            a=torch.zeros(1, dtype=dtype, device=device),
            c=c,
            K=torch.as_tensor([0.5 * math.log(2.0)], dtype=dtype, device=device),
            refresh=True,
            update_seed=True,
        )
        return

    radii = torch.linalg.vector_norm(z_samples[:, :3], dim=1)
    q_grid = torch.linspace(0.10, 0.95, segments, dtype=dtype, device=device)
    logits = torch.zeros(segments, dtype=dtype, device=device)

    if leaf.spherical_kernel == "student-t":
        nu_floor = torch.as_tensor(float(args.density_nu_floor), dtype=dtype, device=device)
        if float(args.density_student_nu) <= float(nu_floor):
            raise ValueError("--density-student-nu must be larger than --density-nu-floor")
        c0 = condvel.softplus_inverse(torch.as_tensor(float(args.density_student_nu), dtype=dtype, device=device) - nu_floor).reshape(1)
        moment = (
            float(args.density_student_nu) / max(float(args.density_student_nu) - 2.0, 1.0)
            if float(args.density_student_nu) > 2.0
            else 1.0
        )
    else:
        c0 = None
        moment = 1.0

    for seg in range(segments):
        rq = _safe_quantile(radii, q_grid[seg])
        sigma = (rq / math.sqrt(3.0) * float(args.density_scale_multiplier)).clamp_min(float(args.density_seed_scale_floor))
        k = torch.as_tensor([0.5 * math.log(moment) - torch.log(sigma).item()], dtype=dtype, device=device)
        kwargs = {
            "a": logits[seg : seg + 1],
            "K": k,
            "refresh": False,
            "update_seed": True,
        }
        if c0 is not None:
            kwargs["c"] = c0
        leaf.set_segment_parameters(seg, **kwargs)
    leaf._refresh_parameters_from_fixed()


class JointDensityVelocityModel(torch.nn.Module):
    def __init__(self, density_model, velocity_model):
        super().__init__()
        self.density_model = density_model
        self.velocity_model = velocity_model

    def spatial_density(self, x):
        return self.density_model(x)

    def q0(self, u):
        return self.velocity_model(u)

    def forward(self, z):
        z = z.reshape(-1, 6)
        pos = z[:, :3]
        vel = z[:, 3:]
        scale = condvel.escape_speed(pos).clamp_min(torch.finfo(z.dtype).tiny)
        u = vel / scale
        return self.spatial_density(pos) * self.q0(u) * scale.pow(-3.0)


def make_joint_model(args):
    density_model = make_density_model(args)
    velocity_model = condvel.make_velocity_model(args)
    return JointDensityVelocityModel(density_model, velocity_model).to(device).to(dtype)


@torch.no_grad()
def configure_joint_model(model, z_samples, args):
    configure_density_model(model.density_model, z_samples, args)
    u_samples, _ = condvel.scaled_velocity_samples(z_samples)
    condvel.configure_velocity_model(model.velocity_model, u_samples, args)


class JointDensityVelocityProvider(torch.nn.Module, LAProvider):
    uses_dataloader = True

    def __init__(self, model, args):
        super().__init__()
        self.model = model
        self.base_model = model
        self.shift = float(args.nll_shift)
        self.floor = float(args.nll_floor)
        self.cbe_weight = float(getattr(args, "cbe_weight", 0.0) or 0.0)
        self.cbe_normalize = not bool(getattr(args, "no_cbe_normalize", False))
        self.cbe_floor = float(getattr(args, "cbe_floor", 1.0e-12))

    def num_parameters(self):
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    @property
    def n_params(self):
        return self.num_parameters()

    @property
    def n_outputs(self):
        return 1

    def pre_block(self, block=None, *, theta=None):
        return None

    def blocks(self, block_size=None, shuffle=False):
        p = self.num_parameters()
        dev = next(self.parameters()).device if p else device
        g = torch.arange(p, dtype=torch.long, device=dev)
        d = torch.full((p,), -1, dtype=torch.long, device=dev)
        yield {
            "segments": None,
            "global_map": g,
            "analytic_map": g,
            "dimension_map": d,
            "weight": 1.0,
            "owner": id(self),
        }

    def _all_segments(self, leaf, like):
        return torch.arange(leaf.num_segments, dtype=torch.long, device=like.device)

    @torch.no_grad()
    def _residual_and_jacobian(self, z):
        z = z.reshape(-1, 6).to(device=device, dtype=dtype)
        pos = z[:, :3]
        vel = z[:, 3:]
        scale = condvel.escape_speed(pos).reshape(-1, 1).clamp_min(torch.finfo(z.dtype).tiny)
        u = vel / scale
        y = torch.ones(pos.shape[0], 1, dtype=z.dtype, device=z.device)

        rho_leaf = self.model.density_model.base_model
        vel_leaf = self.model.velocity_model.base_model
        rho_cache = rho_leaf.build_cache((pos, y), self._all_segments(rho_leaf, pos))
        q_cache = vel_leaf.build_cache((u, y), self._all_segments(vel_leaf, u))
        rho = rho_cache["f"].reshape(-1, 1)
        q = q_cache["f"].reshape(-1, 1)

        j_rho = _jac_ostp_to_param_order(rho_leaf.analytic_jacobian_from_cache(rho_cache, out_dim=0), rho_leaf)
        j_q = _jac_ostp_to_param_order(vel_leaf.analytic_jacobian_from_cache(q_cache, out_dim=0), vel_leaf)
        if j_rho.ndim == 3:
            j_rho = j_rho[:, 0]
        if j_q.ndim == 3:
            j_q = j_q[:, 0]

        tiny = torch.as_tensor(torch.finfo(z.dtype).tiny, dtype=z.dtype, device=z.device)
        floor = torch.as_tensor(self.floor, dtype=z.dtype, device=z.device)
        scale_factor = scale.pow(-3.0)
        df = rho * q * scale_factor
        log_f = torch.log(rho.clamp_min(floor)) + torch.log(q.clamp_min(floor)) + torch.log(scale_factor)
        inner = (torch.as_tensor(self.shift, dtype=z.dtype, device=z.device) - log_f).clamp_min(tiny)
        nll_res = torch.sqrt(2.0 * inner)
        active = (rho > floor) & (q > floor)
        j_nll_rho = -j_rho / (rho.clamp_min(floor) * nll_res).clamp_min(tiny)
        j_nll_q = -j_q / (q.clamp_min(floor) * nll_res).clamp_min(tiny)
        j_nll = torch.cat((j_nll_rho, j_nll_q), dim=1)
        j_nll = torch.where(active, j_nll, torch.zeros_like(j_nll))

        residual_parts = [nll_res]
        jacobian_parts = [j_nll]
        cbe = None
        cbe_raw = None

        if self.cbe_weight > 0.0:
            rho_grad = rho_leaf.grad(pos)[:, 0, :]
            q_grad = vel_leaf.grad(u)[:, 0, :]
            j_grad_rho = _jac_ostp_to_param_order(spherical_density_grad_jacobian_from_cache(rho_leaf, rho_cache), rho_leaf)
            j_grad_q = _jac_ostp_to_param_order(vel_leaf.grad_analytic_jacobian_from_cache(q_cache, out_dim=0), vel_leaf)
            if j_grad_rho.ndim == 4:
                j_grad_rho = j_grad_rho[:, 0]
            if j_grad_q.ndim == 4:
                j_grad_q = j_grad_q[:, 0]

            r2 = (pos * pos).sum(dim=-1, keepdim=True)
            grad_log_scale = -0.5 * pos / (1.0 + r2)
            v_dot_grad_log_scale = (vel * grad_log_scale).sum(dim=-1)
            grad_phi = condvel.plummer_potential_gradient(pos)
            scale1 = scale.reshape(-1)
            scale3 = scale1.pow(-3.0)
            scale4 = scale1.pow(-4.0)

            v_dot_grad_rho = (vel * rho_grad).sum(dim=-1)
            coeff_q = scale3 * (v_dot_grad_rho - 3.0 * rho.reshape(-1) * v_dot_grad_log_scale)
            coeff_grad_q = (
                -rho * scale3.reshape(-1, 1) * v_dot_grad_log_scale.reshape(-1, 1) * u
                - rho * scale4.reshape(-1, 1) * grad_phi
            )
            cbe_raw = coeff_q.reshape(-1, 1) * q + (coeff_grad_q * q_grad).sum(dim=-1, keepdim=True)

            _, _coeff_q_exact, _coeff_grad_exact, denom = condvel.plummer_cbe_coefficients(
                z,
                normalize=self.cbe_normalize,
                floor=self.cbe_floor,
            )
            cbe = cbe_raw / denom.reshape(-1, 1)

            gradq_factor = (
                -scale3.reshape(-1, 1) * v_dot_grad_log_scale.reshape(-1, 1) * u
                - scale4.reshape(-1, 1) * grad_phi
            )
            rho_scalar = -3.0 * scale3 * q.reshape(-1) * v_dot_grad_log_scale + (gradq_factor * q_grad).sum(dim=-1)
            j_cbe_rho = (
                (scale3 * q.reshape(-1)).reshape(-1, 1) * torch.einsum("bi,bip->bp", vel, j_grad_rho)
                + rho_scalar.reshape(-1, 1) * j_rho
            )
            j_cbe_q = coeff_q.reshape(-1, 1) * j_q + torch.einsum("bi,bip->bp", coeff_grad_q, j_grad_q)
            j_cbe = torch.cat((j_cbe_rho, j_cbe_q), dim=1) / denom.reshape(-1, 1)

            # ResidualsModule(normalization="mean") averages over all rows.
            # Doubling the rows would otherwise halve the NLL contribution.
            # This balance gives phi = mean(S - log f) + 0.5*w*mean(CBE^2).
            balance = math.sqrt(2.0)
            residual_parts[0] = balance * residual_parts[0]
            jacobian_parts[0] = balance * jacobian_parts[0]
            residual_parts.append(balance * math.sqrt(self.cbe_weight) * cbe)
            jacobian_parts.append(balance * math.sqrt(self.cbe_weight) * j_cbe)

        residual = torch.cat(residual_parts, dim=0).contiguous()
        jacobian = torch.cat(jacobian_parts, dim=0).contiguous()
        return residual, jacobian, df, rho, q, cbe, cbe_raw

    @torch.no_grad()
    def build_cache(self, data, **kw):
        if not isinstance(data, (tuple, list)) or len(data) < 1:
            raise TypeError("data must be (z,y) or (z,y,y_sigma)")
        z = data[0]
        residual, jacobian, df, rho, q, cbe, cbe_raw = self._residual_and_jacobian(z)
        return {
            "SegmentedModel": False,
            "x": z,
            "y": torch.zeros_like(residual),
            "f": df,
            "r": residual,
            "J": jacobian,
            "rho": rho,
            "q": q,
            "cbe": cbe,
            "cbe_raw": cbe_raw,
            "S": 1,
            "Pseg": self.num_parameters(),
            "O": 1,
        }

    def residuals(self, cache, data=None, track_grad=False):
        r = cache["r"]
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, _model_fn, data, track_grad=False):
        cache = self.build_cache(data)
        return self.residuals(cache, data=data, track_grad=track_grad)

    def jacobian(self, cache, out_dim=None):
        if out_dim not in (None, 0):
            return cache["J"].new_zeros(cache["J"].shape[0], 1, cache["J"].shape[1])
        return cache["J"].unsqueeze(1)

    def jvp(self, cache, v, out_dim=None):
        if out_dim not in (None, 0):
            return cache["J"].new_zeros(cache["J"].shape[0], 1)
        j = cache["J"]
        v = torch.as_tensor(v, dtype=j.dtype, device=j.device)
        if v.ndim == 2 and v.shape[0] == 1:
            v = v.reshape(-1)
        if v.ndim == 1:
            return (j * v.reshape(1, -1)).sum(dim=1, keepdim=True)
        if v.ndim == 2 and v.shape[0] == j.shape[1]:
            return j @ v
        raise ValueError(f"Bad jvp direction shape {tuple(v.shape)} for Jacobian shape {tuple(j.shape)}")

    def vjp(self, cache, w, out_dim=None, **kwargs):
        if out_dim not in (None, 0):
            return cache["J"].new_zeros(1, cache["J"].shape[1])
        j = cache["J"]
        w = torch.as_tensor(w, dtype=j.dtype, device=j.device)
        if w.ndim == 1 or (w.ndim == 2 and w.shape[-1] == 1):
            return (w.reshape(-1, 1) * j).sum(dim=0, keepdim=True)
        if w.ndim == 2 and w.shape[0] == j.shape[0]:
            return w.T @ j
        raise ValueError(f"Bad vjp weight shape {tuple(w.shape)} for Jacobian shape {tuple(j.shape)}")

    def dense(self, cache, out_dim=None):
        if out_dim not in (None, 0):
            p = cache["J"].shape[1]
            h = cache["J"].new_zeros(p, p)
            return h.unsqueeze(0) if out_dim is None else h
        h = cache["J"].T @ cache["J"]
        return h.unsqueeze(0) if out_dim is None else h

    def diag(self, cache, out_dim=None):
        if out_dim not in (None, 0):
            d = cache["J"].new_zeros(cache["J"].shape[1])
            return d.unsqueeze(0) if out_dim is None else d
        d = (cache["J"] * cache["J"]).sum(dim=0)
        return d.unsqueeze(0) if out_dim is None else d

    def dense_jacobian(self, cache=None, out_dim=None, **kwargs):
        return None if cache is None else self.jacobian(cache, out_dim=out_dim)

    def dense_hessian(self, cache=None, out_dim=None, **kwargs):
        return None if cache is None else self.dense(cache, out_dim=out_dim)


def make_provider(model, args):
    return JointDensityVelocityProvider(model, args)


@torch.no_grad()
def predict(model, z, chunk):
    out = []
    for i0 in range(0, int(z.shape[0]), int(chunk)):
        out.append(model(z[i0 : i0 + int(chunk)]))
    return torch.cat(out, dim=0)


@torch.no_grad()
def negative_log_full(model, z, chunk, floor):
    return float((-torch.log(predict(model, z, chunk).clamp_min(float(floor)))).mean().detach().cpu())


@torch.no_grad()
def negative_log_density(model, z, chunk, floor):
    x = z[:, :3]
    out = []
    for i0 in range(0, int(x.shape[0]), int(chunk)):
        out.append(model.density_model(x[i0 : i0 + int(chunk)]))
    rho = torch.cat(out, dim=0).clamp_min(float(floor))
    return float((-torch.log(rho)).mean().detach().cpu())


@torch.no_grad()
def cbe_rms(model, z, args, chunk, raw=False):
    if z.shape[-1] != 6:
        return math.nan
    provider_args = argparse.Namespace(
        nll_shift=getattr(args, "nll_shift", 8.0),
        nll_floor=getattr(args, "nll_floor", 1.0e-300),
        cbe_weight=1.0,
        no_cbe_normalize=getattr(args, "no_cbe_normalize", False),
        cbe_floor=getattr(args, "cbe_floor", 1.0e-12),
    )
    provider = JointDensityVelocityProvider(model, provider_args)
    rows = []
    key = "cbe_raw" if raw else "cbe"
    for i0 in range(0, int(z.shape[0]), int(chunk)):
        cache = provider.build_cache((z[i0 : i0 + int(chunk)], torch.ones(1, 1, dtype=dtype, device=device)))
        rows.append(cache[key].reshape(-1).square())
    return float(torch.sqrt(torch.cat(rows).mean()).detach().cpu())


def fit_model(model, z_train, z_val, args):
    train_loader = make_loader(z_train)
    val_loader = make_loader(z_val)

    def train_factory(_):
        return nestynet.optimizer.ResidualsModule([make_provider(model, args)], train_loader, device)

    def val_factory(_):
        return nestynet.optimizer.ResidualsModule([make_provider(model, args)], val_loader, device)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        max_iter=int(args.epochs),
        iter_info=args.iter_info,
        verbose=False,
        chisq_tol=0.0,
        lam_max=1.0e30,
        max_lam_at_cap_rejects=max(int(args.epochs) + 100, 1000),
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        colinearity_warning_enable=bool(getattr(args, "show_colinearity_warning", False)),
        log_file="plummer_joint_density_velocity_lm.log",
    )
    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [train_factory],
        cfg=cfg,
        residual_module_factories_val=[val_factory],
    )
    history = []
    for epoch in range(int(args.epochs)):
        loss, loss_val = opt.step()
        train_nll = negative_log_full(model, z_train, args.predict_chunk, args.nll_floor)
        val_nll = negative_log_full(model, z_val, args.predict_chunk, args.nll_floor)
        row = {
            "epoch": epoch + 1,
            "train_loss": float(loss),
            "val_loss": float(loss_val) if loss_val is not None else math.nan,
            "train_full_nll": train_nll,
            "val_full_nll": val_nll,
        }
        history.append(row)
        if args.print_every and (epoch + 1) % int(args.print_every) == 0:
            cbe_msg = ""
            if float(getattr(args, "cbe_weight", 0.0) or 0.0) > 0.0:
                cbe_msg = f"  val_cbe_rms={cbe_rms(model, z_val, args, args.predict_chunk):.3e}"
            print(
                f"epoch={epoch + 1:4d}  train_full_nll={train_nll:.6e}  "
                f"val_full_nll={val_nll:.6e}  val_density_nll={negative_log_density(model, z_val, args.predict_chunk, args.nll_floor):.6e}"
                f"{cbe_msg}"
            )
        if opt.state.get("halt", False):
            break
    return history


@torch.no_grad()
def projected_joint_area_density(model, r_centers, v_centers, n_z, chunk):
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(n_z))
    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
    tan_arg = 0.5 * math.pi * nodes
    tan_u = torch.tan(tan_arg)
    sec2 = 1.0 / torch.cos(tan_arg).square()
    marginal = condvel.make_velocity_los_marginal(model.velocity_model)

    rows = []
    for radius in r_centers:
        z_scale = torch.sqrt(1.0 + radius.square())
        z_los = z_scale * tan_u
        dz_du = z_scale * 0.5 * math.pi * sec2
        pos = torch.stack((radius.expand_as(z_los), torch.zeros_like(z_los), z_los), dim=-1)
        rho = model.spatial_density(pos).reshape(-1)
        vesc = condvel.escape_speed(pos).reshape(-1).clamp_min(torch.finfo(dtype).tiny)
        u_los = v_centers.reshape(-1, 1) / vesc.reshape(1, -1)
        q0_los = condvel.evaluate_velocity_los_marginal(marginal, u_los.reshape(-1), chunk).reshape(v_centers.numel(), -1)
        q_los = q0_los / vesc.reshape(1, -1)
        rows.append((q_los * rho.reshape(1, -1) * dz_du.reshape(1, -1) * weights.reshape(1, -1)).sum(dim=1))
    return torch.stack(rows, dim=0)


@torch.no_grad()
def projection_arrays(model, args):
    r, v, d_r, d_v = base.make_projection_grid(args)
    target_area = base.exact_projected_plummer_area_density(r, v, args.z_quadrature)
    model_area = projected_joint_area_density(model, r, v, args.z_quadrature, args.predict_chunk)
    if not bool(torch.isfinite(model_area).all()):
        bad = int((~torch.isfinite(model_area)).sum().detach().cpu())
        raise FloatingPointError(f"Projected joint model produced {bad}/{model_area.numel()} non-finite density values")
    factor = 2.0 * math.pi * r.reshape(-1, 1)
    if args.projection_density == "annulus":
        target = factor * target_area
        pred = factor * model_area
    else:
        target = target_area
        pred = model_area
    return {
        "r": r,
        "v": v,
        "dr": d_r,
        "dv": d_v,
        "target_area": target_area,
        "model_area": model_area,
        "target": target,
        "model": pred,
        "residual": target - pred,
    }


@torch.no_grad()
def projection_metrics(proj):
    target_mass = (proj["target"] * float(proj["dr"]) * float(proj["dv"])).sum()
    model_mass = (proj["model"] * float(proj["dr"]) * float(proj["dv"])).sum()
    residual = proj["residual"]
    target = proj["target"]
    sigma_target = base.los_dispersion(proj["target_area"], proj["v"], proj["dv"])
    sigma_model = base.los_dispersion(proj["model_area"], proj["v"], proj["dv"])
    return {
        "target_projection_mass": float(target_mass.detach().cpu()),
        "model_projection_mass": float(model_mass.detach().cpu()),
        "projection_mass_error": float((model_mass - target_mass).detach().cpu()),
        "projection_rmse": float(torch.sqrt(torch.mean(residual.square())).detach().cpu()),
        "projection_relative_rmse": float(
            (torch.sqrt(torch.mean(residual.square())) / torch.sqrt(torch.mean(target.square())).clamp_min(1.0e-300))
            .detach()
            .cpu()
        ),
        "projection_max_abs_error": float(residual.abs().max().detach().cpu()),
        "los_dispersion_rms_error": float(torch.sqrt(torch.mean((sigma_model - sigma_target).square())).detach().cpu()),
    }


@torch.no_grad()
def projected_joint_spatial_density(model, x_centers, y_centers, n_z, chunk):
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(n_z))
    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
    tan_arg = 0.5 * math.pi * nodes
    tan_u = torch.tan(tan_arg)
    sec2 = 1.0 / torch.cos(tan_arg).square()

    x_grid, y_grid = torch.meshgrid(x_centers, y_centers, indexing="xy")
    xy = torch.stack((x_grid.reshape(-1), y_grid.reshape(-1)), dim=-1)
    z_batch = max(1, int(chunk) // max(1, int(n_z)))
    rows = []
    for i0 in range(0, int(xy.shape[0]), z_batch):
        xy_b = xy[i0 : i0 + z_batch]
        r2 = (xy_b * xy_b).sum(dim=-1)
        z_scale = torch.sqrt(1.0 + r2)
        z_los = z_scale.reshape(-1, 1) * tan_u.reshape(1, -1)
        dz_du = z_scale.reshape(-1, 1) * 0.5 * math.pi * sec2.reshape(1, -1)
        pos = torch.stack(
            (
                xy_b[:, 0].reshape(-1, 1).expand_as(z_los),
                xy_b[:, 1].reshape(-1, 1).expand_as(z_los),
                z_los,
            ),
            dim=-1,
        ).reshape(-1, 3)
        rho = model.spatial_density(pos).reshape(xy_b.shape[0], int(n_z))
        rows.append((rho * dz_du * weights.reshape(1, -1)).sum(dim=1))
    return torch.cat(rows, dim=0).reshape(x_grid.shape)


def projected_sample_spatial_density(z_samples, xy_max, xy_bins):
    xy_np = z_samples[:, :2].detach().cpu().numpy()
    edges = np.linspace(-float(xy_max), float(xy_max), int(xy_bins) + 1)
    hist, _, _ = np.histogram2d(xy_np[:, 0], xy_np[:, 1], bins=(edges, edges))
    d_xy = 2.0 * float(xy_max) / float(xy_bins)
    density = hist.T / (max(1, int(z_samples.shape[0])) * d_xy * d_xy)
    return torch.as_tensor(density, dtype=dtype, device=device)


@torch.no_grad()
def spatial_density_arrays(model, z_data, args):
    xy_max = float(args.xy_max)
    d_xy = 2.0 * xy_max / float(args.xy_bins)
    xy = torch.linspace(-xy_max + 0.5 * d_xy, xy_max - 0.5 * d_xy, int(args.xy_bins), dtype=dtype, device=device)
    target = base.exact_projected_plummer_spatial_density(xy, xy)
    pred = projected_joint_spatial_density(
        model,
        xy,
        xy,
        int(args.density_z_quadrature),
        int(args.predict_chunk),
    )
    if not bool(torch.isfinite(pred).all()):
        bad = int((~torch.isfinite(pred)).sum().detach().cpu())
        raise FloatingPointError(f"Projected joint density produced {bad}/{pred.numel()} non-finite values")
    data = projected_sample_spatial_density(z_data, xy_max, int(args.xy_bins))
    return {
        "x": xy,
        "y": xy,
        "dx": d_xy,
        "dy": d_xy,
        "extent": [-xy_max, xy_max, -xy_max, xy_max],
        "target": target,
        "model": pred,
        "true_minus_model": target - pred,
        "data": data,
        "data_minus_model": data - pred,
    }


@torch.no_grad()
def spatial_density_metrics(spatial):
    dx = float(spatial["dx"])
    dy = float(spatial["dy"])
    target = spatial["target"]
    model = spatial["model"]
    data = spatial["data"]
    true_residual = spatial["true_minus_model"]
    data_residual = spatial["data_minus_model"]
    return {
        "spatial_target_mass": float((target * dx * dy).sum().detach().cpu()),
        "spatial_model_mass": float((model * dx * dy).sum().detach().cpu()),
        "spatial_data_mass": float((data * dx * dy).sum().detach().cpu()),
        "spatial_true_model_rmse": float(torch.sqrt(torch.mean(true_residual.square())).detach().cpu()),
        "spatial_true_model_relative_rmse": float(
            (torch.sqrt(torch.mean(true_residual.square())) / torch.sqrt(torch.mean(target.square())).clamp_min(1.0e-300))
            .detach()
            .cpu()
        ),
        "spatial_data_model_rmse": float(torch.sqrt(torch.mean(data_residual.square())).detach().cpu()),
        "spatial_data_model_max_abs_error": float(data_residual.abs().max().detach().cpu()),
    }


@torch.no_grad()
def summarize(model, z_train, z_val, history, args):
    u_train, scale_train = condvel.scaled_velocity_samples(z_train)
    u_val, scale_val = condvel.scaled_velocity_samples(z_val)
    metrics = {
        "train_samples": int(z_train.shape[0]),
        "validation_samples": int(z_val.shape[0]),
        "density_model": args.density_kernel,
        "density_segments": int(args.density_segments),
        "velocity_model": args.velocity_model,
        "velocity_segments": int(args.segments),
        "train_full_nll": negative_log_full(model, z_train, args.predict_chunk, args.nll_floor),
        "validation_full_nll": negative_log_full(model, z_val, args.predict_chunk, args.nll_floor),
        "exact_train_full_nll": float((-torch.log(base.plummer_df(z_train).unsqueeze(-1).clamp_min(float(args.nll_floor)))).mean()),
        "exact_validation_full_nll": float((-torch.log(base.plummer_df(z_val).unsqueeze(-1).clamp_min(float(args.nll_floor)))).mean()),
        "train_density_nll": negative_log_density(model, z_train, args.predict_chunk, args.nll_floor),
        "validation_density_nll": negative_log_density(model, z_val, args.predict_chunk, args.nll_floor),
        "exact_train_q0_nll": float((-torch.log(condvel.exact_q0_u(u_train).clamp_min(float(args.nll_floor)))).mean()),
        "exact_validation_q0_nll": float((-torch.log(condvel.exact_q0_u(u_val).clamp_min(float(args.nll_floor)))).mean()),
        "validation_q0_nll": condvel.negative_log_q0(model.velocity_model, u_val, args.predict_chunk, args.nll_floor),
        "validation_conditional_nll": condvel.conditional_nll(model.velocity_model, u_val, scale_val, args.predict_chunk, args.nll_floor),
        "train_cbe_rms": cbe_rms(model, z_train, args, args.predict_chunk),
        "validation_cbe_rms": cbe_rms(model, z_val, args, args.predict_chunk),
        "train_cbe_raw_rms": cbe_rms(model, z_train, args, args.predict_chunk, raw=True),
        "validation_cbe_raw_rms": cbe_rms(model, z_val, args, args.predict_chunk, raw=True),
        "epochs_run": len(history),
        "final_train_loss": history[-1]["train_loss"] if history else math.nan,
        "final_val_loss": history[-1]["val_loss"] if history else math.nan,
    }
    metrics["validation_full_nll_gap"] = metrics["validation_full_nll"] - metrics["exact_validation_full_nll"]
    metrics["validation_q0_nll_gap"] = metrics["validation_q0_nll"] - metrics["exact_validation_q0_nll"]
    return metrics


def plot_projection(path, proj, spatial, metrics, args):
    r = proj["r"].detach().cpu().numpy()
    v = proj["v"].detach().cpu().numpy()
    extent = [float(r[0]), float(r[-1]), float(v[0]), float(v[-1])]
    target = proj["target"].T.detach().cpu().numpy()
    model = proj["model"].T.detach().cpu().numpy()
    residual = proj["residual"].T.detach().cpu().numpy()
    density_vmax = float(max(target.max(), model.max()))
    residual_emax = float(np.max(np.abs(residual)))
    spatial_extent = [float(v) for v in spatial["extent"]]
    spatial_target = spatial["target"].detach().cpu().numpy()
    spatial_model = spatial["model"].detach().cpu().numpy()
    spatial_data_minus_model = spatial["data_minus_model"].detach().cpu().numpy()
    spatial_density_vmax = float(max(spatial_target.max(), spatial_model.max()))
    spatial_residual_emax = float(np.max(np.abs(spatial_data_minus_model)))

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.0), constrained_layout=True)
    panels = [
        (target, "True Plummer", "viridis", extent, "R", "v_los", 0.0, density_vmax, "auto"),
        (
            model,
            f"Joint model  RMSE={metrics['projection_rmse']:.2e}",
            "viridis",
            extent,
            "R",
            "v_los",
            0.0,
            density_vmax,
            "auto",
        ),
        (residual, "True - Model", "coolwarm", extent, "R", "v_los", -residual_emax, residual_emax, "auto"),
        (
            spatial_target,
            "True projected density",
            "viridis",
            spatial_extent,
            "x",
            "y",
            0.0,
            spatial_density_vmax,
            "equal",
        ),
        (
            spatial_model,
            f"Density model  RMSE={metrics['spatial_true_model_rmse']:.2e}",
            "viridis",
            spatial_extent,
            "x",
            "y",
            0.0,
            spatial_density_vmax,
            "equal",
        ),
        (
            spatial_data_minus_model,
            "Validation data - model",
            "coolwarm",
            spatial_extent,
            "x",
            "y",
            -spatial_residual_emax,
            spatial_residual_emax,
            "equal",
        ),
    ]
    for ax, (img, title, cmap, panel_extent, xlabel, ylabel, vmin, vmax, aspect) in zip(axes.reshape(-1), panels, strict=True):
        im = ax.imshow(
            img,
            cmap=cmap,
            extent=panel_extent,
            origin="lower",
            aspect=aspect,
            interpolation="bicubic",
            resample=True,
            rasterized=True,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, shrink=0.84)
    fig.suptitle(
        "Plummer joint rho(x) q(v | true r) diagnostics: "
        f"full gap={metrics['validation_full_nll_gap']:.3e}, "
        f"CBE={metrics['validation_cbe_rms']:.3e}, "
        f"spatial rel RMSE={metrics['spatial_true_model_relative_rmse']:.3e}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Joint Plummer rho(x) and q(v|r) fit with optional CBE residual.")
    parser.add_argument("--density-kernel", choices=["gaussian", "student-t", "bump"], default="student-t")
    parser.add_argument("--density-segments", type=int, default=4)
    parser.add_argument("--density-model-scale", type=float, default=0.1)
    parser.add_argument("--density-student-nu", type=float, default=8.0)
    parser.add_argument("--density-nu-floor", type=float, default=1.0e-3)
    parser.add_argument("--density-scale-multiplier", type=float, default=1.0)
    parser.add_argument("--density-seed-scale-floor", type=float, default=0.08)
    parser.add_argument("--density-exact-plummer-init", action="store_true")
    parser.add_argument("--density-bump-outer-radius", type=float, default=4.0)
    parser.add_argument("--density-bump-quadrature", type=int, default=1025)
    parser.add_argument("--velocity-model", choices=["p-model", "t-model"], default="t-model")
    parser.add_argument("--segments", type=int, default=16)
    parser.add_argument("--train", type=int, default=10000)
    parser.add_argument("--val", type=int, default=10000)
    parser.add_argument("--sample-rmax", type=float, default=40.0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument("--component-scale", type=float, default=0.35)
    parser.add_argument("--initialization", choices=["sample-moments", "random-samples"], default="sample-moments")
    parser.add_argument("--init-kmeans-iters", type=int, default=8)
    parser.add_argument("--init-covariance-scale", type=float, default=1.0)
    parser.add_argument("--init-covariance-floor", type=float, default=1.0e-4)
    parser.add_argument("--init-covariance-abs-floor", type=float, default=1.0e-6)
    parser.add_argument("--student-nu", type=float, default=8.0)
    parser.add_argument("--nu-floor", type=float, default=1.0e-3)
    parser.add_argument("--nll-shift", type=float, default=16.0)
    parser.add_argument("--nll-floor", type=float, default=1.0e-300)
    parser.add_argument("--cbe-weight", type=float, default=0.0)
    parser.add_argument("--cbe-floor", type=float, default=1.0e-12)
    parser.add_argument("--no-cbe-normalize", action="store_true")
    parser.add_argument("--rproj-max", type=float, default=8.0)
    parser.add_argument("--rproj-bins", type=int, default=70)
    parser.add_argument("--vlos-max", type=float, default=1.5)
    parser.add_argument("--vlos-bins", type=int, default=80)
    parser.add_argument("--z-quadrature", type=int, default=160)
    parser.add_argument("--xy-max", type=float, default=3.0)
    parser.add_argument("--xy-bins", type=int, default=80)
    parser.add_argument("--density-z-quadrature", type=int, default=160)
    parser.add_argument("--projection-density", choices=["annulus", "area"], default="annulus")
    parser.add_argument("--predict-chunk", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iter-info", type=int, default=None)
    parser.add_argument("--print-every", type=int, default=20)
    parser.add_argument("--show-colinearity-warning", action="store_true")
    parser.add_argument("--output", type=str, default=str(Path(__file__).resolve().with_suffix(".pdf")))
    parser.add_argument("--summary", type=str, default=str(Path(__file__).resolve().with_suffix(".json")))
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    base.initialize_environment(seed=args.seed)
    torch.manual_seed(args.seed)

    z_train = base.sample_plummer_df(args.train, args.sample_rmax)
    z_val = base.sample_plummer_df(args.val, args.sample_rmax)
    model = make_joint_model(args)
    configure_joint_model(model, z_train, args)

    initial_train_full_nll = negative_log_full(model, z_train, args.predict_chunk, args.nll_floor)
    initial_val_full_nll = negative_log_full(model, z_val, args.predict_chunk, args.nll_floor)
    history = fit_model(model, z_train, z_val, args)
    metrics = summarize(model, z_train, z_val, history, args)
    metrics["initial_train_full_nll"] = initial_train_full_nll
    metrics["initial_validation_full_nll"] = initial_val_full_nll
    metrics["delta_validation_full_nll"] = initial_val_full_nll - metrics["validation_full_nll"]

    proj = projection_arrays(model, args)
    metrics.update(projection_metrics(proj))
    spatial = spatial_density_arrays(model, z_val, args)
    metrics.update(spatial_density_metrics(spatial))

    if not args.no_plot:
        plot_projection(Path(args.output).resolve(), proj, spatial, metrics, args)

    payload = {
        "config": vars(args),
        "metrics": metrics,
        "notes": {
            "df": "f(x,v) = rho_alpha(x) v_esc(x)^-3 q_beta(v/v_esc(x))",
            "density_stage": "rho_alpha is fit with a normalized Spherical_Density_Model",
            "potential_stage": "The Plummer potential and escape-speed scale are still fixed in this experiment",
            "plot": "Second row is projected spatial density; residual uses validation-sample histogram minus model",
            "cbe_objective": (
                "With CBE active and ResidualsModule normalization='mean', residual balancing gives "
                "phi = mean(S - log f) + 0.5*cbe_weight*mean(CBE^2)."
            ),
        },
    }
    summary_path = Path(args.summary).resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print("\nPlummer joint density-velocity diagnostic")
    print("------------------------------------------")
    print(
        f"density={args.density_kernel}/{args.density_segments}  "
        f"velocity={args.velocity_model}/{args.segments}  "
        f"initial_val_full_nll={metrics['initial_validation_full_nll']:.4e}  "
        f"val_full_nll={metrics['validation_full_nll']:.4e}  "
        f"delta_val_full_nll={metrics['delta_validation_full_nll']:.4e}  "
        f"full_gap={metrics['validation_full_nll_gap']:.4e}  "
        f"val_density_nll={metrics['validation_density_nll']:.4e}  "
        f"val_q0_gap={metrics['validation_q0_nll_gap']:.4e}  "
        f"val_cbe={metrics['validation_cbe_rms']:.4e}  "
        f"proj_rel_rmse={metrics['projection_relative_rmse']:.4e}  "
        f"spatial_rel_rmse={metrics['spatial_true_model_relative_rmse']:.4e}"
    )
    if not args.no_plot:
        print(f"Saved figure to {Path(args.output).resolve()}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
