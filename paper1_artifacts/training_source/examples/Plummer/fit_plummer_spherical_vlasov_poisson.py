# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Prototype spherical Vlasov-Poisson Plummer fit.

This is intentionally a reference implementation rather than the scalable final
form.  It removes the Plummer escape-speed conditioning used by
``fit_plummer_joint_density_velocity.py`` and fits

    f(x, v) = rho_alpha(r) q_beta(v_r, v_t | r)

with a learned spherical relative potential ``psi_gamma(r) = -Phi_gamma(r)``.
The residual system contains likelihood, collisionless Boltzmann equation, and
Poisson rows:

    C = v.grad_x f + grad psi.grad_v f,
    P = Delta psi + 4*pi*rho.

The conditional velocity model is an ordinary 3D P/T model over
``(r, v_r, v_t)`` turned into a conditional density by deterministic quadrature
over velocity at fixed radius.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

MPL_CACHE_DIR = Path(tempfile.gettempdir()) / "nestynet_plummer_mpl_cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

EXAMPLE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXAMPLE_DIR))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import fit_plummer_conditional_velocity as condvel  # noqa: E402
import fit_plummer_joint_density_velocity as joint  # noqa: E402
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


def _all_segments(leaf, like):
    return torch.arange(leaf.num_segments, dtype=torch.long, device=like.device)


def plummer_relative_potential(pos):
    r2 = (pos * pos).sum(dim=-1, keepdim=True)
    return (1.0 + r2).pow(-0.5)


def plummer_relative_potential_laplacian(pos):
    return -4.0 * math.pi * condvel.plummer_spatial_density(pos)


def spherical_phase_features(z, vt_floor=1.0e-10, r_floor=1.0e-10):
    z = z.reshape(-1, 6).to(device=device, dtype=dtype)
    pos = z[:, :3]
    vel = z[:, 3:]
    r_raw = torch.linalg.vector_norm(pos, dim=-1, keepdim=True)
    r = r_raw.clamp_min(float(r_floor))
    n = pos / r
    vr = (vel * n).sum(dim=-1, keepdim=True)
    vt_vec = vel - vr * n
    vt2 = (vt_vec * vt_vec).sum(dim=-1, keepdim=True)
    vt = torch.sqrt(vt2 + float(vt_floor) ** 2)
    features = torch.cat((r, vr, vt), dim=1)
    return {
        "z": z,
        "pos": pos,
        "vel": vel,
        "r": r,
        "n": n,
        "vr": vr,
        "vt": vt,
        "vt2": vt2,
        "features": features,
    }


def spherical_velocity_features(pos, vel, vt_floor=1.0e-10, r_floor=1.0e-10):
    pos = pos.reshape(-1, 3).to(device=device, dtype=dtype)
    vel = vel.reshape(-1, 3).to(device=device, dtype=dtype)
    r = torch.linalg.vector_norm(pos, dim=-1, keepdim=True).clamp_min(float(r_floor))
    n = pos / r
    vr = (vel * n).sum(dim=-1, keepdim=True)
    vt_vec = vel - vr * n
    vt2 = (vt_vec * vt_vec).sum(dim=-1, keepdim=True)
    vt = torch.sqrt(vt2 + float(vt_floor) ** 2)
    return torch.cat((r, vr, vt), dim=1)


def make_radial_model(args, prefix):
    return nestynet.nets.NestyNet_Model(
        "Spherical_Density_Model",
        1,
        3,
        int(getattr(args, f"{prefix}_segments")),
        float(getattr(args, f"{prefix}_model_scale")),
        dtype,
        device,
        kernel=getattr(args, f"{prefix}_kernel"),
        nu_floor=float(getattr(args, f"{prefix}_nu_floor")),
        student_nu=float(getattr(args, f"{prefix}_student_nu")),
        outer_radius=float(getattr(args, f"{prefix}_bump_outer_radius")),
        quadrature_nodes=int(getattr(args, f"{prefix}_bump_quadrature")),
    ).to(device).to(dtype)


def make_velocity_conditioned_model(args):
    return condvel.make_velocity_model(args)


def _configure_radial_with_joint_helper(model, z_samples, args, prefix, exact=False):
    helper_args = SimpleNamespace(
        density_kernel=getattr(args, f"{prefix}_kernel"),
        density_segments=int(getattr(args, f"{prefix}_segments")),
        density_student_nu=float(getattr(args, f"{prefix}_student_nu")),
        density_nu_floor=float(getattr(args, f"{prefix}_nu_floor")),
        density_scale_multiplier=float(getattr(args, f"{prefix}_scale_multiplier")),
        density_seed_scale_floor=float(getattr(args, f"{prefix}_seed_scale_floor")),
        density_exact_plummer_init=bool(exact),
        density_bump_outer_radius=float(getattr(args, f"{prefix}_bump_outer_radius")),
        density_bump_quadrature=int(getattr(args, f"{prefix}_bump_quadrature")),
    )
    joint.configure_density_model(model, z_samples, helper_args)


class SphericalVPModel(torch.nn.Module):
    def __init__(self, density_model, velocity_model, potential_model):
        super().__init__()
        self.density_model = density_model
        self.velocity_model = velocity_model
        self.potential_model = potential_model

    def spatial_density(self, x):
        return self.density_model(x)

    def relative_potential(self, x):
        return self.potential_model(x)


def make_model(args):
    return SphericalVPModel(
        make_radial_model(args, "density"),
        make_velocity_conditioned_model(args),
        make_radial_model(args, "potential"),
    ).to(device).to(dtype)


@torch.no_grad()
def configure_model(model, z_samples, args):
    _configure_radial_with_joint_helper(model.density_model, z_samples, args, "density", exact=args.density_exact_plummer_init)
    _configure_radial_with_joint_helper(model.potential_model, z_samples, args, "potential", exact=False)
    feats = spherical_phase_features(z_samples, vt_floor=args.vt_floor)["features"]
    condvel.configure_velocity_model(model.velocity_model, feats, args)


class ConditionalVelocityQuadrature:
    def __init__(self, velocity_model, args):
        self.model = velocity_model
        self.vmax = float(args.conditional_vmax)
        self.n = int(args.conditional_quadrature)
        self.floor = float(args.conditional_norm_floor)
        nodes, weights = torch.polynomial.legendre.leggauss(self.n) if hasattr(torch, "polynomial") else (None, None)
        if nodes is None:
            import numpy as np

            nodes_np, weights_np = np.polynomial.legendre.leggauss(self.n)
            nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
            weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
        vr = self.vmax * nodes
        w_vr = self.vmax * weights
        vt = 0.5 * self.vmax * (nodes + 1.0)
        w_vt = 0.5 * self.vmax * weights
        vr_grid, vt_grid = torch.meshgrid(vr, vt, indexing="ij")
        w_grid = torch.outer(w_vr, w_vt) * (2.0 * math.pi * vt_grid)
        self.vr_grid = vr_grid.reshape(-1).contiguous()
        self.vt_grid = vt_grid.reshape(-1).contiguous()
        self.weights = w_grid.reshape(-1).contiguous()

    @property
    def leaf(self):
        return self.model.base_model

    def value(self, features):
        leaf = self.leaf
        y = torch.ones(features.shape[0], 1, dtype=features.dtype, device=features.device)
        cache = leaf.build_cache((features, y), _all_segments(leaf, features))
        return cache["f"].reshape(-1, 1)

    def evaluate_value(self, features):
        z_norm, *_ = self.normalization_terms(features[:, :1])
        return self.value(features) / z_norm

    def evaluate_value_with_norm(self, features, z_norm):
        return self.value(features) / z_norm

    def _cache_quantities(self, features):
        leaf = self.leaf
        y = torch.ones(features.shape[0], 1, dtype=features.dtype, device=features.device)
        cache = leaf.build_cache((features, y), _all_segments(leaf, features))
        value = cache["f"].reshape(-1, 1)
        grad = leaf.grad(features)[:, 0, :]
        jac = joint._jac_ostp_to_param_order(leaf.analytic_jacobian_from_cache(cache, out_dim=0), leaf)
        if jac.ndim == 3:
            jac = jac[:, 0]
        grad_jac = joint._jac_ostp_to_param_order(leaf.grad_analytic_jacobian_from_cache(cache, out_dim=0), leaf)
        if grad_jac.ndim == 4:
            grad_jac = grad_jac[:, 0]
        return value, grad, jac, grad_jac

    def normalization_terms(self, radii):
        radii = radii.reshape(-1, 1)
        bsz = radii.shape[0]
        qn = self.weights.numel()
        features = torch.stack(
            (
                radii.repeat_interleave(qn, dim=0).reshape(-1),
                self.vr_grid.repeat(bsz),
                self.vt_grid.repeat(bsz),
            ),
            dim=1,
        )
        value, grad, jac, grad_jac = self._cache_quantities(features)
        value = value.reshape(bsz, qn)
        grad_r = grad[:, 0].reshape(bsz, qn)
        jac = jac.reshape(bsz, qn, -1)
        jac_r = grad_jac[:, 0, :].reshape(bsz, qn, -1)
        weights = self.weights.reshape(1, qn)
        z_norm = (value * weights).sum(dim=1, keepdim=True).clamp_min(self.floor)
        z_r = (grad_r * weights).sum(dim=1, keepdim=True)
        j_z = (jac * weights.unsqueeze(-1)).sum(dim=1)
        j_z_r = (jac_r * weights.unsqueeze(-1)).sum(dim=1)
        return z_norm, z_r, j_z, j_z_r

    def evaluate(self, features):
        value, grad, jac, grad_jac = self._cache_quantities(features)
        z_norm, z_r, j_z, j_z_r = self.normalization_terms(features[:, :1])
        inv = z_norm.reciprocal()
        inv2 = inv.square()
        inv3 = inv2 * inv

        g = value
        g_r = grad[:, 0:1]
        g_vr = grad[:, 1:2]
        g_vt = grad[:, 2:3]
        j_g = jac
        j_g_r = grad_jac[:, 0, :]
        j_g_vr = grad_jac[:, 1, :]
        j_g_vt = grad_jac[:, 2, :]

        q = g * inv
        q_r = g_r * inv - g * z_r * inv2
        q_vr = g_vr * inv
        q_vt = g_vt * inv
        j_q = j_g * inv - g * j_z * inv2
        j_q_r = (
            j_g_r * inv
            - g_r * j_z * inv2
            - j_g * z_r * inv2
            - g * j_z_r * inv2
            + 2.0 * g * z_r * j_z * inv3
        )
        j_q_vr = j_g_vr * inv - g_vr * j_z * inv2
        j_q_vt = j_g_vt * inv - g_vt * j_z * inv2
        return {
            "q": q,
            "q_r": q_r,
            "q_vr": q_vr,
            "q_vt": q_vt,
            "J_q": j_q,
            "J_q_r": j_q_r,
            "J_q_vr": j_q_vr,
            "J_q_vt": j_q_vt,
            "Z": z_norm,
        }


class SphericalVlasovPoissonProvider(torch.nn.Module, LAProvider):
    uses_dataloader = True

    def __init__(self, model, args):
        super().__init__()
        self.model = model
        self.base_model = model
        self.shift = float(args.nll_shift)
        self.floor = float(args.nll_floor)
        self.cbe_weight = float(args.cbe_weight)
        self.poisson_weight = float(args.poisson_weight)
        self.poisson_normalize = bool(args.poisson_normalize)
        self.poisson_floor = float(args.poisson_floor)
        self.vt_floor = float(args.vt_floor)
        self.qquad = ConditionalVelocityQuadrature(model.velocity_model, args)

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

    def _split_sizes(self):
        return (
            int(sum(p.numel() for p in self.model.density_model.parameters() if p.requires_grad)),
            int(sum(p.numel() for p in self.model.velocity_model.parameters() if p.requires_grad)),
            int(sum(p.numel() for p in self.model.potential_model.parameters() if p.requires_grad)),
        )

    def _pad(self, j_rho=None, j_q=None, j_psi=None):
        pr, pq, pp = self._split_sizes()
        rows = None
        for part in (j_rho, j_q, j_psi):
            if part is not None:
                rows = part.shape[0]
                break
        if rows is None:
            raise ValueError("at least one Jacobian block is required")
        ref = next(part for part in (j_rho, j_q, j_psi) if part is not None)
        pieces = [
            j_rho if j_rho is not None else ref.new_zeros(rows, pr),
            j_q if j_q is not None else ref.new_zeros(rows, pq),
            j_psi if j_psi is not None else ref.new_zeros(rows, pp),
        ]
        return torch.cat(pieces, dim=1)

    @torch.no_grad()
    def _radial_cache_quantities(self, wrapper, pos):
        leaf = wrapper.base_model
        y = torch.ones(pos.shape[0], 1, dtype=pos.dtype, device=pos.device)
        cache = leaf.build_cache((pos, y), _all_segments(leaf, pos))
        value = cache["f"].reshape(-1, 1)
        grad = leaf.grad(pos)[:, 0, :]
        jac = joint._jac_ostp_to_param_order(leaf.analytic_jacobian_from_cache(cache, out_dim=0), leaf)
        if jac.ndim == 3:
            jac = jac[:, 0]
        grad_jac = joint._jac_ostp_to_param_order(joint.spherical_density_grad_jacobian_from_cache(leaf, cache), leaf)
        if grad_jac.ndim == 4:
            grad_jac = grad_jac[:, 0]
        return leaf, cache, value, grad, jac, grad_jac

    @torch.no_grad()
    def _residual_and_jacobian(self, z):
        phase = spherical_phase_features(z, vt_floor=self.vt_floor)
        pos = phase["pos"]
        r = phase["r"]
        n = phase["n"]
        vr = phase["vr"]
        vt = phase["vt"]
        vt2 = phase["vt2"]

        rho_leaf, rho_cache, rho, rho_grad, j_rho, j_grad_rho = self._radial_cache_quantities(self.model.density_model, pos)
        psi_leaf, psi_cache, _psi, psi_grad, _j_psi, j_grad_psi = self._radial_cache_quantities(self.model.potential_model, pos)
        q_terms = self.qquad.evaluate(phase["features"])
        q = q_terms["q"]

        tiny = torch.as_tensor(torch.finfo(z.dtype).tiny, dtype=z.dtype, device=z.device)
        floor = torch.as_tensor(self.floor, dtype=z.dtype, device=z.device)
        log_f = torch.log(rho.clamp_min(floor)) + torch.log(q.clamp_min(floor))
        nll_inner = (torch.as_tensor(self.shift, dtype=z.dtype, device=z.device) - log_f).clamp_min(tiny)
        nll_res = torch.sqrt(2.0 * nll_inner)
        active = (rho > floor) & (q > floor)
        j_nll_rho = -j_rho / (rho.clamp_min(floor) * nll_res).clamp_min(tiny)
        j_nll_q = -q_terms["J_q"] / (q.clamp_min(floor) * nll_res).clamp_min(tiny)
        j_nll = self._pad(j_rho=j_nll_rho, j_q=j_nll_q)
        j_nll = torch.where(active, j_nll, torch.zeros_like(j_nll))

        residual_parts = [nll_res]
        jacobian_parts = [j_nll]
        cbe = None
        poisson = None

        if self.cbe_weight > 0.0:
            rho_r = (rho_grad * n).sum(dim=1, keepdim=True)
            psi_r = (psi_grad * n).sum(dim=1, keepdim=True)
            j_rho_r = torch.einsum("bi,bip->bp", n, j_grad_rho)
            j_psi_r = torch.einsum("bi,bip->bp", n, j_grad_psi)

            coeff_vr = vt2 / r + psi_r
            coeff_vt = -vr * vt2 / (r * vt)
            q_stream = vr * q_terms["q_r"] + coeff_vr * q_terms["q_vr"] + coeff_vt * q_terms["q_vt"]
            cbe = q * vr * rho_r + rho * q_stream

            j_cbe_rho = q * vr * j_rho_r + q_stream * j_rho
            j_cbe_q = (
                vr * rho_r * q_terms["J_q"]
                + rho
                * (
                    vr * q_terms["J_q_r"]
                    + coeff_vr * q_terms["J_q_vr"]
                    + coeff_vt * q_terms["J_q_vt"]
                )
            )
            j_cbe_psi = rho * q_terms["q_vr"] * j_psi_r
            residual_parts.append(math.sqrt(self.cbe_weight) * cbe)
            jacobian_parts.append(math.sqrt(self.cbe_weight) * self._pad(j_rho=j_cbe_rho, j_q=j_cbe_q, j_psi=j_cbe_psi))

        if self.poisson_weight > 0.0:
            lap_psi = psi_leaf.grad_grad_trace_from_cache(psi_cache, out_dim=0).reshape(-1, 1)
            j_lap_psi = joint._jac_ostp_to_param_order(
                psi_leaf.grad_grad_trace_analytic_jacobian_from_cache(psi_cache, out_dim=0),
                psi_leaf,
            )
            if j_lap_psi.ndim == 3:
                j_lap_psi = j_lap_psi[:, 0]
            poisson = lap_psi + 4.0 * math.pi * rho
            j_poisson = self._pad(j_rho=4.0 * math.pi * j_rho, j_psi=j_lap_psi)
            if self.poisson_normalize:
                denom = (4.0 * math.pi * condvel.plummer_spatial_density(pos)).clamp_min(self.poisson_floor)
                poisson = poisson / denom
                j_poisson = j_poisson / denom
            residual_parts.append(math.sqrt(self.poisson_weight) * poisson)
            jacobian_parts.append(math.sqrt(self.poisson_weight) * j_poisson)

        active_blocks = len(residual_parts)
        balance = math.sqrt(float(active_blocks))
        residual = torch.cat([balance * row for row in residual_parts], dim=0).contiguous()
        jacobian = torch.cat([balance * row for row in jacobian_parts], dim=0).contiguous()
        return residual, jacobian, rho * q, rho, q, cbe, poisson

    @torch.no_grad()
    def build_cache(self, data, **kw):
        if not isinstance(data, (tuple, list)) or len(data) < 1:
            raise TypeError("data must be (z,y) or (z,y,y_sigma)")
        z = data[0].to(device=device, dtype=dtype)
        residual, jacobian, df, rho, q, cbe, poisson = self._residual_and_jacobian(z)
        return {
            "SegmentedModel": False,
            "x": z,
            "y": torch.zeros_like(residual),
            "f": df,
            "rho": rho,
            "q": q,
            "cbe": cbe,
            "poisson": poisson,
            "r": residual,
            "J": jacobian,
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
    return SphericalVlasovPoissonProvider(model, args)


@torch.no_grad()
def predict_density(model, z, chunk):
    rows = []
    x = z[:, :3]
    for i0 in range(0, int(x.shape[0]), int(chunk)):
        rows.append(model.spatial_density(x[i0 : i0 + int(chunk)]))
    return torch.cat(rows, dim=0)


@torch.no_grad()
def residual_rms(model, z, args, chunk, key):
    provider = make_provider(model, args)
    rows = []
    for i0 in range(0, int(z.shape[0]), int(chunk)):
        cache = provider.build_cache((z[i0 : i0 + int(chunk)], torch.ones(1, 1, dtype=dtype, device=device)))
        value = cache[key]
        if value is not None:
            rows.append(value.reshape(-1).square())
    if not rows:
        return math.nan
    return float(torch.sqrt(torch.cat(rows).mean()).detach().cpu())


@torch.no_grad()
def conditional_los_marginal(model, qquad, pos, v_centers, args):
    n_quad = int(args.los_velocity_quadrature)
    nodes_np, weights_np = np.polynomial.legendre.leggauss(n_quad)
    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
    vmax = float(args.conditional_vmax)
    vxy = vmax * nodes
    wxy = vmax * weights
    vx_grid, vy_grid = torch.meshgrid(vxy, vxy, indexing="ij")
    weight_grid = torch.outer(wxy, wxy).reshape(-1)
    vx_flat = vx_grid.reshape(-1)
    vy_flat = vy_grid.reshape(-1)

    v_centers = v_centers.reshape(-1).to(dtype=dtype, device=device)
    nv = int(v_centers.numel())
    nq = int(weight_grid.numel())
    pos = pos.reshape(1, 3).to(dtype=dtype, device=device)
    radius = torch.linalg.vector_norm(pos, dim=-1, keepdim=True).clamp_min(1.0e-10)
    z_norm = qquad.normalization_terms(radius)[0]

    vel = torch.stack(
        (
            vx_flat.repeat(nv),
            vy_flat.repeat(nv),
            v_centers.repeat_interleave(nq),
        ),
        dim=1,
    )
    pos_rep = pos.expand(nv * nq, 3)
    features = spherical_velocity_features(pos_rep, vel, vt_floor=args.vt_floor)
    q = qquad.evaluate_value_with_norm(features, z_norm.expand(nv * nq, 1)).reshape(nv, nq)
    return (q * weight_grid.reshape(1, nq)).sum(dim=1)


@torch.no_grad()
def projected_area_density(model, r_centers, v_centers, args):
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(args.z_quadrature))
    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
    tan_arg = 0.5 * math.pi * nodes
    tan_u = torch.tan(tan_arg)
    sec2 = 1.0 / torch.cos(tan_arg).square()
    qquad = ConditionalVelocityQuadrature(model.velocity_model, args)

    rows = []
    for radius in r_centers:
        z_scale = torch.sqrt(1.0 + radius.square())
        z_los = z_scale * tan_u
        dz_du = z_scale * 0.5 * math.pi * sec2
        accum = torch.zeros_like(v_centers)
        for zi, wi, dzi in zip(z_los, weights, dz_du, strict=True):
            pos = torch.stack((radius, torch.zeros((), dtype=dtype, device=device), zi)).reshape(1, 3)
            rho = model.spatial_density(pos).reshape(())
            q_los = conditional_los_marginal(model, qquad, pos, v_centers, args)
            accum = accum + wi * dzi * rho * q_los
        rows.append(accum)
    return torch.stack(rows, dim=0)


@torch.no_grad()
def projection_arrays(model, args):
    r, v, d_r, d_v = base.make_projection_grid(args)
    target_area = base.exact_projected_plummer_area_density(r, v, args.z_quadrature)
    model_area = projected_area_density(model, r, v, args)
    if not bool(torch.isfinite(model_area).all()):
        bad = int((~torch.isfinite(model_area)).sum().detach().cpu())
        raise FloatingPointError(f"Projected VP model produced {bad}/{model_area.numel()} non-finite density values")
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
def psi_profile_arrays(model, args):
    radii = torch.linspace(0.0, float(args.psi_rmax), int(args.psi_bins), dtype=dtype, device=device)
    pos = torch.stack((radii, torch.zeros_like(radii), torch.zeros_like(radii)), dim=1)
    psi_true = plummer_relative_potential(pos).reshape(-1)
    psi_model = model.relative_potential(pos).reshape(-1)
    leaf = model.potential_model.base_model
    y = torch.ones(pos.shape[0], 1, dtype=dtype, device=device)
    cache = leaf.build_cache((pos, y), _all_segments(leaf, pos))
    lap_psi = leaf.grad_grad_trace_from_cache(cache, out_dim=0).reshape(-1)
    rho = model.spatial_density(pos).reshape(-1)
    poisson = lap_psi + 4.0 * math.pi * rho
    return {
        "r": radii,
        "psi_true": psi_true,
        "psi_model": psi_model,
        "psi_residual": psi_true - psi_model,
        "poisson": poisson,
    }


@torch.no_grad()
def psi_profile_metrics(psi):
    residual = psi["psi_residual"]
    target = psi["psi_true"]
    return {
        "psi_profile_rmse": float(torch.sqrt(torch.mean(residual.square())).detach().cpu()),
        "psi_profile_relative_rmse": float(
            (torch.sqrt(torch.mean(residual.square())) / torch.sqrt(torch.mean(target.square())).clamp_min(1.0e-300))
            .detach()
            .cpu()
        ),
        "psi_profile_max_abs_error": float(residual.abs().max().detach().cpu()),
        "poisson_profile_rms": float(torch.sqrt(torch.mean(psi["poisson"].square())).detach().cpu()),
    }


def plot_diagnostics(path, proj, spatial, psi, metrics, args):
    r = proj["r"].detach().cpu().numpy()
    v = proj["v"].detach().cpu().numpy()
    extent = [float(r[0]), float(r[-1]), float(v[0]), float(v[-1])]
    target = proj["target"].T.detach().cpu().numpy()
    model = proj["model"].T.detach().cpu().numpy()
    residual = proj["residual"].T.detach().cpu().numpy()
    density_vmax = float(max(target.max(), model.max()))
    residual_emax = float(np.max(np.abs(residual)))

    spatial_extent = [float(vv) for vv in spatial["extent"]]
    spatial_target = spatial["target"].detach().cpu().numpy()
    spatial_model = spatial["model"].detach().cpu().numpy()
    spatial_data_minus_model = spatial["data_minus_model"].detach().cpu().numpy()
    spatial_density_vmax = float(max(spatial_target.max(), spatial_model.max()))
    spatial_residual_emax = float(np.max(np.abs(spatial_data_minus_model)))

    fig, axes = plt.subplots(3, 3, figsize=(13.2, 11.4), constrained_layout=True)
    image_panels = [
        (target, "True Plummer", "viridis", extent, "R", "v_los", 0.0, density_vmax, "auto"),
        (
            model,
            f"VP model  RMSE={metrics['projection_rmse']:.2e}",
            "viridis",
            extent,
            "R",
            "v_los",
            0.0,
            density_vmax,
            "auto",
        ),
        (residual, "True - Model", "coolwarm", extent, "R", "v_los", -residual_emax, residual_emax, "auto"),
        (spatial_target, "True projected density", "viridis", spatial_extent, "x", "y", 0.0, spatial_density_vmax, "equal"),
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
    for ax, (img, title, cmap, panel_extent, xlabel, ylabel, vmin, vmax, aspect) in zip(axes[:2].reshape(-1), image_panels, strict=True):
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
        fig.colorbar(im, ax=ax, shrink=0.82)

    rr = psi["r"].detach().cpu().numpy()
    psi_true = psi["psi_true"].detach().cpu().numpy()
    psi_model = psi["psi_model"].detach().cpu().numpy()
    psi_res = psi["psi_residual"].detach().cpu().numpy()
    poisson = psi["poisson"].detach().cpu().numpy()

    ax = axes[2, 0]
    ax.plot(rr, psi_true, color="black", lw=2.0, label="true")
    ax.plot(rr, psi_model, color="tab:blue", lw=2.0, label="model")
    ax.set_title("Relative potential psi(r)")
    ax.set_xlabel("r")
    ax.set_ylabel("psi")
    ax.legend()

    ax = axes[2, 1]
    ax.axhline(0.0, color="black", lw=1.0)
    ax.plot(rr, psi_res, color="tab:red", lw=2.0)
    ax.set_title(f"True - model  RMSE={metrics['psi_profile_rmse']:.2e}")
    ax.set_xlabel("r")
    ax.set_ylabel("Delta psi")

    ax = axes[2, 2]
    ax.axhline(0.0, color="black", lw=1.0)
    ax.plot(rr, poisson, color="tab:purple", lw=2.0)
    ax.set_title(f"Poisson residual RMS={metrics['poisson_profile_rms']:.2e}")
    ax.set_xlabel("r")
    ax.set_ylabel("Delta psi + 4 pi rho")

    fig.suptitle(
        "Plummer spherical Vlasov-Poisson diagnostics: "
        f"CBE={metrics['validation_cbe_rms']:.3e}, "
        f"Poisson={metrics['validation_poisson_rms']:.3e}, "
        f"psi rel RMSE={metrics['psi_profile_relative_rmse']:.3e}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=230)
    plt.close(fig)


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
        log_file="plummer_spherical_vlasov_poisson_lm.log",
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
        row = {
            "epoch": epoch + 1,
            "train_loss": float(loss),
            "val_loss": float(loss_val) if loss_val is not None else math.nan,
        }
        history.append(row)
        if args.print_every and (epoch + 1) % int(args.print_every) == 0:
            print(
                f"epoch={epoch + 1:4d}  train_loss={float(loss):.6e}  "
                f"val_loss={float(loss_val) if loss_val is not None else math.nan:.6e}  "
                f"val_cbe={residual_rms(model, z_val, args, args.predict_chunk, 'cbe'):.3e}  "
                f"val_poisson={residual_rms(model, z_val, args, args.predict_chunk, 'poisson'):.3e}"
            )
        if opt.state.get("halt", False):
            break
    return history


@torch.no_grad()
def summarize(model, z_train, z_val, history, args):
    rho_val = predict_density(model, z_val, args.predict_chunk)
    rho_exact = condvel.plummer_spatial_density(z_val[:, :3])
    rho_rel = torch.sqrt(torch.mean((rho_val - rho_exact).square())) / torch.sqrt(torch.mean(rho_exact.square())).clamp_min(1.0e-300)
    psi_val = model.relative_potential(z_val[:, :3])
    psi_exact = plummer_relative_potential(z_val[:, :3])
    psi_rel = torch.sqrt(torch.mean((psi_val - psi_exact).square())) / torch.sqrt(torch.mean(psi_exact.square())).clamp_min(1.0e-300)
    return {
        "train_samples": int(z_train.shape[0]),
        "validation_samples": int(z_val.shape[0]),
        "density_segments": int(args.density_segments),
        "velocity_segments": int(args.segments),
        "potential_segments": int(args.potential_segments),
        "density_relative_rmse": float(rho_rel.detach().cpu()),
        "potential_relative_rmse": float(psi_rel.detach().cpu()),
        "validation_cbe_rms": residual_rms(model, z_val, args, args.predict_chunk, "cbe"),
        "validation_poisson_rms": residual_rms(model, z_val, args, args.predict_chunk, "poisson"),
        "epochs_run": len(history),
        "final_train_loss": history[-1]["train_loss"] if history else math.nan,
        "final_val_loss": history[-1]["val_loss"] if history else math.nan,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Prototype spherical Plummer Vlasov-Poisson fit.")
    parser.add_argument("--density-kernel", choices=["gaussian", "student-t", "bump"], default="student-t")
    parser.add_argument("--density-segments", type=int, default=1)
    parser.add_argument("--density-model-scale", type=float, default=0.1)
    parser.add_argument("--density-student-nu", type=float, default=8.0)
    parser.add_argument("--density-nu-floor", type=float, default=1.0e-3)
    parser.add_argument("--density-scale-multiplier", type=float, default=1.0)
    parser.add_argument("--density-seed-scale-floor", type=float, default=0.08)
    parser.add_argument("--density-exact-plummer-init", action="store_true")
    parser.add_argument("--density-bump-outer-radius", type=float, default=4.0)
    parser.add_argument("--density-bump-quadrature", type=int, default=1025)
    parser.add_argument("--potential-kernel", choices=["gaussian", "student-t"], default="gaussian")
    parser.add_argument("--potential-segments", type=int, default=8)
    parser.add_argument("--potential-model-scale", type=float, default=0.1)
    parser.add_argument("--potential-student-nu", type=float, default=8.0)
    parser.add_argument("--potential-nu-floor", type=float, default=1.0e-3)
    parser.add_argument("--potential-scale-multiplier", type=float, default=2.0)
    parser.add_argument("--potential-seed-scale-floor", type=float, default=0.30)
    parser.add_argument("--potential-bump-outer-radius", type=float, default=4.0)
    parser.add_argument("--potential-bump-quadrature", type=int, default=1025)
    parser.add_argument("--velocity-model", choices=["p-model", "t-model"], default="t-model")
    parser.add_argument("--segments", type=int, default=8)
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
    parser.add_argument("--conditional-vmax", type=float, default=2.0)
    parser.add_argument("--conditional-quadrature", type=int, default=13)
    parser.add_argument("--conditional-norm-floor", type=float, default=1.0e-14)
    parser.add_argument("--vt-floor", type=float, default=1.0e-10)
    parser.add_argument("--nll-shift", type=float, default=16.0)
    parser.add_argument("--nll-floor", type=float, default=1.0e-300)
    parser.add_argument("--cbe-weight", type=float, default=0.1)
    parser.add_argument("--poisson-weight", type=float, default=0.1)
    parser.add_argument("--poisson-normalize", action="store_true")
    parser.add_argument("--poisson-floor", type=float, default=1.0e-8)
    parser.add_argument("--rproj-max", type=float, default=8.0)
    parser.add_argument("--rproj-bins", type=int, default=40)
    parser.add_argument("--vlos-max", type=float, default=1.5)
    parser.add_argument("--vlos-bins", type=int, default=48)
    parser.add_argument("--z-quadrature", type=int, default=80)
    parser.add_argument("--los-velocity-quadrature", type=int, default=7)
    parser.add_argument("--xy-max", type=float, default=3.0)
    parser.add_argument("--xy-bins", type=int, default=80)
    parser.add_argument("--density-z-quadrature", type=int, default=160)
    parser.add_argument("--projection-density", choices=["annulus", "area"], default="annulus")
    parser.add_argument("--psi-rmax", type=float, default=8.0)
    parser.add_argument("--psi-bins", type=int, default=240)
    parser.add_argument("--predict-chunk", type=int, default=8192)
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
    model = make_model(args)
    configure_model(model, z_train, args)
    history = fit_model(model, z_train, z_val, args)
    metrics = summarize(model, z_train, z_val, history, args)

    if not args.no_plot:
        proj = projection_arrays(model, args)
        metrics.update(projection_metrics(proj))
        spatial = joint.spatial_density_arrays(model, z_val, args)
        metrics.update(joint.spatial_density_metrics(spatial))
        psi = psi_profile_arrays(model, args)
        metrics.update(psi_profile_metrics(psi))
        plot_diagnostics(Path(args.output).resolve(), proj, spatial, psi, metrics, args)

    payload = {
        "config": vars(args),
        "metrics": metrics,
        "notes": {
            "df": "f(x,v) = rho_alpha(r) q_beta(v_r,v_t | r)",
            "potential": "psi_gamma(r) is learned; acceleration in CBE is grad psi",
            "poisson": "Poisson residual is Delta psi + 4*pi*rho for G=M=1",
            "conditional_velocity": "q is a finite-quadrature conditional normalization of a 3D P/T model over (r,v_r,v_t)",
            "plot": "Three rows: projected (R,v_los), projected spatial density, and psi(r)/Poisson diagnostics",
        },
    }
    summary_path = Path(args.summary).resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print("\nPlummer spherical Vlasov-Poisson diagnostic")
    print("-------------------------------------------")
    print(
        f"density={args.density_kernel}/{args.density_segments}  "
        f"velocity={args.velocity_model}/{args.segments}  "
        f"potential={args.potential_kernel}/{args.potential_segments}  "
        f"rho_rel={metrics['density_relative_rmse']:.4e}  "
        f"psi_rel={metrics['potential_relative_rmse']:.4e}  "
        f"val_cbe={metrics['validation_cbe_rms']:.4e}  "
        f"val_poisson={metrics['validation_poisson_rms']:.4e}"
    )
    if not args.no_plot:
        print(
            f"proj_rel_rmse={metrics['projection_relative_rmse']:.4e}  "
            f"spatial_rel_rmse={metrics['spatial_true_model_relative_rmse']:.4e}  "
            f"psi_profile_rel_rmse={metrics['psi_profile_relative_rmse']:.4e}"
        )
        print(f"Saved figure to {Path(args.output).resolve()}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
