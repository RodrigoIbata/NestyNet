# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Fit the Plummer conditional velocity law at the true 3D radius.

This is the first conditional-velocity experiment for the DF decomposition

    f(x, v) = rho(x) q(v | x).

The spatial density is kept fixed to the exact Plummer density.  We sample
fairly from the full Plummer DF, compute the actual radius of each sample, and
fit a normalized 3D blobby density model to

    u = v / v_esc(r).

The resulting conditional is

    q(v | r) = v_esc(r)^-3 q0(v / v_esc(r)).

The fitted ``q0`` can be either a normalized ``P_Model`` or ``T_Model`` and is
optimized with the NestyNet LM likelihood path.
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

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plummer_utils as base  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

import nestynet  # noqa: E402
from nestynet.adaptors._protocols import LAProvider  # noqa: E402

dtype = base.dtype
device = base.device


MODEL_NAMES = {
    "p-model": "P_Model",
    "t-model": "T_Model",
}


def softplus_inverse(x):
    x = torch.as_tensor(x, dtype=dtype, device=device)
    tiny = torch.as_tensor(torch.finfo(x.dtype).tiny, dtype=x.dtype, device=x.device)
    threshold = torch.as_tensor(20.0, dtype=x.dtype, device=x.device)
    return torch.where(
        x > threshold,
        x + torch.log1p(-torch.exp(-x)),
        torch.log(torch.expm1(x).clamp_min(tiny)),
    )


def escape_speed(pos):
    r2 = (pos * pos).sum(dim=-1, keepdim=True)
    psi = (1.0 + r2).rsqrt()
    return torch.sqrt(2.0 * psi)


def scaled_velocity_samples(z):
    pos = z[:, :3]
    vel = z[:, 3:]
    scale = escape_speed(pos).clamp_min(torch.finfo(z.dtype).tiny)
    return vel / scale, scale


def exact_q0_u(u, nu=3.5):
    u2 = (u * u).sum(dim=-1, keepdim=True)
    inside = 1.0 - u2
    log_c = torch.lgamma(torch.as_tensor(nu + 2.5, dtype=u.dtype, device=u.device))
    log_c = log_c - torch.lgamma(torch.as_tensor(nu + 1.0, dtype=u.dtype, device=u.device))
    log_c = log_c - 1.5 * math.log(math.pi)
    q = torch.exp(log_c + float(nu) * torch.log(inside.clamp_min(torch.finfo(u.dtype).tiny)))
    return torch.where(inside > 0.0, q, torch.zeros_like(q))


def plummer_spatial_density(pos):
    r2 = (pos * pos).sum(dim=-1, keepdim=True)
    return (3.0 / (4.0 * math.pi)) * (1.0 + r2).pow(-2.5)


def plummer_potential_gradient(pos):
    r2 = (pos * pos).sum(dim=-1, keepdim=True)
    return pos * (1.0 + r2).pow(-1.5)


def exact_q0_grad_u(u, nu=3.5):
    q = exact_q0_u(u, nu=nu)
    u2 = (u * u).sum(dim=-1, keepdim=True)
    inside = 1.0 - u2
    factor = -2.0 * float(nu) * q / inside.clamp_min(torch.finfo(u.dtype).tiny)
    grad = factor * u
    return torch.where(inside > 0.0, grad, torch.zeros_like(grad))


def plummer_cbe_coefficients(z, normalize=True, floor=1.0e-12):
    z = z.reshape(-1, 6)
    pos = z[:, :3]
    vel = z[:, 3:]
    r2 = (pos * pos).sum(dim=-1, keepdim=True)
    one_plus_r2 = 1.0 + r2
    rho = plummer_spatial_density(pos).reshape(-1)
    scale = escape_speed(pos).reshape(-1).clamp_min(torch.finfo(z.dtype).tiny)
    u = vel / scale.reshape(-1, 1)

    grad_log_rho = -5.0 * pos / one_plus_r2
    grad_log_scale = -0.5 * pos / one_plus_r2
    grad_phi = plummer_potential_gradient(pos)

    v_dot_grad_log_rho = (vel * grad_log_rho).sum(dim=-1)
    v_dot_grad_log_scale = (vel * grad_log_scale).sum(dim=-1)
    coeff_q = rho * scale.pow(-3.0) * (v_dot_grad_log_rho - 3.0 * v_dot_grad_log_scale)
    coeff_grad = (
        -rho.reshape(-1, 1) * scale.pow(-3.0).reshape(-1, 1) * v_dot_grad_log_scale.reshape(-1, 1) * u
        - rho.reshape(-1, 1) * scale.pow(-4.0).reshape(-1, 1) * grad_phi
    )
    if normalize:
        denom = torch.sqrt(coeff_q.square() + coeff_grad.square().sum(dim=-1)).clamp_min(float(floor))
    else:
        denom = torch.ones_like(coeff_q)
    return u, coeff_q, coeff_grad, denom


def cbe_residual_from_q0(z, q0, grad_q0, normalize=True, floor=1.0e-12):
    _, coeff_q, coeff_grad, denom = plummer_cbe_coefficients(z, normalize=normalize, floor=floor)
    raw = coeff_q.reshape(-1, 1) * q0.reshape(-1, 1) + (coeff_grad * grad_q0.reshape(-1, 3)).sum(
        dim=-1, keepdim=True
    )
    return raw / denom.reshape(-1, 1), raw


def make_nll_phi(shift, floor):
    shift_t = torch.as_tensor(float(shift), dtype=dtype, device=device)
    floor_t = torch.as_tensor(float(floor), dtype=dtype, device=device)
    tiny = torch.as_tensor(torch.finfo(dtype).tiny, dtype=dtype, device=device)

    def phi_likelihood(f, y):
        f_safe = f.clamp_min(floor_t)
        inner = (shift_t - torch.log(f_safe)).clamp_min(tiny)
        return torch.sqrt(2.0 * inner)

    def dphi_df_likelihood(f, y):
        f_safe = f.clamp_min(floor_t)
        inner = (shift_t - torch.log(f_safe)).clamp_min(tiny)
        r = torch.sqrt(2.0 * inner).clamp_min(tiny)
        return -1.0 / (f_safe * r)

    return phi_likelihood, dphi_df_likelihood


def make_loader(x):
    y = torch.ones(x.shape[0], 1, dtype=dtype, device=device)
    return DataLoader(TensorDataset(x, y), batch_size=x.shape[0], shuffle=False, drop_last=False)


def make_velocity_model(args):
    kwargs = {}
    if args.velocity_model == "t-model":
        kwargs["nu_floor"] = args.nu_floor
    return nestynet.nets.NestyNet_Model(
        MODEL_NAMES[args.velocity_model],
        1,
        3,
        args.segments,
        args.model_scale,
        dtype,
        device,
        **kwargs,
    ).to(device).to(dtype)


@torch.no_grad()
def _farthest_point_centers(samples, k):
    samples = samples.reshape(-1, 3)
    k = int(k)
    if samples.shape[0] == 0:
        raise ValueError("Cannot initialize from an empty sample")
    mean = samples.mean(dim=0, keepdim=True)
    first = torch.argmin(((samples - mean) ** 2).sum(dim=1))
    centers = [samples[first]]
    min_d2 = ((samples - centers[0].reshape(1, 3)) ** 2).sum(dim=1)
    for _ in range(1, k):
        idx = torch.argmax(min_d2)
        centers.append(samples[idx])
        d2 = ((samples - centers[-1].reshape(1, 3)) ** 2).sum(dim=1)
        min_d2 = torch.minimum(min_d2, d2)
    return torch.stack(centers, dim=0)


@torch.no_grad()
def _sample_moment_centers_and_covariances(samples, segments, args):
    samples = samples.reshape(-1, 3)
    centers = _farthest_point_centers(samples, int(segments))
    for _ in range(int(getattr(args, "init_kmeans_iters", 8))):
        d2 = ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(dim=-1)
        labels = torch.argmin(d2, dim=1)
        new_centers = centers.clone()
        for seg in range(int(segments)):
            mask = labels == seg
            if bool(mask.any()):
                new_centers[seg] = samples[mask].mean(dim=0)
        shift = torch.linalg.vector_norm(new_centers - centers)
        centers = new_centers
        if float(shift.detach().cpu()) < 1.0e-10:
            break

    d2 = ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(dim=-1)
    labels = torch.argmin(d2, dim=1)
    global_center = samples.mean(dim=0)
    global_xc = samples - global_center.reshape(1, 3)
    global_cov = global_xc.T @ global_xc / float(max(1, int(samples.shape[0])))
    global_cov = 0.5 * (global_cov + global_cov.T)

    covariances = []
    counts = []
    dt = samples.dtype
    eye = torch.eye(3, dtype=dt, device=samples.device)
    covariance_floor = float(getattr(args, "init_covariance_floor", 1.0e-4))
    covariance_abs_floor = float(getattr(args, "init_covariance_abs_floor", 1.0e-6))
    covariance_scale = float(getattr(args, "init_covariance_scale", 1.0))
    for seg in range(int(segments)):
        mask = labels == seg
        count = int(mask.sum().item())
        if count >= 5:
            x = samples[mask]
            center = x.mean(dim=0)
            centers[seg] = center
            xc = x - center.reshape(1, 3)
            cov = xc.T @ xc / float(max(1, count))
        else:
            cov = global_cov
        cov = 0.5 * (cov + cov.T)
        trace = torch.trace(cov).clamp_min(torch.as_tensor(covariance_abs_floor, dtype=dt, device=samples.device))
        floor = covariance_floor * trace / 3.0 + covariance_abs_floor
        covariances.append(covariance_scale**2 * cov + floor * eye)
        counts.append(max(count, 1))
    return centers, torch.stack(covariances, dim=0), torch.as_tensor(counts, dtype=dt, device=samples.device)


@torch.no_grad()
def configure_velocity_model(model, u_samples, args):
    leaf = model.base_model
    segments = int(leaf.num_segments)
    tri = torch.tril_indices(3, 3, 0, device=device)

    initialization = str(getattr(args, "initialization", "sample-moments")).strip().lower()
    if initialization == "sample-moments":
        centers, covariances, counts = _sample_moment_centers_and_covariances(u_samples, segments, args)
        alpha = counts / counts.sum().clamp_min(torch.finfo(dtype).eps)
        logits = torch.log(alpha.clamp_min(1.0e-12))
        logits = logits - logits.mean()
    elif initialization == "random-samples":
        perm = torch.randperm(u_samples.shape[0], device=device)
        if u_samples.shape[0] >= segments:
            centers = u_samples.index_select(0, perm[:segments])
        else:
            repeats = math.ceil(segments / max(1, int(u_samples.shape[0])))
            centers = u_samples.index_select(0, perm).repeat(repeats, 1)[:segments]
        covariances = None
        logits = torch.zeros(segments, dtype=dtype, device=device)
    else:
        raise ValueError("--initialization must be 'sample-moments' or 'random-samples'")

    c0 = None
    if leaf.c_size:
        nu_floor = torch.as_tensor(getattr(leaf, "nu_floor", args.nu_floor), dtype=dtype, device=device)
        if float(args.student_nu) <= float(nu_floor):
            raise ValueError("--student-nu must be larger than --nu-floor")
        c0 = softplus_inverse(torch.as_tensor(args.student_nu, dtype=dtype, device=device) - nu_floor).reshape(1)

    for seg in range(segments):
        if covariances is None:
            jitter = torch.exp(0.45 * torch.randn(3, dtype=dtype, device=device))
            A = torch.diag(jitter / float(args.component_scale))
            lower = torch.tril_indices(3, 3, -1, device=device)
            A[lower[0], lower[1]] = 0.12 * torch.randn(lower.shape[1], dtype=dtype, device=device)
        else:
            cov = covariances[seg]
            if leaf.c_size:
                nu = torch.as_tensor(float(args.student_nu), dtype=dtype, device=device)
                precision = (nu / (nu - 2.0).clamp_min(torch.finfo(dtype).eps)) * torch.linalg.inv(cov)
            else:
                precision = torch.linalg.inv(cov)
            precision = 0.5 * (precision + precision.T)
            A = torch.linalg.cholesky(precision)
        update = {
            "a": logits[seg : seg + 1],
            "b": centers[seg],
            "K": A[tri[0], tri[1]].reshape(1, -1),
            "refresh": False,
            "update_seed": True,
        }
        if c0 is not None:
            update["c"] = c0
        leaf.set_segment_parameters(seg, **update)
    leaf._refresh_parameters_from_fixed()


class ConditionalVelocityDFProvider(torch.nn.Module, LAProvider):
    """Likelihood plus optional Plummer CBE residual for the scaled velocity model.

    The trainable model is ``q0(u)`` with ``u = v / v_esc(x)``.  For a phase-space
    batch the full first-stage DF is

        f(x, v) = rho_Plummer(x) v_esc(x)^-3 q0(v / v_esc(x)).

    The CBE residual is assembled analytically as

        v . grad_x f - grad Phi . grad_v f

    using the model's analytic ``q0`` and ``grad_u q0`` parameter derivatives.
    """

    uses_dataloader = True

    def __init__(self, model, args):
        super().__init__()
        segments = torch.arange(model.base_model.num_segments, device=device)
        self.segmented = nestynet.adaptors.SegmentedAdaptor(model, segments=segments, block_size_target=None)
        self.shift = float(getattr(args, "nll_shift", 8.0))
        self.floor = float(getattr(args, "nll_floor", 1.0e-300))
        self.cbe_weight = float(getattr(args, "cbe_weight", 0.0) or 0.0)
        self.cbe_normalize = not bool(getattr(args, "no_cbe_normalize", False))
        self.cbe_floor = float(getattr(args, "cbe_floor", 1.0e-12))

    @property
    def model(self):
        return self.segmented.model

    @property
    def base_model(self):
        return self.segmented.base_model

    def num_parameters(self):
        return self.segmented.num_parameters()

    @property
    def n_params(self):
        return self.num_parameters()

    @property
    def n_outputs(self):
        return 1

    def pre_block(self, block=None, *, theta=None):
        return self.segmented.pre_block(block, theta=theta)

    def blocks(self, block_size=None, shuffle=False):
        yield from self.segmented.blocks(block_size=block_size, shuffle=shuffle)

    def _segments_from_kwargs(self, kw):
        segments = kw.get("segments", None)
        if segments is None:
            segments = self.segmented._seg_arg
        if segments is None:
            segments = self.segmented.segments
        if segments is None:
            segments = torch.arange(self.base_model.num_segments, device=device, dtype=torch.long)
        return torch.as_tensor(segments, dtype=torch.long, device=device)

    def _input_to_u(self, x):
        x = x.reshape(-1, x.shape[-1])
        if x.shape[-1] == 6:
            u, _scale = scaled_velocity_samples(x)
            return u, x
        if x.shape[-1] == 3:
            return x, None
        raise ValueError("ConditionalVelocityDFProvider expects either 3D u or 6D phase-space samples")

    @torch.no_grad()
    def _residual_and_jacobian(self, x, segments):
        u, z = self._input_to_u(x)
        y = torch.ones(u.shape[0], 1, dtype=u.dtype, device=u.device)
        q_cache = self.base_model.build_cache((u, y), segments)
        q = q_cache["f"].reshape(-1, 1)
        j_q = self.base_model.analytic_jacobian_from_cache(q_cache, out_dim=0)
        if j_q.ndim == 3:
            j_q = j_q[:, 0]

        tiny = torch.as_tensor(torch.finfo(u.dtype).tiny, dtype=u.dtype, device=u.device)
        floor = torch.as_tensor(float(self.floor), dtype=u.dtype, device=u.device)
        shift = torch.as_tensor(float(self.shift), dtype=u.dtype, device=u.device)
        q_safe = q.clamp_min(floor)
        inner = (shift - torch.log(q_safe)).clamp_min(tiny)
        nll_residual = torch.sqrt(2.0 * inner)
        active = q > floor
        nll_jacobian = -j_q / (q_safe * nll_residual).clamp_min(tiny)
        nll_jacobian = torch.where(active, nll_jacobian, torch.zeros_like(nll_jacobian))

        residual_parts = [nll_residual]
        jacobian_parts = [nll_jacobian]
        cbe_raw = None
        cbe_normalized = None
        if self.cbe_weight > 0.0:
            if z is None:
                raise ValueError("--cbe-weight requires fitting with 6D phase-space samples, not pre-scaled u")
            q_grad = self.base_model.grad(u)[:, 0, :]
            j_grad = self.base_model.grad_analytic_jacobian_from_cache(q_cache, out_dim=0)
            if j_grad.ndim == 4:
                j_grad = j_grad[:, 0]
            _u, coeff_q, coeff_grad, denom = plummer_cbe_coefficients(
                z,
                normalize=self.cbe_normalize,
                floor=self.cbe_floor,
            )
            cbe_raw = coeff_q.reshape(-1, 1) * q + (coeff_grad * q_grad).sum(dim=-1, keepdim=True)
            cbe_normalized = cbe_raw / denom.reshape(-1, 1)
            cbe_jacobian = (
                coeff_q.reshape(-1, 1) * j_q
                + torch.einsum("bi,bip->bp", coeff_grad, j_grad)
            ) / denom.reshape(-1, 1)

            # ResidualsModule(normalization="mean") averages over all rows.
            # Doubling the rows would otherwise halve the NLL contribution.
            # This balance gives phi = mean(S - log q0) + 0.5*w*mean(CBE^2).
            balance = math.sqrt(2.0)
            residual_parts[0] = balance * residual_parts[0]
            jacobian_parts[0] = balance * jacobian_parts[0]
            residual_parts.append(balance * math.sqrt(self.cbe_weight) * cbe_normalized)
            jacobian_parts.append(balance * math.sqrt(self.cbe_weight) * cbe_jacobian)

        residual = torch.cat(residual_parts, dim=0).contiguous()
        jacobian = torch.cat(jacobian_parts, dim=0).contiguous()
        return residual, jacobian, q, q_cache, cbe_normalized, cbe_raw

    @torch.no_grad()
    def build_cache(self, data, **kw):
        if isinstance(data, (tuple, list)):
            if len(data) < 2:
                raise ValueError("data must be (x,y) or (x,y,y_sigma)")
            x = data[0]
        else:
            raise TypeError("data must be a tuple/list")
        segments = self._segments_from_kwargs(kw)
        x = x.to(device=device, dtype=dtype)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() > 2:
            x = x.view(-1, x.size(-1))
        residual, jacobian, q, q_cache, cbe_normalized, cbe_raw = self._residual_and_jacobian(x, segments)
        return {
            "SegmentedModel": True,
            "x": x,
            "y": torch.zeros(residual.shape[0], 1, dtype=residual.dtype, device=residual.device),
            "u": q_cache["x"],
            "f": q,
            "r": residual,
            "J": jacobian,
            "q_cache": q_cache,
            "cbe": cbe_normalized,
            "cbe_raw": cbe_raw,
            "S": int(q_cache["S"]),
            "Pseg": int(q_cache["Pseg"]),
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
        J = cache["J"]
        v = torch.as_tensor(v, dtype=J.dtype, device=J.device)
        if v.ndim == 2 and v.shape[0] == 1:
            v = v.reshape(-1)
        if v.ndim == 1:
            return (J * v.reshape(1, -1)).sum(dim=1, keepdim=True)
        if v.ndim == 2 and v.shape[0] == J.shape[1]:
            return J @ v
        raise ValueError(f"Bad jvp direction shape {tuple(v.shape)} for Jacobian shape {tuple(J.shape)}")

    def vjp(self, cache, w, out_dim=None, **kwargs):
        if out_dim not in (None, 0):
            return cache["J"].new_zeros(1, cache["J"].shape[1])
        J = cache["J"]
        w = torch.as_tensor(w, dtype=J.dtype, device=J.device)
        if w.ndim == 1 or (w.ndim == 2 and w.shape[-1] == 1):
            return (w.reshape(-1, 1) * J).sum(dim=0, keepdim=True)
        if w.ndim == 2 and w.shape[0] == J.shape[0]:
            return w.T @ J
        raise ValueError(f"Bad vjp weight shape {tuple(w.shape)} for Jacobian shape {tuple(J.shape)}")

    def dense(self, cache, out_dim=None):
        if out_dim not in (None, 0):
            P = cache["J"].shape[1]
            H = cache["J"].new_zeros(P, P)
            return H.unsqueeze(0) if out_dim is None else H
        H = cache["J"].T @ cache["J"]
        return H.unsqueeze(0) if out_dim is None else H

    def diag(self, cache, out_dim=None):
        if out_dim not in (None, 0):
            d = cache["J"].new_zeros(cache["J"].shape[1])
            return d.unsqueeze(0) if out_dim is None else d
        d = (cache["J"] * cache["J"]).sum(dim=0)
        return d.unsqueeze(0) if out_dim is None else d

    def dense_jacobian(self, cache=None, out_dim=None, **kwargs):
        if cache is None:
            return None
        return self.jacobian(cache, out_dim=out_dim)

    def dense_hessian(self, cache=None, out_dim=None, **kwargs):
        if cache is None:
            return None
        return self.dense(cache, out_dim=out_dim)


def make_provider(model, args):
    return ConditionalVelocityDFProvider(model, args)


def _scaled_u_from_fit_input(x):
    x = x.reshape(-1, x.shape[-1])
    if x.shape[-1] == 6:
        return scaled_velocity_samples(x)[0]
    if x.shape[-1] == 3:
        return x
    raise ValueError("fit input must be either 3D scaled velocities or 6D phase-space samples")


def fit_velocity_model(model, train_input, val_input, args):
    train_loader = make_loader(train_input)
    val_loader = make_loader(val_input)
    u_train = _scaled_u_from_fit_input(train_input)
    u_val = _scaled_u_from_fit_input(val_input)
    exact_val_q0_nll = float((-torch.log(exact_q0_u(u_val).clamp_min(float(args.nll_floor)))).mean().detach().cpu())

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
        log_file="plummer_conditional_velocity_lm.log",
    )
    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        model.parameters(),
        [train_factory],
        cfg=cfg,
        residual_module_factories_val=[val_factory],
    )

    history = []
    for epoch in range(int(args.epochs)):
        loss, loss_val = opt.step()
        train_nll = negative_log_q0(model, u_train, args.predict_chunk, args.nll_floor)
        val_nll = negative_log_q0(model, u_val, args.predict_chunk, args.nll_floor)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(loss),
                "val_loss": float(loss_val) if loss_val is not None else math.nan,
                "train_q0_nll": train_nll,
                "val_q0_nll": val_nll,
            }
        )
        if args.print_every and (epoch + 1) % int(args.print_every) == 0:
            cbe_msg = ""
            if float(getattr(args, "cbe_weight", 0.0) or 0.0) > 0.0 and train_input.shape[-1] == 6:
                cbe_msg = f"  val_cbe_rms={cbe_rms(model, val_input, args, args.predict_chunk):.3e}"
            print(
                f"epoch={epoch + 1:4d}  train_q0_nll={train_nll:.6e}  "
                f"val_q0_nll={val_nll:.6e}  val_q0_gap={val_nll - exact_val_q0_nll:.3e}"
                f"{cbe_msg}"
            )
        if opt.state.get("halt", False):
            break
    return history


@torch.no_grad()
def predict(model, x, chunk):
    out = []
    for i0 in range(0, int(x.shape[0]), int(chunk)):
        out.append(model(x[i0 : i0 + int(chunk)]))
    return torch.cat(out, dim=0)


@torch.no_grad()
def make_velocity_los_marginal(model):
    leaf = model.base_model
    if type(leaf).__name__ == "T_Model":
        projection = torch.zeros(1, 3, dtype=dtype, device=device)
        projection[0, 2] = 1.0
        return ("model", leaf.project_linear(projection))

    if type(leaf).__name__ == "P_Model":
        segments = torch.arange(leaf.num_segments, dtype=torch.long, device=device)
        alpha, b, _, omega, _ = leaf._gather_gaussian_params_for_segments(segments, device=device, dtype=dtype)
        sigma = torch.linalg.inv(0.5 * (omega + omega.transpose(-1, -2)))
        mean = b[:, 2].contiguous()
        var = sigma[:, 2, 2].clamp_min(torch.finfo(dtype).eps).contiguous()
        return ("gaussian", alpha.contiguous(), mean, var)

    raise TypeError(f"Unsupported velocity model leaf type {type(leaf).__name__!r}")


@torch.no_grad()
def evaluate_velocity_los_marginal(marginal, u_los, chunk):
    u = torch.as_tensor(u_los, dtype=dtype, device=device).reshape(-1)
    if marginal[0] == "model":
        return predict(marginal[1], u.reshape(-1, 1), chunk).reshape_as(u)

    _, alpha, mean, var = marginal
    z = u.reshape(-1, 1)
    log_terms = (
        torch.log(alpha.clamp_min(torch.finfo(dtype).tiny)).reshape(1, -1)
        - 0.5 * (math.log(2.0 * math.pi) + torch.log(var).reshape(1, -1))
        - 0.5 * (z - mean.reshape(1, -1)).square() / var.reshape(1, -1)
    )
    return torch.exp(torch.logsumexp(log_terms, dim=1).clamp_max(math.log(torch.finfo(dtype).max) - 8.0))


@torch.no_grad()
def negative_log_q0(model, u, chunk, floor):
    q = predict(model, u, chunk).clamp_min(float(floor))
    return float((-torch.log(q)).mean().detach().cpu())


@torch.no_grad()
def conditional_nll(model, u, scale, chunk, floor):
    q0_nll = negative_log_q0(model, u, chunk, floor)
    jac = float((3.0 * torch.log(scale.clamp_min(torch.finfo(scale.dtype).tiny))).mean().detach().cpu())
    return q0_nll + jac


@torch.no_grad()
def exact_conditional_nll(u, scale, floor):
    q0 = exact_q0_u(u).clamp_min(float(floor))
    log_q = torch.log(q0) - 3.0 * torch.log(scale.clamp_min(torch.finfo(scale.dtype).tiny))
    return float((-log_q).mean().detach().cpu())


@torch.no_grad()
def cbe_rms(model, z, args, chunk, raw=False):
    if z.shape[-1] != 6:
        return math.nan
    rows = []
    key = "cbe_raw" if raw else "cbe"
    for i0 in range(0, int(z.shape[0]), int(chunk)):
        z_chunk = z[i0 : i0 + int(chunk)]
        u, _scale = scaled_velocity_samples(z_chunk)
        q0 = model(u)
        grad_q0 = model.base_model.grad(u)[:, 0, :]
        value, raw_value = cbe_residual_from_q0(
            z_chunk,
            q0,
            grad_q0,
            normalize=not bool(getattr(args, "no_cbe_normalize", False)),
            floor=float(getattr(args, "cbe_floor", 1.0e-12)),
        )
        if key == "cbe_raw":
            value = raw_value
        rows.append(value.reshape(-1).square())
    vals = torch.cat(rows)
    return float(torch.sqrt(vals.mean()).detach().cpu())


@torch.no_grad()
def grid_diagnostics(model, args):
    xs = torch.linspace(-float(args.u_grid_max), float(args.u_grid_max), int(args.u_grid), dtype=dtype, device=device)
    spacing = float(xs[1] - xs[0]) if xs.numel() > 1 else 1.0
    X, Y, Z = torch.meshgrid(xs, xs, xs, indexing="ij")
    u = torch.stack((X.reshape(-1), Y.reshape(-1), Z.reshape(-1)), dim=-1)
    target = exact_q0_u(u)
    pred = predict(model, u, args.predict_chunk)
    diff = pred - target
    cell = spacing**3
    target_mass = (target * cell).sum()
    pred_mass = (pred * cell).sum()
    return {
        "q0_grid_rmse": float(torch.sqrt(torch.mean(diff.square())).detach().cpu()),
        "q0_grid_relative_rmse": float(
            (torch.sqrt(torch.mean(diff.square())) / torch.sqrt(torch.mean(target.square())).clamp_min(1.0e-300))
            .detach()
            .cpu()
        ),
        "q0_grid_target_mass": float(target_mass.detach().cpu()),
        "q0_grid_model_mass": float(pred_mass.detach().cpu()),
        "q0_grid_mass_error": float((pred_mass - target_mass).detach().cpu()),
        "q0_grid_max_abs_error": float(diff.abs().max().detach().cpu()),
    }


@torch.no_grad()
def radial_speed_profile(model, args):
    radii = torch.linspace(0.0, float(args.u_profile_max), int(args.u_profile_bins), dtype=dtype, device=device)
    dirs = base.random_directions(int(args.u_profile_dirs), dim=3)
    rows = []
    for radius in radii:
        u = radius * dirs
        q_mean = predict(model, u, args.predict_chunk).mean()
        rows.append(4.0 * math.pi * radius.square() * q_mean)
    model_pdf = torch.stack(rows).reshape(-1)
    exact_pdf = (4.0 * math.pi * radii.square() * exact_q0_u(radii.reshape(-1, 1) * dirs[:1]).reshape(-1))
    exact_pdf = torch.where(radii <= 1.0, exact_pdf, torch.zeros_like(exact_pdf))
    return radii, model_pdf, exact_pdf


@torch.no_grad()
def projected_conditional_area_density(model, r_centers, v_centers, n_z, chunk):
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(n_z))
    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
    tan_arg = 0.5 * math.pi * nodes
    tan_u = torch.tan(tan_arg)
    sec2 = 1.0 / torch.cos(tan_arg).square()
    marginal = make_velocity_los_marginal(model)

    rows = []
    for radius in r_centers:
        z_scale = torch.sqrt(1.0 + radius.square())
        z_los = z_scale * tan_u
        dz_du = z_scale * 0.5 * math.pi * sec2
        pos = torch.stack(
            (
                radius.expand_as(z_los),
                torch.zeros_like(z_los),
                z_los,
            ),
            dim=-1,
        )
        rho = plummer_spatial_density(pos).reshape(-1)
        vesc = escape_speed(pos).reshape(-1).clamp_min(torch.finfo(dtype).tiny)
        u_los = v_centers.reshape(-1, 1) / vesc.reshape(1, -1)
        q0_los = evaluate_velocity_los_marginal(marginal, u_los.reshape(-1), chunk).reshape(v_centers.numel(), -1)
        q_los = q0_los / vesc.reshape(1, -1)
        integrand = q_los * rho.reshape(1, -1) * dz_du.reshape(1, -1)
        rows.append((integrand * weights.reshape(1, -1)).sum(dim=1))
    return torch.stack(rows, dim=0)


@torch.no_grad()
def projection_arrays(model, args):
    r, v, d_r, d_v = base.make_projection_grid(args)
    target_area = base.exact_projected_plummer_area_density(r, v, args.z_quadrature)
    model_area = projected_conditional_area_density(model, r, v, args.z_quadrature, args.predict_chunk)
    finite = torch.isfinite(model_area)
    if not bool(finite.all()):
        bad = int((~finite).sum().detach().cpu())
        total = int(model_area.numel())
        raise FloatingPointError(f"Projected conditional model produced {bad}/{total} non-finite density values")
    model_area = torch.nan_to_num(model_area, nan=0.0, posinf=torch.finfo(dtype).max, neginf=0.0)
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
    sigma_rms = torch.sqrt(torch.mean((sigma_model - sigma_target).square()))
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
        "los_dispersion_rms_error": float(sigma_rms.detach().cpu()),
    }


@torch.no_grad()
def summarize(model, z_train, z_val, u_train, u_val, scale_train, scale_val, history, args):
    train_q0_nll = negative_log_q0(model, u_train, args.predict_chunk, args.nll_floor)
    val_q0_nll = negative_log_q0(model, u_val, args.predict_chunk, args.nll_floor)
    train_cond_nll = conditional_nll(model, u_train, scale_train, args.predict_chunk, args.nll_floor)
    val_cond_nll = conditional_nll(model, u_val, scale_val, args.predict_chunk, args.nll_floor)
    exact_train_q0_nll = float((-torch.log(exact_q0_u(u_train).clamp_min(float(args.nll_floor)))).mean().detach().cpu())
    exact_val_q0_nll = float((-torch.log(exact_q0_u(u_val).clamp_min(float(args.nll_floor)))).mean().detach().cpu())
    exact_train_cond_nll = exact_conditional_nll(u_train, scale_train, args.nll_floor)
    exact_val_cond_nll = exact_conditional_nll(u_val, scale_val, args.nll_floor)
    pred_val = predict(model, u_val, args.predict_chunk)
    exact_val = exact_q0_u(u_val)
    grid = grid_diagnostics(model, args)
    return {
        "velocity_model": args.velocity_model,
        "segments": int(model.base_model.num_segments),
        "train_samples": int(z_train.shape[0]),
        "validation_samples": int(z_val.shape[0]),
        "train_q0_nll": train_q0_nll,
        "validation_q0_nll": val_q0_nll,
        "exact_train_q0_nll": exact_train_q0_nll,
        "exact_validation_q0_nll": exact_val_q0_nll,
        "validation_q0_nll_gap": val_q0_nll - exact_val_q0_nll,
        "train_conditional_nll": train_cond_nll,
        "validation_conditional_nll": val_cond_nll,
        "exact_train_conditional_nll": exact_train_cond_nll,
        "exact_validation_conditional_nll": exact_val_cond_nll,
        "validation_conditional_nll_gap": val_cond_nll - exact_val_cond_nll,
        "validation_q0_sample_rmse": float(torch.sqrt(torch.mean((pred_val - exact_val).square())).detach().cpu()),
        "validation_q0_sample_relative_rmse": float(
            (torch.sqrt(torch.mean((pred_val - exact_val).square())) / torch.sqrt(torch.mean(exact_val.square())).clamp_min(1.0e-300))
            .detach()
            .cpu()
        ),
        "max_scaled_speed_train": float(torch.linalg.vector_norm(u_train, dim=-1).max().detach().cpu()),
        "max_scaled_speed_validation": float(torch.linalg.vector_norm(u_val, dim=-1).max().detach().cpu()),
        "train_cbe_rms": cbe_rms(model, z_train, args, args.predict_chunk),
        "validation_cbe_rms": cbe_rms(model, z_val, args, args.predict_chunk),
        "train_cbe_raw_rms": cbe_rms(model, z_train, args, args.predict_chunk, raw=True),
        "validation_cbe_raw_rms": cbe_rms(model, z_val, args, args.predict_chunk, raw=True),
        "epochs_run": len(history),
        "final_train_loss": history[-1]["train_loss"] if history else math.nan,
        "final_val_loss": history[-1]["val_loss"] if history else math.nan,
        **grid,
    }


def plot_profile(path, model, u_train, metrics, args):
    radii, model_pdf, exact_pdf = radial_speed_profile(model, args)
    speeds = torch.linalg.vector_norm(u_train, dim=-1).detach().cpu().numpy()
    radii_np = radii.detach().cpu().numpy()

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.6), constrained_layout=True)
    ax.hist(
        speeds,
        bins=int(args.u_profile_bins),
        range=(0.0, float(args.u_profile_max)),
        density=True,
        alpha=0.30,
        color="tab:gray",
        label="sample",
    )
    ax.plot(radii_np, exact_pdf.detach().cpu().numpy(), color="black", lw=2.0, label="exact")
    ax.plot(radii_np, model_pdf.detach().cpu().numpy(), color="tab:blue", lw=2.0, label=args.velocity_model)
    ax.set_xlabel("|u| = |v| / v_esc(r)")
    ax.set_ylabel("speed density")
    ax.set_title(
        f"Conditional velocity fit: val NLL gap={metrics['validation_conditional_nll_gap']:.3e}, "
        f"grid rel RMSE={metrics['q0_grid_relative_rmse']:.3e}"
    )
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_projection(path, proj, metrics, args):
    r = proj["r"].detach().cpu().numpy()
    v = proj["v"].detach().cpu().numpy()
    extent = [float(r[0]), float(r[-1]), float(v[0]), float(v[-1])]
    target = proj["target"].T.detach().cpu().numpy()
    model = proj["model"].T.detach().cpu().numpy()
    residual = proj["residual"].T.detach().cpu().numpy()
    density_vmax = float(max(target.max(), model.max()))
    residual_emax = float(np.max(np.abs(residual)))

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    panels = [
        (target, "True Plummer", "viridis", 0.0, density_vmax),
        (model, f"Conditional model  RMSE={metrics['projection_rmse']:.2e}", "viridis", 0.0, density_vmax),
        (residual, "True - Model", "coolwarm", -residual_emax, residual_emax),
    ]
    for ax, (img, title, cmap, vmin, vmax) in zip(axes, panels, strict=True):
        im = ax.imshow(
            img,
            cmap=cmap,
            extent=extent,
            origin="lower",
            aspect="auto",
            interpolation="bicubic",
            resample=True,
            rasterized=True,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title)
        ax.set_xlabel("R")
        ax.set_ylabel("v_los")
        fig.colorbar(im, ax=ax, shrink=0.84)
    fig.suptitle(
        "Plummer projected LOSVD from fitted q(v | true r): "
        f"{args.velocity_model}, gap={metrics['validation_conditional_nll_gap']:.3e}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Fit Plummer q(v | true r) with a normalized 3D P/T model.")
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
    parser.add_argument("--nll-shift", type=float, default=8.0)
    parser.add_argument("--nll-floor", type=float, default=1.0e-300)
    parser.add_argument("--cbe-weight", type=float, default=0.0)
    parser.add_argument("--cbe-floor", type=float, default=1.0e-12)
    parser.add_argument("--no-cbe-normalize", action="store_true")
    parser.add_argument("--rproj-max", type=float, default=8.0)
    parser.add_argument("--rproj-bins", type=int, default=70)
    parser.add_argument("--vlos-max", type=float, default=1.5)
    parser.add_argument("--vlos-bins", type=int, default=80)
    parser.add_argument("--z-quadrature", type=int, default=160)
    parser.add_argument("--projection-density", choices=["annulus", "area"], default="annulus")
    parser.add_argument("--u-grid", type=int, default=36)
    parser.add_argument("--u-grid-max", type=float, default=1.8)
    parser.add_argument("--u-profile-bins", type=int, default=80)
    parser.add_argument("--u-profile-dirs", type=int, default=512)
    parser.add_argument("--u-profile-max", type=float, default=1.4)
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
    u_train, scale_train = scaled_velocity_samples(z_train)
    u_val, scale_val = scaled_velocity_samples(z_val)

    model = make_velocity_model(args)
    configure_velocity_model(model, u_train, args)
    initial_train_q0_nll = negative_log_q0(model, u_train, args.predict_chunk, args.nll_floor)
    initial_val_q0_nll = negative_log_q0(model, u_val, args.predict_chunk, args.nll_floor)
    history = fit_velocity_model(model, z_train, z_val, args)
    metrics = summarize(model, z_train, z_val, u_train, u_val, scale_train, scale_val, history, args)
    metrics["initial_train_q0_nll"] = initial_train_q0_nll
    metrics["initial_validation_q0_nll"] = initial_val_q0_nll
    metrics["delta_validation_q0_nll"] = metrics["initial_validation_q0_nll"] - metrics["validation_q0_nll"]
    proj = projection_arrays(model, args)
    metrics.update(projection_metrics(proj))

    if not args.no_plot:
        plot_projection(Path(args.output).resolve(), proj, metrics, args)

    payload = {
        "config": vars(args),
        "metrics": metrics,
        "notes": {
            "conditional_density": "q(v|r) = v_esc(r)^-3 q0(v/v_esc(r))",
            "density_stage": "rho(r) is fixed to the exact Plummer density in this first-stage experiment",
            "cbe_objective": (
                "With CBE active and ResidualsModule normalization='mean', residual balancing gives "
                "phi = mean(S - log q0) + 0.5*cbe_weight*mean(CBE^2)."
            ),
        },
    }
    summary_path = Path(args.summary).resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print("\nPlummer conditional velocity diagnostic")
    print("---------------------------------------")
    print(
        f"model={args.velocity_model}  segments={args.segments}  "
        f"initial_val_q0_nll={metrics['initial_validation_q0_nll']:.4e}  "
        f"val_q0_nll={metrics['validation_q0_nll']:.4e}  "
        f"delta_val_q0_nll={metrics['delta_validation_q0_nll']:.4e}  "
        f"q0_gap={metrics['validation_q0_nll_gap']:.4e}  "
        f"val_cond_nll={metrics['validation_conditional_nll']:.4e}  "
        f"exact_val_cond_nll={metrics['exact_validation_conditional_nll']:.4e}  "
        f"gap={metrics['validation_conditional_nll_gap']:.4e}  "
        f"val_cbe={metrics['validation_cbe_rms']:.4e}  "
        f"proj_rel_rmse={metrics['projection_relative_rmse']:.4e}  "
        f"grid_rel_rmse={metrics['q0_grid_relative_rmse']:.4e}  "
        f"grid_mass={metrics['q0_grid_model_mass']:.6f}"
    )
    if not args.no_plot:
        print(f"Saved figure to {Path(args.output).resolve()}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
