# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Linked spherical Vlasov-Poisson Plummer experiment.

This is the follow-up to ``fit_plummer_spherical_vlasov_poisson.py``.  The old
script is kept as a transparent reference prototype.  This version ties density
and relative potential by construction:

    psi(r) = sum_k m_k / sqrt(r^2 + a_k^2),
    rho(r) = sum_k 3 m_k a_k^2 / [4 pi (r^2 + a_k^2)^(5/2)].

Therefore ``Delta psi + 4 pi rho = 0`` structurally for every parameter value,
the total mass is one, and the isolated 1/r potential tail is automatic.

The distribution function is

    f(x,v) = rho(r) q_beta(v_r, v_t | r),

where ``q_beta`` is a radius-conditioned velocity density built from a 3D
P_Model/T_Model over ``(r, v_r, v_t)`` and normalized over velocity at fixed
radius.  The conditional normalizer is tabulated on a 1D radial grid each LM
evaluation, which is much cheaper than doing the velocity quadrature once per
data radius.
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


def spherical_phase_features(z, vt_floor=1.0e-10, r_floor=1.0e-10):
    z = z.reshape(-1, 6).to(device=device, dtype=dtype)
    pos = z[:, :3]
    vel = z[:, 3:]
    r = torch.linalg.vector_norm(pos, dim=-1, keepdim=True).clamp_min(float(r_floor))
    n = pos / r
    vr = (vel * n).sum(dim=-1, keepdim=True)
    vt_vec = vel - vr * n
    vt2 = (vt_vec * vt_vec).sum(dim=-1, keepdim=True)
    vt = torch.sqrt(vt2 + float(vt_floor) ** 2)
    features = torch.cat((r, vr, vt), dim=1)
    return {"z": z, "pos": pos, "vel": vel, "r": r, "n": n, "vr": vr, "vt": vt, "vt2": vt2, "features": features}


def spherical_velocity_features(pos, vel, vt_floor=1.0e-10, r_floor=1.0e-10):
    pos = pos.reshape(-1, 3).to(device=device, dtype=dtype)
    vel = vel.reshape(-1, 3).to(device=device, dtype=dtype)
    r = torch.linalg.vector_norm(pos, dim=-1, keepdim=True).clamp_min(float(r_floor))
    n = pos / r
    vr = (vel * n).sum(dim=-1, keepdim=True)
    vt_vec = vel - vr * n
    vt = torch.sqrt((vt_vec * vt_vec).sum(dim=-1, keepdim=True) + float(vt_floor) ** 2)
    return torch.cat((r, vr, vt), dim=1)


class LinkedPlummerPotentialDensity(torch.nn.Module):
    """Positive Plummer-kernel mass mixture with structural Poisson consistency."""

    def __init__(self, components, scale_min=0.05, scale_max=6.0):
        super().__init__()
        self.components = int(components)
        if self.components < 1:
            raise ValueError("components must be positive")
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        if self.components == 1:
            self.register_buffer("weight_logits", torch.zeros(1, dtype=dtype, device=device))
        else:
            self.weight_logits = torch.nn.Parameter(torch.zeros(self.components, dtype=dtype, device=device))
        if self.components == 1:
            init = torch.ones(1, dtype=dtype, device=device)
        else:
            init = torch.logspace(math.log10(0.45), math.log10(3.5), self.components, dtype=dtype, device=device)
        self.log_scales = torch.nn.Parameter(torch.log(init.clamp(self.scale_min, self.scale_max)))

    @property
    def n_params(self):
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def _weights_scales(self):
        mass = torch.softmax(self.weight_logits, dim=0)
        scale = torch.exp(self.log_scales).clamp(self.scale_min, self.scale_max)
        return mass, scale

    @torch.no_grad()
    def initialize_plummer(self):
        self.weight_logits.zero_()
        self.log_scales.fill_(0.0)

    def quantities(self, pos):
        pos = pos.reshape(-1, 3).to(device=device, dtype=dtype)
        r = torch.linalg.vector_norm(pos, dim=-1, keepdim=True).clamp_min(1.0e-12)
        r2 = r.square()
        mass, scale = self._weights_scales()
        a2 = scale.square().reshape(1, -1)
        R2 = r2 + a2
        R = torch.sqrt(R2)
        psi_k = R.reciprocal()
        psi_r_k = -r / R.pow(3)
        rho_k = (3.0 / (4.0 * math.pi)) * a2 / R.pow(5)
        rho_r_k = -(15.0 / (4.0 * math.pi)) * a2 * r / R.pow(7)
        lap_psi_k = -4.0 * math.pi * rho_k

        psi = torch.einsum("k,bk->b", mass, psi_k).reshape(-1, 1)
        psi_r = torch.einsum("k,bk->b", mass, psi_r_k).reshape(-1, 1)
        rho = torch.einsum("k,bk->b", mass, rho_k).reshape(-1, 1)
        rho_r = torch.einsum("k,bk->b", mass, rho_r_k).reshape(-1, 1)
        lap_psi = torch.einsum("k,bk->b", mass, lap_psi_k).reshape(-1, 1)

        dpsi_dloga_k = -a2 / R.pow(3)
        dpsir_dloga_k = 3.0 * r * a2 / R.pow(5)
        drho_dloga_k = (3.0 / (4.0 * math.pi)) * (2.0 * a2 / R.pow(5) - 5.0 * a2.square() / R.pow(7))
        drhor_dloga_k = -(15.0 / (4.0 * math.pi)) * r * (2.0 * a2 / R.pow(7) - 7.0 * a2.square() / R.pow(9))
        dlap_dloga_k = -4.0 * math.pi * drho_dloga_k

        j_psi_s = mass.reshape(1, -1) * dpsi_dloga_k
        j_psir_s = mass.reshape(1, -1) * dpsir_dloga_k
        j_rho_s = mass.reshape(1, -1) * drho_dloga_k
        j_rhor_s = mass.reshape(1, -1) * drhor_dloga_k
        j_lap_s = mass.reshape(1, -1) * dlap_dloga_k
        if self.components == 1:
            j_psi = j_psi_s
            j_psir = j_psir_s
            j_rho = j_rho_s
            j_rhor = j_rhor_s
            j_lap = j_lap_s
        else:
            j_psi_w = mass.reshape(1, -1) * (psi_k - psi)
            j_psir_w = mass.reshape(1, -1) * (psi_r_k - psi_r)
            j_rho_w = mass.reshape(1, -1) * (rho_k - rho)
            j_rhor_w = mass.reshape(1, -1) * (rho_r_k - rho_r)
            j_lap_w = mass.reshape(1, -1) * (lap_psi_k - lap_psi)
            j_psi = torch.cat((j_psi_w, j_psi_s), dim=1)
            j_psir = torch.cat((j_psir_w, j_psir_s), dim=1)
            j_rho = torch.cat((j_rho_w, j_rho_s), dim=1)
            j_rhor = torch.cat((j_rhor_w, j_rhor_s), dim=1)
            j_lap = torch.cat((j_lap_w, j_lap_s), dim=1)

        grad_psi = psi_r * pos / r
        return {
            "r": r,
            "rho": rho,
            "rho_r": rho_r,
            "psi": psi,
            "psi_r": psi_r,
            "grad_psi": grad_psi,
            "lap_psi": lap_psi,
            "poisson": lap_psi + 4.0 * math.pi * rho,
            "J_rho": j_rho,
            "J_rho_r": j_rhor,
            "J_psi": j_psi,
            "J_psi_r": j_psir,
            "J_lap_psi": j_lap,
        }

    def spatial_density(self, pos):
        return self.quantities(pos)["rho"]

    def relative_potential(self, pos):
        return self.quantities(pos)["psi"]

    def forward(self, pos):
        return self.spatial_density(pos)


class AnalyticGaussianConditionalVelocity(torch.nn.Module):
    """Exactly normalized tangent-isotropic Gaussian mixture for q(v | r).

    The model evaluates a 3D velocity density at spherical velocity coordinates
    (v_r, v_t), where the two tangent-plane directions share the same precision.
    Each component is analytically normalized in d^3 v, so the mixture is
    normalized for every radius without numerical velocity quadrature.
    """

    exact_conditional = True

    def __init__(
        self,
        segments,
        basis_dim=1,
        radius_scale=1.0,
        precision_min=0.05,
        precision_max=8.0,
    ):
        super().__init__()
        self.segments = int(segments)
        self.basis_dim = int(basis_dim)
        if self.segments < 1:
            raise ValueError("segments must be positive")
        if self.basis_dim < 1:
            raise ValueError("basis_dim must be positive")
        self.radius_scale = float(radius_scale)
        self.precision_min = float(precision_min)
        self.precision_max = float(precision_max)
        if not self.precision_max > self.precision_min > 0.0:
            raise ValueError("precision bounds must satisfy 0 < min < max")
        shape = (self.segments, self.basis_dim)
        self.logit_coeff = torch.nn.Parameter(torch.zeros(shape, dtype=dtype, device=device))
        self.mu_coeff = torch.nn.Parameter(torch.zeros(shape, dtype=dtype, device=device))
        self.eta_r_coeff = torch.nn.Parameter(torch.zeros(shape, dtype=dtype, device=device))
        self.eta_t_coeff = torch.nn.Parameter(torch.zeros(shape, dtype=dtype, device=device))

    @property
    def n_params(self):
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    @staticmethod
    def _logit(x):
        x = torch.as_tensor(x, dtype=dtype, device=device).clamp(1.0e-8, 1.0 - 1.0e-8)
        return torch.log(x / (1.0 - x))

    def _raw_for_precision(self, precision):
        span = self.precision_max - self.precision_min
        y = (torch.as_tensor(precision, dtype=dtype, device=device) - self.precision_min) / span
        return self._logit(y)

    @torch.no_grad()
    def initialize_from_features(self, features):
        features = features.reshape(-1, 3).to(dtype=dtype, device=device)
        vr = features[:, 1]
        vt = features[:, 2]
        vr_sigma = torch.std(vr).clamp_min(0.15)
        vt_sigma = torch.sqrt(0.5 * torch.mean(vt.square()).clamp_min(0.15**2))
        if self.segments > 1:
            ladder = torch.exp(torch.linspace(-0.65, 0.65, self.segments, dtype=dtype, device=device))
        else:
            ladder = torch.ones(1, dtype=dtype, device=device)
        ar = (1.0 / (vr_sigma * ladder)).clamp(self.precision_min * 1.05, self.precision_max * 0.75)
        at = (1.0 / (vt_sigma * ladder)).clamp(self.precision_min * 1.05, self.precision_max * 0.75)
        self.logit_coeff.zero_()
        self.mu_coeff.zero_()
        self.eta_r_coeff.zero_()
        self.eta_t_coeff.zero_()
        self.eta_r_coeff[:, 0] = self._raw_for_precision(ar)
        self.eta_t_coeff[:, 0] = self._raw_for_precision(at)

    def _basis(self, r):
        r = r.reshape(-1, 1).to(dtype=dtype, device=device).clamp_min(0.0)
        r0 = max(float(self.radius_scale), 1.0e-8)
        tau = 2.0 * r / (r + r0) - 1.0
        tau_r = 2.0 * r0 / (r + r0).square()
        powers = []
        derivs = []
        one = torch.ones_like(tau)
        powers.append(one)
        derivs.append(torch.zeros_like(tau))
        for m in range(1, self.basis_dim):
            powers.append(tau.pow(m))
            derivs.append(float(m) * tau.pow(m - 1) * tau_r)
        return torch.cat(powers, dim=1), torch.cat(derivs, dim=1)

    def _precision(self, raw, raw_r):
        sig = torch.sigmoid(raw)
        span = self.precision_max - self.precision_min
        sig1 = sig * (1.0 - sig)
        sig2 = sig1 * (1.0 - 2.0 * sig)
        a = self.precision_min + span * sig
        a_raw = span * sig1
        a_raw2 = span * sig2
        a_r = a_raw * raw_r
        return a, a_r, a_raw, a_raw2

    def _quantities(self, features):
        features = features.reshape(-1, 3).to(dtype=dtype, device=device)
        r = features[:, 0:1]
        vr = features[:, 1:2]
        vt = features[:, 2:3]
        phi, dphi = self._basis(r)
        logits = torch.einsum("bt,st->bs", phi, self.logit_coeff)
        logits_r = torch.einsum("bt,st->bs", dphi, self.logit_coeff)
        mu = torch.einsum("bt,st->bs", phi, self.mu_coeff)
        mu_r = torch.einsum("bt,st->bs", dphi, self.mu_coeff)
        eta_r = torch.einsum("bt,st->bs", phi, self.eta_r_coeff)
        eta_r_r = torch.einsum("bt,st->bs", dphi, self.eta_r_coeff)
        eta_t = torch.einsum("bt,st->bs", phi, self.eta_t_coeff)
        eta_t_r = torch.einsum("bt,st->bs", dphi, self.eta_t_coeff)
        ar, ar_r, ar_raw, ar_raw2 = self._precision(eta_r, eta_r_r)
        at, at_r, at_raw, at_raw2 = self._precision(eta_t, eta_t_r)
        alpha = torch.softmax(logits, dim=1)
        logits_r_bar = (alpha * logits_r).sum(dim=1, keepdim=True)
        alpha_r_over_alpha = logits_r - logits_r_bar
        dvr = vr - mu
        vt2 = vt.square()
        qform = ar.square() * dvr.square() + at.square() * vt2
        normal = (2.0 * math.pi) ** -1.5 * ar * at.square()
        G = normal * torch.exp(-0.5 * qform)
        c = alpha * G
        q = c.sum(dim=1, keepdim=True)
        b_vr = -ar.square() * dvr
        b_vt = -at.square() * vt
        q_vr = (c * b_vr).sum(dim=1, keepdim=True)
        q_vt = (c * b_vt).sum(dim=1, keepdim=True)
        qform_r = 2.0 * ar * ar_r * dvr.square() - 2.0 * ar.square() * dvr * mu_r + 2.0 * at * at_r * vt2
        h = ar_r / ar + 2.0 * at_r / at - 0.5 * qform_r
        d = alpha_r_over_alpha + h
        q_r = (c * d).sum(dim=1, keepdim=True)
        return {
            "features": features,
            "phi": phi,
            "dphi": dphi,
            "logits_r": logits_r,
            "logits_r_bar": logits_r_bar,
            "alpha": alpha,
            "mu": mu,
            "mu_r": mu_r,
            "eta_r_r": eta_r_r,
            "eta_t_r": eta_t_r,
            "ar": ar,
            "at": at,
            "ar_r": ar_r,
            "at_r": at_r,
            "ar_raw": ar_raw,
            "at_raw": at_raw,
            "ar_raw2": ar_raw2,
            "at_raw2": at_raw2,
            "dvr": dvr,
            "vt": vt,
            "vt2": vt2,
            "G": G,
            "c": c,
            "q": q,
            "q_r": q_r,
            "q_vr": q_vr,
            "q_vt": q_vt,
            "b_vr": b_vr,
            "b_vt": b_vt,
            "h": h,
            "d": d,
        }

    def los_marginal(self, pos, v_los):
        """Exact 1D line-of-sight marginal for the local Gaussian mixture."""
        pos = pos.reshape(-1, 3).to(dtype=dtype, device=device)
        v_los = v_los.reshape(-1).to(dtype=dtype, device=device)
        r = torch.linalg.norm(pos, dim=1, keepdim=True).clamp_min(1.0e-12)
        cos_los = (pos[:, 2:3] / r).clamp(-1.0, 1.0)
        phi, _dphi = self._basis(r)
        logits = torch.einsum("bt,st->bs", phi, self.logit_coeff)
        mu = torch.einsum("bt,st->bs", phi, self.mu_coeff)
        eta_r = torch.einsum("bt,st->bs", phi, self.eta_r_coeff)
        eta_t = torch.einsum("bt,st->bs", phi, self.eta_t_coeff)
        ar, _ar_r, _ar_raw, _ar_raw2 = self._precision(eta_r, torch.zeros_like(eta_r))
        at, _at_r, _at_raw, _at_raw2 = self._precision(eta_t, torch.zeros_like(eta_t))
        alpha = torch.softmax(logits, dim=1)
        cos2 = cos_los.square()
        var = (cos2 / ar.square() + (1.0 - cos2) / at.square()).clamp_min(1.0e-300)
        mean = mu * cos_los
        dv = v_los.reshape(1, 1, -1) - mean.unsqueeze(-1)
        normal = (2.0 * math.pi * var).rsqrt().unsqueeze(-1)
        component = normal * torch.exp(-0.5 * dv.square() / var.unsqueeze(-1))
        return (alpha.unsqueeze(-1) * component).sum(dim=1)

    def _jacobians(self, qn):
        c = qn["c"]
        d = qn["d"]
        phi = qn["phi"]
        dphi = qn["dphi"]
        alpha = qn["alpha"]
        logits_r = qn["logits_r"]
        logits_r_bar = qn["logits_r_bar"]
        ar = qn["ar"]
        at = qn["at"]
        ar_r = qn["ar_r"]
        at_r = qn["at_r"]
        ar_raw = qn["ar_raw"]
        at_raw = qn["at_raw"]
        ar_raw2 = qn["ar_raw2"]
        at_raw2 = qn["at_raw2"]
        eta_r_r = qn["eta_r_r"]
        eta_t_r = qn["eta_t_r"]
        dvr = qn["dvr"]
        vt = qn["vt"]
        vt2 = qn["vt2"]
        mu_r = qn["mu_r"]
        b_vr = qn["b_vr"]
        b_vt = qn["b_vt"]
        B = c.shape[0]
        P = self.n_params
        J_q = c.new_zeros(B, P)
        J_q_r = c.new_zeros(B, P)
        J_q_vr = c.new_zeros(B, P)
        J_q_vt = c.new_zeros(B, P)

        col = 0
        for kind in ("logit", "mu", "eta_r", "eta_t"):
            for s in range(self.segments):
                for m in range(self.basis_dim):
                    ph = phi[:, m : m + 1]
                    dph = dphi[:, m : m + 1]
                    dlog_alpha = c.new_zeros(B, self.segments)
                    dlog_g = c.new_zeros(B, self.segments)
                    dD = c.new_zeros(B, self.segments)
                    dB_vr = c.new_zeros(B, self.segments)
                    dB_vt = c.new_zeros(B, self.segments)
                    if kind == "logit":
                        dlog_alpha -= alpha[:, s : s + 1] * ph
                        dlog_alpha[:, s : s + 1] += ph
                        d_lbar = alpha[:, s : s + 1] * ph * (logits_r[:, s : s + 1] - logits_r_bar) + alpha[:, s : s + 1] * dph
                        dD -= d_lbar
                        dD[:, s : s + 1] += dph
                    elif kind == "mu":
                        dm = ph
                        dm_r = dph
                        ar_s = ar[:, s : s + 1]
                        ar_r_s = ar_r[:, s : s + 1]
                        dvr_s = dvr[:, s : s + 1]
                        mu_r_s = mu_r[:, s : s + 1]
                        dlog_g[:, s : s + 1] = ar_s.square() * dvr_s * dm
                        dD[:, s : s + 1] = (2.0 * ar_s * ar_r_s * dvr_s - ar_s.square() * mu_r_s) * dm + ar_s.square() * dvr_s * dm_r
                        dB_vr[:, s : s + 1] = ar_s.square() * dm
                    elif kind == "eta_r":
                        ar_s = ar[:, s : s + 1]
                        ar_r_s = ar_r[:, s : s + 1]
                        ar_raw_s = ar_raw[:, s : s + 1]
                        ar_raw2_s = ar_raw2[:, s : s + 1]
                        eta_r_r_s = eta_r_r[:, s : s + 1]
                        dvr_s = dvr[:, s : s + 1]
                        mu_r_s = mu_r[:, s : s + 1]
                        da = ar_raw_s * ph
                        da_r = ar_raw2_s * ph * eta_r_r_s + ar_raw_s * dph
                        dlog_g[:, s : s + 1] = (1.0 / ar_s - ar_s * dvr_s.square()) * da
                        h_a = -ar_r_s / ar_s.square() - ar_r_s * dvr_s.square() + 2.0 * ar_s * dvr_s * mu_r_s
                        h_ar = 1.0 / ar_s - ar_s * dvr_s.square()
                        dD[:, s : s + 1] = h_a * da + h_ar * da_r
                        dB_vr[:, s : s + 1] = -2.0 * ar_s * dvr_s * da
                    elif kind == "eta_t":
                        at_s = at[:, s : s + 1]
                        at_r_s = at_r[:, s : s + 1]
                        at_raw_s = at_raw[:, s : s + 1]
                        at_raw2_s = at_raw2[:, s : s + 1]
                        eta_t_r_s = eta_t_r[:, s : s + 1]
                        vt_s = vt
                        vt2_s = vt2
                        da = at_raw_s * ph
                        da_r = at_raw2_s * ph * eta_t_r_s + at_raw_s * dph
                        dlog_g[:, s : s + 1] = (2.0 / at_s - at_s * vt2_s) * da
                        h_a = -2.0 * at_r_s / at_s.square() - at_r_s * vt2_s
                        h_ar = 2.0 / at_s - at_s * vt2_s
                        dD[:, s : s + 1] = h_a * da + h_ar * da_r
                        dB_vt[:, s : s + 1] = -2.0 * at_s * vt_s * da

                    dC = c * (dlog_alpha + dlog_g)
                    J_q[:, col] = dC.sum(dim=1)
                    J_q_r[:, col] = (dC * d + c * dD).sum(dim=1)
                    J_q_vr[:, col] = (dC * b_vr + c * dB_vr).sum(dim=1)
                    J_q_vt[:, col] = (dC * b_vt + c * dB_vt).sum(dim=1)
                    col += 1
        return J_q, J_q_r, J_q_vr, J_q_vt

    def evaluate(self, features, need_grad=True, need_jac=True, norm_table=None):
        qn = self._quantities(features)
        out = {"q": qn["q"]}
        if need_grad:
            out.update({"q_r": qn["q_r"], "q_vr": qn["q_vr"], "q_vt": qn["q_vt"]})
        if need_jac:
            J_q, J_q_r, J_q_vr, J_q_vt = self._jacobians(qn)
            out["J_q"] = J_q
            if need_grad:
                out.update({"J_q_r": J_q_r, "J_q_vr": J_q_vr, "J_q_vt": J_q_vt})
        return out


class AnalyticStudentTConditionalVelocity(AnalyticGaussianConditionalVelocity):
    """Exactly normalized tangent-isotropic Student-t mixture for q(v | r)."""

    def __init__(
        self,
        segments,
        basis_dim=1,
        radius_scale=1.0,
        precision_min=0.05,
        precision_max=8.0,
        student_nu=8.0,
    ):
        super().__init__(
            segments,
            basis_dim=basis_dim,
            radius_scale=radius_scale,
            precision_min=precision_min,
            precision_max=precision_max,
        )
        self.student_nu = float(student_nu)
        if self.student_nu <= 0.0:
            raise ValueError("student_nu must be positive")
        self.student_p = 0.5 * (self.student_nu + 3.0)
        self.student_norm = math.exp(
            math.lgamma(self.student_p) - math.lgamma(0.5 * self.student_nu) - 1.5 * math.log(self.student_nu * math.pi)
        )

    def _quantities(self, features):
        features = features.reshape(-1, 3).to(dtype=dtype, device=device)
        r = features[:, 0:1]
        vr = features[:, 1:2]
        vt = features[:, 2:3]
        phi, dphi = self._basis(r)
        logits = torch.einsum("bt,st->bs", phi, self.logit_coeff)
        logits_r = torch.einsum("bt,st->bs", dphi, self.logit_coeff)
        mu = torch.einsum("bt,st->bs", phi, self.mu_coeff)
        mu_r = torch.einsum("bt,st->bs", dphi, self.mu_coeff)
        eta_r = torch.einsum("bt,st->bs", phi, self.eta_r_coeff)
        eta_r_r = torch.einsum("bt,st->bs", dphi, self.eta_r_coeff)
        eta_t = torch.einsum("bt,st->bs", phi, self.eta_t_coeff)
        eta_t_r = torch.einsum("bt,st->bs", dphi, self.eta_t_coeff)
        ar, ar_r, ar_raw, ar_raw2 = self._precision(eta_r, eta_r_r)
        at, at_r, at_raw, at_raw2 = self._precision(eta_t, eta_t_r)
        alpha = torch.softmax(logits, dim=1)
        logits_r_bar = (alpha * logits_r).sum(dim=1, keepdim=True)
        alpha_r_over_alpha = logits_r - logits_r_bar
        dvr = vr - mu
        vt2 = vt.square()
        qform = ar.square() * dvr.square() + at.square() * vt2
        tail = (self.student_nu + qform).clamp_min(1.0e-300)
        normal = self.student_norm * ar * at.square()
        G = normal * (1.0 + qform / self.student_nu).pow(-self.student_p)
        c = alpha * G
        q = c.sum(dim=1, keepdim=True)
        g = (2.0 * self.student_p) / tail
        b_vr = -g * ar.square() * dvr
        b_vt = -g * at.square() * vt
        q_vr = (c * b_vr).sum(dim=1, keepdim=True)
        q_vt = (c * b_vt).sum(dim=1, keepdim=True)
        qform_r = 2.0 * ar * ar_r * dvr.square() - 2.0 * ar.square() * dvr * mu_r + 2.0 * at * at_r * vt2
        h = ar_r / ar + 2.0 * at_r / at - self.student_p * qform_r / tail
        d = alpha_r_over_alpha + h
        q_r = (c * d).sum(dim=1, keepdim=True)
        return {
            "features": features,
            "phi": phi,
            "dphi": dphi,
            "logits_r": logits_r,
            "logits_r_bar": logits_r_bar,
            "alpha": alpha,
            "mu": mu,
            "mu_r": mu_r,
            "eta_r_r": eta_r_r,
            "eta_t_r": eta_t_r,
            "ar": ar,
            "at": at,
            "ar_r": ar_r,
            "at_r": at_r,
            "ar_raw": ar_raw,
            "at_raw": at_raw,
            "ar_raw2": ar_raw2,
            "at_raw2": at_raw2,
            "dvr": dvr,
            "vt": vt,
            "vt2": vt2,
            "qform": qform,
            "qform_r": qform_r,
            "tail": tail,
            "g": g,
            "G": G,
            "c": c,
            "q": q,
            "q_r": q_r,
            "q_vr": q_vr,
            "q_vt": q_vt,
            "b_vr": b_vr,
            "b_vt": b_vt,
            "h": h,
            "d": d,
        }

    def los_marginal(self, pos, v_los):
        """Exact 1D line-of-sight marginal for the local Student-t mixture."""
        pos = pos.reshape(-1, 3).to(dtype=dtype, device=device)
        v_los = v_los.reshape(-1).to(dtype=dtype, device=device)
        r = torch.linalg.norm(pos, dim=1, keepdim=True).clamp_min(1.0e-12)
        cos_los = (pos[:, 2:3] / r).clamp(-1.0, 1.0)
        phi, _dphi = self._basis(r)
        logits = torch.einsum("bt,st->bs", phi, self.logit_coeff)
        mu = torch.einsum("bt,st->bs", phi, self.mu_coeff)
        eta_r = torch.einsum("bt,st->bs", phi, self.eta_r_coeff)
        eta_t = torch.einsum("bt,st->bs", phi, self.eta_t_coeff)
        ar, _ar_r, _ar_raw, _ar_raw2 = self._precision(eta_r, torch.zeros_like(eta_r))
        at, _at_r, _at_raw, _at_raw2 = self._precision(eta_t, torch.zeros_like(eta_t))
        alpha = torch.softmax(logits, dim=1)
        cos2 = cos_los.square()
        scale2 = (cos2 / ar.square() + (1.0 - cos2) / at.square()).clamp_min(1.0e-300)
        mean = mu * cos_los
        dv = v_los.reshape(1, 1, -1) - mean.unsqueeze(-1)
        coeff = math.exp(
            math.lgamma(0.5 * (self.student_nu + 1.0))
            - math.lgamma(0.5 * self.student_nu)
            - 0.5 * math.log(self.student_nu * math.pi)
        )
        component = coeff * scale2.rsqrt().unsqueeze(-1)
        component = component * (1.0 + dv.square() / (self.student_nu * scale2.unsqueeze(-1))).pow(-0.5 * (self.student_nu + 1.0))
        return (alpha.unsqueeze(-1) * component).sum(dim=1)

    def _jacobians(self, qn):
        c = qn["c"]
        d = qn["d"]
        phi = qn["phi"]
        dphi = qn["dphi"]
        alpha = qn["alpha"]
        logits_r = qn["logits_r"]
        logits_r_bar = qn["logits_r_bar"]
        ar = qn["ar"]
        at = qn["at"]
        ar_r = qn["ar_r"]
        at_r = qn["at_r"]
        ar_raw = qn["ar_raw"]
        at_raw = qn["at_raw"]
        ar_raw2 = qn["ar_raw2"]
        at_raw2 = qn["at_raw2"]
        eta_r_r = qn["eta_r_r"]
        eta_t_r = qn["eta_t_r"]
        dvr = qn["dvr"]
        vt = qn["vt"]
        vt2 = qn["vt2"]
        mu_r = qn["mu_r"]
        tail = qn["tail"]
        qform_r = qn["qform_r"]
        g = qn["g"]
        b_vr = qn["b_vr"]
        b_vt = qn["b_vt"]
        B = c.shape[0]
        P = self.n_params
        J_q = c.new_zeros(B, P)
        J_q_r = c.new_zeros(B, P)
        J_q_vr = c.new_zeros(B, P)
        J_q_vt = c.new_zeros(B, P)

        col = 0
        for kind in ("logit", "mu", "eta_r", "eta_t"):
            for s in range(self.segments):
                for m in range(self.basis_dim):
                    ph = phi[:, m : m + 1]
                    dph = dphi[:, m : m + 1]
                    dlog_alpha = c.new_zeros(B, self.segments)
                    dlog_g = c.new_zeros(B, self.segments)
                    dD = c.new_zeros(B, self.segments)
                    dB_vr = c.new_zeros(B, self.segments)
                    dB_vt = c.new_zeros(B, self.segments)
                    if kind == "logit":
                        dlog_alpha -= alpha[:, s : s + 1] * ph
                        dlog_alpha[:, s : s + 1] += ph
                        d_lbar = alpha[:, s : s + 1] * ph * (logits_r[:, s : s + 1] - logits_r_bar) + alpha[:, s : s + 1] * dph
                        dD -= d_lbar
                        dD[:, s : s + 1] += dph
                    elif kind == "mu":
                        dm = ph
                        dm_r = dph
                        ar_s = ar[:, s : s + 1]
                        ar_r_s = ar_r[:, s : s + 1]
                        at_s = at[:, s : s + 1]
                        dvr_s = dvr[:, s : s + 1]
                        mu_r_s = mu_r[:, s : s + 1]
                        tail_s = tail[:, s : s + 1]
                        qform_r_s = qform_r[:, s : s + 1]
                        g_s = g[:, s : s + 1]
                        dq = -2.0 * ar_s.square() * dvr_s * dm
                        dqr = (-4.0 * ar_s * ar_r_s * dvr_s + 2.0 * ar_s.square() * mu_r_s) * dm - 2.0 * ar_s.square() * dvr_s * dm_r
                        dlog_g[:, s : s + 1] = -self.student_p * dq / tail_s
                        dD[:, s : s + 1] = -self.student_p * (dqr / tail_s - qform_r_s * dq / tail_s.square())
                        dB_vr[:, s : s + 1] = g_s * ar_s.square() * dm + g_s * dq * ar_s.square() * dvr_s / tail_s
                        dB_vt[:, s : s + 1] = g_s * dq * at_s.square() * vt / tail_s
                    elif kind == "eta_r":
                        ar_s = ar[:, s : s + 1]
                        ar_r_s = ar_r[:, s : s + 1]
                        at_s = at[:, s : s + 1]
                        ar_raw_s = ar_raw[:, s : s + 1]
                        ar_raw2_s = ar_raw2[:, s : s + 1]
                        eta_r_r_s = eta_r_r[:, s : s + 1]
                        dvr_s = dvr[:, s : s + 1]
                        mu_r_s = mu_r[:, s : s + 1]
                        tail_s = tail[:, s : s + 1]
                        qform_r_s = qform_r[:, s : s + 1]
                        g_s = g[:, s : s + 1]
                        da = ar_raw_s * ph
                        da_r = ar_raw2_s * ph * eta_r_r_s + ar_raw_s * dph
                        dq = 2.0 * ar_s * da * dvr_s.square()
                        dqr = 2.0 * (da * ar_r_s + ar_s * da_r) * dvr_s.square() - 4.0 * ar_s * da * dvr_s * mu_r_s
                        dlog_g[:, s : s + 1] = da / ar_s - self.student_p * dq / tail_s
                        dD[:, s : s + 1] = da_r / ar_s - ar_r_s * da / ar_s.square()
                        dD[:, s : s + 1] -= self.student_p * (dqr / tail_s - qform_r_s * dq / tail_s.square())
                        dB_vr[:, s : s + 1] = -g_s * 2.0 * ar_s * da * dvr_s + g_s * dq * ar_s.square() * dvr_s / tail_s
                        dB_vt[:, s : s + 1] = g_s * dq * at_s.square() * vt / tail_s
                    elif kind == "eta_t":
                        ar_s = ar[:, s : s + 1]
                        at_s = at[:, s : s + 1]
                        at_r_s = at_r[:, s : s + 1]
                        at_raw_s = at_raw[:, s : s + 1]
                        at_raw2_s = at_raw2[:, s : s + 1]
                        eta_t_r_s = eta_t_r[:, s : s + 1]
                        dvr_s = dvr[:, s : s + 1]
                        tail_s = tail[:, s : s + 1]
                        qform_r_s = qform_r[:, s : s + 1]
                        g_s = g[:, s : s + 1]
                        da = at_raw_s * ph
                        da_r = at_raw2_s * ph * eta_t_r_s + at_raw_s * dph
                        dq = 2.0 * at_s * da * vt2
                        dqr = 2.0 * (da * at_r_s + at_s * da_r) * vt2
                        dlog_g[:, s : s + 1] = 2.0 * da / at_s - self.student_p * dq / tail_s
                        dD[:, s : s + 1] = 2.0 * (da_r / at_s - at_r_s * da / at_s.square())
                        dD[:, s : s + 1] -= self.student_p * (dqr / tail_s - qform_r_s * dq / tail_s.square())
                        dB_vr[:, s : s + 1] = g_s * dq * ar_s.square() * dvr_s / tail_s
                        dB_vt[:, s : s + 1] = -g_s * 2.0 * at_s * da * vt + g_s * dq * at_s.square() * vt / tail_s

                    dC = c * (dlog_alpha + dlog_g)
                    J_q[:, col] = dC.sum(dim=1)
                    J_q_r[:, col] = (dC * d + c * dD).sum(dim=1)
                    J_q_vr[:, col] = (dC * b_vr + c * dB_vr).sum(dim=1)
                    J_q_vt[:, col] = (dC * b_vt + c * dB_vt).sum(dim=1)
                    col += 1
        return J_q, J_q_r, J_q_vr, J_q_vt


def make_velocity_conditioned_model(args):
    conditional = str(getattr(args, "conditional_model", "quadrature")).strip().lower().replace("_", "-")
    if conditional == "analytic-gaussian":
        return AnalyticGaussianConditionalVelocity(
            args.segments,
            basis_dim=getattr(args, "analytic_basis_dim", 1),
            radius_scale=getattr(args, "analytic_radius_scale", 1.0),
            precision_min=getattr(args, "analytic_precision_min", 0.05),
            precision_max=getattr(args, "analytic_precision_max", 8.0),
        )
    if conditional == "analytic-student-t":
        return AnalyticStudentTConditionalVelocity(
            args.segments,
            basis_dim=getattr(args, "analytic_basis_dim", 1),
            radius_scale=getattr(args, "analytic_radius_scale", 1.0),
            precision_min=getattr(args, "analytic_precision_min", 0.05),
            precision_max=getattr(args, "analytic_precision_max", 8.0),
            student_nu=getattr(args, "analytic_student_nu", 8.0),
        )
    return condvel.make_velocity_model(args)


class LinkedVPModel(torch.nn.Module):
    def __init__(self, linked_pair, velocity_model):
        super().__init__()
        self.linked_pair = linked_pair
        self.velocity_model = velocity_model

    def spatial_density(self, x):
        return self.linked_pair.spatial_density(x)

    def relative_potential(self, x):
        return self.linked_pair.relative_potential(x)


def make_model(args):
    pair = LinkedPlummerPotentialDensity(
        args.potential_components,
        scale_min=args.potential_scale_min,
        scale_max=args.potential_scale_max,
    ).to(device).to(dtype)
    velocity_model = make_velocity_conditioned_model(args)
    return LinkedVPModel(pair, velocity_model).to(device).to(dtype)


def freeze_linked_pair(model):
    for param in model.linked_pair.parameters():
        param.requires_grad_(False)


@torch.no_grad()
def configure_model(model, z_samples, args):
    if args.exact_plummer_pair_init:
        model.linked_pair.initialize_plummer()
    if bool(getattr(args, "freeze_pair", False)):
        freeze_linked_pair(model)
    feats = spherical_phase_features(z_samples, vt_floor=args.vt_floor)["features"]
    if getattr(model.velocity_model, "exact_conditional", False):
        model.velocity_model.initialize_from_features(feats)
    else:
        condvel.configure_velocity_model(model.velocity_model, feats, args)


class TabulatedConditionalVelocity:
    """Conditional q(v_r,v_t | r) with radial-grid normalizer cache."""

    def __init__(self, velocity_model, args):
        self.model = velocity_model
        self.vmax = float(args.conditional_vmax)
        self.n_quad = int(args.conditional_quadrature)
        self.n_r = int(args.conditional_r_grid)
        self.r_max = float(args.conditional_r_max)
        self.floor = float(args.conditional_norm_floor)
        nodes_np, weights_np = np.polynomial.legendre.leggauss(self.n_quad)
        nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
        weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
        vr = self.vmax * nodes
        w_vr = self.vmax * weights
        vt = 0.5 * self.vmax * (nodes + 1.0)
        w_vt = 0.5 * self.vmax * weights
        vr_grid, vt_grid = torch.meshgrid(vr, vt, indexing="ij")
        self.vr_grid = vr_grid.reshape(-1).contiguous()
        self.vt_grid = vt_grid.reshape(-1).contiguous()
        self.weights = (torch.outer(w_vr, w_vt) * (2.0 * math.pi * vt_grid)).reshape(-1).contiguous()
        self.r_grid = torch.linspace(0.0, self.r_max, self.n_r, dtype=dtype, device=device)
        if self.n_r < 2:
            raise ValueError("--conditional-r-grid must be at least 2")

    @property
    def leaf(self):
        return self.model.base_model

    def _cache_quantities(self, features, need_grad=True, need_jac=True):
        leaf = self.leaf
        y = torch.ones(features.shape[0], 1, dtype=features.dtype, device=features.device)
        cache = leaf.build_cache((features, y), _all_segments(leaf, features))
        value = cache["f"].reshape(-1, 1)
        jac = None
        if need_jac:
            jac = joint._jac_ostp_to_param_order(leaf.analytic_jacobian_from_cache(cache, out_dim=0), leaf)
            if jac.ndim == 3:
                jac = jac[:, 0]
        if not need_grad:
            return value, None, jac, None
        grad = leaf.grad(features)[:, 0, :]
        grad_jac = None
        if need_jac:
            grad_jac = joint._jac_ostp_to_param_order(leaf.grad_analytic_jacobian_from_cache(cache, out_dim=0), leaf)
            if grad_jac.ndim == 4:
                grad_jac = grad_jac[:, 0]
        return value, grad, jac, grad_jac

    def build_norm_table(self, need_grad=True, need_jac=True):
        return self.build_norm_at_radii(self.r_grid, need_grad=need_grad, need_jac=need_jac)

    def build_norm_at_radii(self, radii, need_grad=True, need_jac=True):
        radii = radii.reshape(-1).to(device=device, dtype=dtype).clamp_min(0.0)
        nr = int(radii.numel())
        nq = int(self.weights.numel())
        features = torch.stack(
            (
                radii.repeat_interleave(nq),
                self.vr_grid.repeat(nr),
                self.vt_grid.repeat(nr),
            ),
            dim=1,
        )
        value, grad, jac, grad_jac = self._cache_quantities(features, need_grad=need_grad, need_jac=need_jac)
        value = value.reshape(nr, nq)
        weights = self.weights.reshape(1, nq)
        table = {"Z": (value * weights).sum(dim=1, keepdim=True).clamp_min(self.floor)}
        if need_grad:
            grad_r = grad[:, 0].reshape(nr, nq)
            table["Z_r"] = (grad_r * weights).sum(dim=1, keepdim=True)
        if need_jac:
            jac = jac.reshape(nr, nq, -1)
            table["J_Z"] = (jac * weights.unsqueeze(-1)).sum(dim=1)
            if need_grad:
                jac_r = grad_jac[:, 0, :].reshape(nr, nq, -1)
                table["J_Z_r"] = (jac_r * weights.unsqueeze(-1)).sum(dim=1)
        return table

    def _build_norm_table(self):
        return self.build_norm_table(need_grad=True, need_jac=True)

    def value(self, features):
        return self._cache_quantities(features, need_grad=False, need_jac=False)[0]

    def direct_normalizer(self, radii, n_quad):
        nodes_np, weights_np = np.polynomial.legendre.leggauss(int(n_quad))
        nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
        weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
        vr = self.vmax * nodes
        w_vr = self.vmax * weights
        vt = 0.5 * self.vmax * (nodes + 1.0)
        w_vt = 0.5 * self.vmax * weights
        vr_grid, vt_grid = torch.meshgrid(vr, vt, indexing="ij")
        quad_weights = (torch.outer(w_vr, w_vt) * (2.0 * math.pi * vt_grid)).reshape(-1).contiguous()
        radii = radii.reshape(-1).to(device=device, dtype=dtype).clamp_min(0.0)
        nr = int(radii.numel())
        nq = int(quad_weights.numel())
        features = torch.stack(
            (
                radii.repeat_interleave(nq),
                vr_grid.reshape(-1).repeat(nr),
                vt_grid.reshape(-1).repeat(nr),
            ),
            dim=1,
        )
        value = self.value(features).reshape(nr, nq)
        return (value * quad_weights.reshape(1, nq)).sum(dim=1, keepdim=True).clamp_min(self.floor)

    def _interp_table(self, table, radii):
        r = radii.reshape(-1).clamp(0.0, self.r_max)
        scaled = r / self.r_max * float(self.n_r - 1)
        idx0 = torch.floor(scaled).to(torch.long).clamp(0, self.n_r - 2)
        frac = (scaled - idx0.to(dtype)).reshape(-1, 1)

        def interp(values):
            return values.index_select(0, idx0) * (1.0 - frac) + values.index_select(0, idx0 + 1) * frac

        return {key: interp(value) for key, value in table.items()}

    def evaluate(self, features, need_grad=True, need_jac=True, norm_table=None):
        if norm_table is None:
            norm_table = self.build_norm_table(need_grad=need_grad, need_jac=need_jac)
        table = self._interp_table(norm_table, features[:, :1])
        value, grad, jac, grad_jac = self._cache_quantities(features, need_grad=need_grad, need_jac=need_jac)
        inv = table["Z"].reciprocal()
        q = value * inv
        out = {"q": q, "Z": table["Z"]}
        if need_jac:
            out["J_q"] = jac * inv - value * table["J_Z"] * inv.square()
        if not need_grad:
            return out
        g_r = grad[:, 0:1]
        g_vr = grad[:, 1:2]
        g_vt = grad[:, 2:3]
        j_g_r = grad_jac[:, 0, :]
        j_g_vr = grad_jac[:, 1, :]
        j_g_vt = grad_jac[:, 2, :]
        inv2 = inv.square()
        inv3 = inv2 * inv
        out.update(
            {
                "q_r": g_r * inv - value * table["Z_r"] * inv2,
                "q_vr": g_vr * inv,
                "q_vt": g_vt * inv,
            }
        )
        if need_jac:
            out.update(
                {
                    "J_q_r": (
                        j_g_r * inv
                        - g_r * table["J_Z"] * inv2
                        - jac * table["Z_r"] * inv2
                        - value * table["J_Z_r"] * inv2
                        + 2.0 * value * table["Z_r"] * table["J_Z"] * inv3
                    ),
                    "J_q_vr": j_g_vr * inv - g_vr * table["J_Z"] * inv2,
                    "J_q_vt": j_g_vt * inv - g_vt * table["J_Z"] * inv2,
                }
            )
        return out


def make_conditional_evaluator(velocity_model, args):
    if getattr(velocity_model, "exact_conditional", False):
        return velocity_model
    return TabulatedConditionalVelocity(velocity_model, args)


class LinkedSphericalVlasovProvider(torch.nn.Module, LAProvider):
    uses_dataloader = True

    def __init__(self, model, args, *, include_cbe=True):
        super().__init__()
        self.model = model
        self.base_model = model
        self.shift = float(args.nll_shift)
        self.floor = float(args.nll_floor)
        self.cbe_weight = float(args.cbe_weight) if include_cbe else 0.0
        self.vt_floor = float(args.vt_floor)
        self.conditional = make_conditional_evaluator(model.velocity_model, args)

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
        yield {"segments": None, "global_map": g, "analytic_map": g, "dimension_map": d, "weight": 1.0, "owner": id(self)}

    def _split_sizes(self):
        return (
            int(sum(p.numel() for p in self.model.linked_pair.parameters() if p.requires_grad)),
            int(sum(p.numel() for p in self.model.velocity_model.parameters() if p.requires_grad)),
        )

    def _pad(self, j_pair=None, j_q=None):
        ppair, pq = self._split_sizes()
        ref = j_pair if j_pair is not None else j_q
        rows = ref.shape[0]
        return torch.cat(
            (
                j_pair if j_pair is not None else ref.new_zeros(rows, ppair),
                j_q if j_q is not None else ref.new_zeros(rows, pq),
            ),
            dim=1,
        )

    @torch.no_grad()
    def _residual_and_jacobian(self, z):
        phase = spherical_phase_features(z, vt_floor=self.vt_floor)
        pair = self.model.linked_pair.quantities(phase["pos"])
        q_terms = self.conditional.evaluate(phase["features"], need_grad=self.cbe_weight > 0.0)
        pair_params, _vel_params = self._split_sizes()
        rho = pair["rho"]
        rho_r = pair["rho_r"]
        psi_r = pair["psi_r"]
        q = q_terms["q"]

        tiny = torch.as_tensor(torch.finfo(z.dtype).tiny, dtype=z.dtype, device=z.device)
        floor = torch.as_tensor(self.floor, dtype=z.dtype, device=z.device)
        log_f = torch.log(rho.clamp_min(floor)) + torch.log(q.clamp_min(floor))
        nll_inner = (torch.as_tensor(self.shift, dtype=z.dtype, device=z.device) - log_f).clamp_min(tiny)
        nll_res = torch.sqrt(2.0 * nll_inner)
        active = (rho > floor) & (q > floor)
        j_nll_pair = None
        if pair_params:
            j_nll_pair = -pair["J_rho"] / (rho.clamp_min(floor) * nll_res).clamp_min(tiny)
        j_nll_q = -q_terms["J_q"] / (q.clamp_min(floor) * nll_res).clamp_min(tiny)
        j_nll = torch.where(active, self._pad(j_pair=j_nll_pair, j_q=j_nll_q), torch.zeros_like(self._pad(j_pair=j_nll_pair, j_q=j_nll_q)))
        residual_parts = [nll_res]
        jacobian_parts = [j_nll]
        cbe = None

        if self.cbe_weight > 0.0:
            vr = phase["vr"]
            vt = phase["vt"]
            vt2 = phase["vt2"]
            r = phase["r"]
            rhor_over_rho = rho_r / rho.clamp_min(floor)
            q_r_over_q = q_terms["q_r"] / q.clamp_min(floor)
            q_vr_over_q = q_terms["q_vr"] / q.clamp_min(floor)
            q_vt_over_q = q_terms["q_vt"] / q.clamp_min(floor)
            coeff_vr = vt2 / r + psi_r
            coeff_vt = -vr * vt / r
            cbe = vr * (rhor_over_rho + q_r_over_q) + coeff_vr * q_vr_over_q + coeff_vt * q_vt_over_q

            j_rhor_over_rho = (pair["J_rho_r"] * rho - rho_r * pair["J_rho"]) / rho.clamp_min(floor).square()
            j_qr_over_q = (q_terms["J_q_r"] * q - q_terms["q_r"] * q_terms["J_q"]) / q.clamp_min(floor).square()
            j_qvr_over_q = (q_terms["J_q_vr"] * q - q_terms["q_vr"] * q_terms["J_q"]) / q.clamp_min(floor).square()
            j_qvt_over_q = (q_terms["J_q_vt"] * q - q_terms["q_vt"] * q_terms["J_q"]) / q.clamp_min(floor).square()
            j_cbe_pair = None
            if pair_params:
                j_cbe_pair = vr * j_rhor_over_rho + q_vr_over_q * pair["J_psi_r"]
            j_cbe_q = vr * j_qr_over_q + coeff_vr * j_qvr_over_q + coeff_vt * j_qvt_over_q
            residual_parts.append(math.sqrt(self.cbe_weight) * cbe)
            jacobian_parts.append(math.sqrt(self.cbe_weight) * self._pad(j_pair=j_cbe_pair, j_q=j_cbe_q))

        balance = math.sqrt(float(len(residual_parts)))
        residual = torch.cat([balance * row for row in residual_parts], dim=0).contiguous()
        jacobian = torch.cat([balance * row for row in jacobian_parts], dim=0).contiguous()
        return residual, jacobian, rho * q, rho, q, cbe, pair["poisson"]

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


def make_provider(model, args, *, include_cbe=True):
    return LinkedSphericalVlasovProvider(model, args, include_cbe=include_cbe)


@torch.no_grad()
def residual_rms(model, z, args, chunk, key):
    provider = make_provider(model, args, include_cbe=True)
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
def validation_df_stats(model, z, args, chunk):
    conditional = make_conditional_evaluator(model.velocity_model, args)
    norm_table = None
    if isinstance(conditional, TabulatedConditionalVelocity):
        norm_table = conditional.build_norm_table(need_grad=False, need_jac=False)
    log_f_rows = []
    q_rows = []
    floor = torch.as_tensor(float(args.nll_floor), dtype=dtype, device=device)
    for i0 in range(0, int(z.shape[0]), int(chunk)):
        zc = z[i0 : i0 + int(chunk)]
        phase = spherical_phase_features(zc, vt_floor=args.vt_floor)
        rho = model.spatial_density(phase["pos"]).clamp_min(floor)
        q = conditional.evaluate(phase["features"], need_grad=False, need_jac=False, norm_table=norm_table)["q"].clamp_min(floor)
        log_f_rows.append((torch.log(rho) + torch.log(q)).reshape(-1))
        q_rows.append(q.reshape(-1))
    log_f = torch.cat(log_f_rows)
    q_all = torch.cat(q_rows)
    return {
        "validation_nll": float((-log_f.mean()).detach().cpu()),
        "validation_q_median": float(torch.quantile(q_all, 0.50).detach().cpu()),
        "validation_q_p99": float(torch.quantile(q_all, 0.99).detach().cpu()),
        "validation_q_max": float(q_all.max().detach().cpu()),
    }


@torch.no_grad()
def conditional_norm_audit(model, z, args):
    n_fine = int(getattr(args, "norm_audit_quadrature", 0) or 0)
    if n_fine <= 0:
        return {}
    if getattr(model.velocity_model, "exact_conditional", False):
        return {"norm_audit_exact": True}
    qtab = TabulatedConditionalVelocity(model.velocity_model, args)
    n = min(int(z.shape[0]), int(getattr(args, "diagnostic_samples", 1024)))
    radii = spherical_phase_features(z[:n], vt_floor=args.vt_floor)["r"]
    z_ref = qtab.build_norm_at_radii(radii, need_grad=False, need_jac=False)["Z"]
    z_fine = qtab.direct_normalizer(radii, n_fine)
    ratio = (z_fine / z_ref.clamp_min(qtab.floor)).reshape(-1)
    return {
        "norm_audit_quadrature": n_fine,
        "norm_audit_ratio_median": float(torch.quantile(ratio, 0.50).detach().cpu()),
        "norm_audit_ratio_p99": float(torch.quantile(ratio, 0.99).detach().cpu()),
        "norm_audit_ratio_max": float(ratio.max().detach().cpu()),
    }


def fit_model(model, z_train, args):
    train_loader = make_loader(z_train)

    def train_factory(_):
        return nestynet.optimizer.ResidualsModule([make_provider(model, args, include_cbe=args.cbe_weight > 0.0)], train_loader, device)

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
        log_file="plummer_spherical_vlasov_poisson_linked_lm.log",
    )
    opt = nestynet.optimizer.Predictive_LM_Optimizer([p for p in model.parameters() if p.requires_grad], [train_factory], cfg=cfg)
    history = []
    for epoch in range(int(args.epochs)):
        loss, _loss_val = opt.step()
        row = {"epoch": epoch + 1, "train_loss": float(loss)}
        history.append(row)
        if args.print_every and (epoch + 1) % int(args.print_every) == 0:
            cbe_msg = ""
            if float(args.cbe_weight) > 0.0:
                cbe_msg = f"  train_cbe={residual_rms(model, z_train[: min(z_train.shape[0], 512)], args, args.predict_chunk, 'cbe'):.3e}"
            print(f"epoch={epoch + 1:4d}  train_loss={float(loss):.6e}{cbe_msg}")
        if opt.state.get("halt", False):
            break
    return history


@torch.no_grad()
def los_velocity_quadrature(args):
    n_quad = int(args.los_velocity_quadrature)
    nodes_np, weights_np = np.polynomial.legendre.leggauss(n_quad)
    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
    vmax = float(args.conditional_vmax)
    vxy = vmax * nodes
    wxy = vmax * weights
    vx_grid, vy_grid = torch.meshgrid(vxy, vxy, indexing="ij")
    weight_grid = torch.outer(wxy, wxy).reshape(-1)
    return {"vx": vx_grid.reshape(-1).contiguous(), "vy": vy_grid.reshape(-1).contiguous(), "weights": weight_grid.contiguous()}


@torch.no_grad()
def conditional_los_marginal(model, conditional, pos, v_centers, args, *, norm_table=None, los_quad=None):
    if hasattr(conditional, "los_marginal"):
        return conditional.los_marginal(pos, v_centers).reshape(-1)
    if los_quad is None:
        los_quad = los_velocity_quadrature(args)
    vx_flat = los_quad["vx"]
    vy_flat = los_quad["vy"]
    weight_grid = los_quad["weights"]
    v_centers = v_centers.reshape(-1).to(dtype=dtype, device=device)
    nv = int(v_centers.numel())
    nq = int(weight_grid.numel())
    pos = pos.reshape(1, 3).to(dtype=dtype, device=device)
    vel = torch.stack((vx_flat.repeat(nv), vy_flat.repeat(nv), v_centers.repeat_interleave(nq)), dim=1)
    features = spherical_velocity_features(pos.expand(nv * nq, 3), vel, vt_floor=args.vt_floor)
    if isinstance(conditional, TabulatedConditionalVelocity) and str(getattr(args, "projection_norm_mode", "tabulated")) == "local":
        local_z = conditional.build_norm_at_radii(features[:1, :1], need_grad=False, need_jac=False)["Z"].reshape(())
        q = (conditional.value(features) / local_z.clamp_min(conditional.floor)).reshape(nv, nq)
    else:
        q = conditional.evaluate(features, need_grad=False, need_jac=False, norm_table=norm_table)["q"].reshape(nv, nq)
    return (q * weight_grid.reshape(1, nq)).sum(dim=1)


@torch.no_grad()
def projected_area_density(model, r_centers, v_centers, args):
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(args.z_quadrature))
    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    weights = torch.as_tensor(weights_np, dtype=dtype, device=device)
    tan_arg = 0.5 * math.pi * nodes
    tan_u = torch.tan(tan_arg)
    sec2 = 1.0 / torch.cos(tan_arg).square()
    conditional = make_conditional_evaluator(model.velocity_model, args)
    norm_table = None
    if isinstance(conditional, TabulatedConditionalVelocity) and str(getattr(args, "projection_norm_mode", "tabulated")) == "tabulated":
        norm_table = conditional.build_norm_table(need_grad=False, need_jac=False)
    los_quad = los_velocity_quadrature(args)
    rows = []
    for radius in r_centers:
        z_scale = torch.sqrt(1.0 + radius.square())
        z_los = z_scale * tan_u
        dz_du = z_scale * 0.5 * math.pi * sec2
        accum = torch.zeros_like(v_centers)
        for zi, wi, dzi in zip(z_los, weights, dz_du, strict=True):
            pos = torch.stack((radius, torch.zeros((), dtype=dtype, device=device), zi)).reshape(1, 3)
            rho = model.spatial_density(pos).reshape(())
            q_los = conditional_los_marginal(model, conditional, pos, v_centers, args, norm_table=norm_table, los_quad=los_quad)
            accum = accum + wi * dzi * rho * q_los
        rows.append(accum)
    return torch.stack(rows, dim=0)


@torch.no_grad()
def projection_arrays(model, args):
    r, v, d_r, d_v = base.make_projection_grid(args)
    target_area = base.exact_projected_plummer_area_density(r, v, args.z_quadrature)
    model_area = projected_area_density(model, r, v, args)
    factor = 2.0 * math.pi * r.reshape(-1, 1)
    if args.projection_density == "annulus":
        target = factor * target_area
        pred = factor * model_area
    else:
        target = target_area
        pred = model_area
    return {"r": r, "v": v, "dr": d_r, "dv": d_v, "target_area": target_area, "model_area": model_area, "target": target, "model": pred, "residual": target - pred}


@torch.no_grad()
def projection_metrics(proj):
    residual = proj["residual"]
    target = proj["target"]
    dr = proj["dr"]
    dv = proj["dv"]
    return {
        "projection_rmse": float(torch.sqrt(torch.mean(residual.square())).detach().cpu()),
        "projection_relative_rmse": float((torch.sqrt(torch.mean(residual.square())) / torch.sqrt(torch.mean(target.square())).clamp_min(1.0e-300)).detach().cpu()),
        "projection_max_abs_error": float(residual.abs().max().detach().cpu()),
        "projection_target_mass": float((proj["target"].sum() * dr * dv).detach().cpu()),
        "projection_model_mass": float((proj["model"].sum() * dr * dv).detach().cpu()),
        "projection_model_max": float(proj["model"].max().detach().cpu()),
    }


@torch.no_grad()
def psi_profile_arrays(model, args):
    radii = torch.linspace(0.0, float(args.psi_rmax), int(args.psi_bins), dtype=dtype, device=device)
    pos = torch.stack((radii, torch.zeros_like(radii), torch.zeros_like(radii)), dim=1)
    pair = model.linked_pair.quantities(pos)
    psi_true = plummer_relative_potential(pos).reshape(-1)
    psi_model = pair["psi"].reshape(-1)
    return {"r": radii, "psi_true": psi_true, "psi_model": psi_model, "psi_residual": psi_true - psi_model, "poisson": pair["poisson"].reshape(-1)}


@torch.no_grad()
def summarize(model, z_train, z_val, history, args):
    rho_val = model.spatial_density(z_val[:, :3])
    rho_exact = condvel.plummer_spatial_density(z_val[:, :3])
    psi_val = model.relative_potential(z_val[:, :3])
    psi_exact = plummer_relative_potential(z_val[:, :3])
    rho_rel = torch.sqrt(torch.mean((rho_val - rho_exact).square())) / torch.sqrt(torch.mean(rho_exact.square())).clamp_min(1.0e-300)
    psi_rel = torch.sqrt(torch.mean((psi_val - psi_exact).square())) / torch.sqrt(torch.mean(psi_exact.square())).clamp_min(1.0e-300)
    pair = model.linked_pair.quantities(z_val[:, :3])
    summary = {
        "train_samples": int(z_train.shape[0]),
        "validation_samples": int(z_val.shape[0]),
        "potential_components": int(args.potential_components),
        "conditional_model": str(getattr(args, "conditional_model", "quadrature")),
        "velocity_segments": int(args.segments),
        "density_relative_rmse": float(rho_rel.detach().cpu()),
        "potential_relative_rmse": float(psi_rel.detach().cpu()),
        "validation_cbe_rms": residual_rms(model, z_val[: min(z_val.shape[0], int(args.diagnostic_samples))], args, args.predict_chunk, "cbe") if args.cbe_weight > 0.0 else math.nan,
        "validation_poisson_rms": float(torch.sqrt(torch.mean(pair["poisson"].square())).detach().cpu()),
        "epochs_run": len(history),
        "final_train_loss": history[-1]["train_loss"] if history else math.nan,
    }
    summary.update(validation_df_stats(model, z_val, args, args.predict_chunk))
    summary.update(conditional_norm_audit(model, z_val, args))
    return summary


@torch.no_grad()
def psi_profile_metrics(psi):
    residual = psi["psi_residual"]
    target = psi["psi_true"]
    return {
        "psi_profile_rmse": float(torch.sqrt(torch.mean(residual.square())).detach().cpu()),
        "psi_profile_relative_rmse": float((torch.sqrt(torch.mean(residual.square())) / torch.sqrt(torch.mean(target.square())).clamp_min(1.0e-300)).detach().cpu()),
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
        (model, f"Linked VP model  RMSE={metrics['projection_rmse']:.2e}", "viridis", extent, "R", "v_los", 0.0, density_vmax, "auto"),
        (residual, "True - Model", "coolwarm", extent, "R", "v_los", -residual_emax, residual_emax, "auto"),
        (spatial_target, "True projected density", "viridis", spatial_extent, "x", "y", 0.0, spatial_density_vmax, "equal"),
        (spatial_model, f"Density model  RMSE={metrics['spatial_true_model_rmse']:.2e}", "viridis", spatial_extent, "x", "y", 0.0, spatial_density_vmax, "equal"),
        (spatial_data_minus_model, "Validation data - model", "coolwarm", spatial_extent, "x", "y", -spatial_residual_emax, spatial_residual_emax, "equal"),
    ]
    for ax, (img, title, cmap, panel_extent, xlabel, ylabel, vmin, vmax, aspect) in zip(axes[:2].reshape(-1), image_panels, strict=True):
        im = ax.imshow(img, cmap=cmap, extent=panel_extent, origin="lower", aspect=aspect, interpolation="bicubic", resample=True, rasterized=True, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, shrink=0.82)

    rr = psi["r"].detach().cpu().numpy()
    axes[2, 0].plot(rr, psi["psi_true"].detach().cpu().numpy(), color="black", lw=2.0, label="true")
    axes[2, 0].plot(rr, psi["psi_model"].detach().cpu().numpy(), color="tab:blue", lw=2.0, label="model")
    axes[2, 0].set_title("Relative potential psi(r)")
    axes[2, 0].set_xlabel("r")
    axes[2, 0].set_ylabel("psi")
    axes[2, 0].legend()
    axes[2, 1].axhline(0.0, color="black", lw=1.0)
    axes[2, 1].plot(rr, psi["psi_residual"].detach().cpu().numpy(), color="tab:red", lw=2.0)
    axes[2, 1].set_title(f"True - model  RMSE={metrics['psi_profile_rmse']:.2e}")
    axes[2, 1].set_xlabel("r")
    axes[2, 1].set_ylabel("Delta psi")
    axes[2, 2].axhline(0.0, color="black", lw=1.0)
    axes[2, 2].plot(rr, psi["poisson"].detach().cpu().numpy(), color="tab:purple", lw=2.0)
    axes[2, 2].set_title(f"Structural Poisson RMS={metrics['poisson_profile_rms']:.2e}")
    axes[2, 2].set_xlabel("r")
    axes[2, 2].set_ylabel("Delta psi + 4 pi rho")
    fig.suptitle(
        "Linked Plummer-kernel spherical VP diagnostics: "
        f"CBE={metrics['validation_cbe_rms']:.3e}, Poisson={metrics['validation_poisson_rms']:.3e}, "
        f"psi rel RMSE={metrics['psi_profile_relative_rmse']:.3e}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=230)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Linked Plummer-kernel spherical Vlasov-Poisson fit.")
    parser.add_argument("--potential-components", type=int, default=1)
    parser.add_argument("--potential-scale-min", type=float, default=0.05)
    parser.add_argument("--potential-scale-max", type=float, default=8.0)
    parser.add_argument("--exact-plummer-pair-init", action="store_true")
    parser.add_argument("--freeze-pair", action="store_true")
    parser.add_argument("--conditional-model", choices=["quadrature", "analytic-gaussian", "analytic-student-t"], default="analytic-gaussian")
    parser.add_argument("--velocity-model", choices=["p-model", "t-model"], default="t-model")
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--analytic-basis-dim", type=int, default=1)
    parser.add_argument("--analytic-radius-scale", type=float, default=1.0)
    parser.add_argument("--analytic-precision-min", type=float, default=0.05)
    parser.add_argument("--analytic-precision-max", type=float, default=8.0)
    parser.add_argument("--analytic-student-nu", type=float, default=8.0)
    parser.add_argument("--train", type=int, default=10000)
    parser.add_argument("--val", type=int, default=10000)
    parser.add_argument("--sample-rmax", type=float, default=40.0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument("--component-scale", type=float, default=0.7)
    parser.add_argument("--initialization", choices=["sample-moments", "random-samples"], default="sample-moments")
    parser.add_argument("--init-kmeans-iters", type=int, default=8)
    parser.add_argument("--init-covariance-scale", type=float, default=1.0)
    parser.add_argument("--init-covariance-floor", type=float, default=1.0e-4)
    parser.add_argument("--init-covariance-abs-floor", type=float, default=1.0e-6)
    parser.add_argument("--student-nu", type=float, default=8.0)
    parser.add_argument("--nu-floor", type=float, default=1.0e-3)
    parser.add_argument("--conditional-vmax", type=float, default=2.0)
    parser.add_argument("--conditional-quadrature", type=int, default=13)
    parser.add_argument("--conditional-r-grid", type=int, default=192)
    parser.add_argument("--conditional-r-max", type=float, default=40.0)
    parser.add_argument("--conditional-norm-floor", type=float, default=1.0e-14)
    parser.add_argument("--vt-floor", type=float, default=1.0e-10)
    parser.add_argument("--nll-shift", type=float, default=16.0)
    parser.add_argument("--nll-floor", type=float, default=1.0e-300)
    parser.add_argument("--cbe-weight", type=float, default=1.0)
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
    parser.add_argument("--projection-norm-mode", choices=["tabulated", "local"], default="tabulated")
    parser.add_argument("--psi-rmax", type=float, default=8.0)
    parser.add_argument("--psi-bins", type=int, default=240)
    parser.add_argument("--predict-chunk", type=int, default=8192)
    parser.add_argument("--diagnostic-samples", type=int, default=1024)
    parser.add_argument("--norm-audit-quadrature", type=int, default=0)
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
    history = fit_model(model, z_train, args)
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
            "linked_pair": "rho and psi are tied Plummer-kernel mixtures, so Delta psi + 4*pi*rho is structural",
            "conditional_velocity": (
                "analytic-gaussian and analytic-student-t use exactly normalized tangent-isotropic 3D velocity kernels; "
                "quadrature uses tabulated normalization over velocity at fixed radius"
            ),
            "cbe": "CBE residual uses log-DF form C/f.",
        },
    }
    summary_path = Path(args.summary).resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print("\nLinked Plummer-kernel spherical VP diagnostic")
    print("---------------------------------------------")
    print(
        f"pair_components={args.potential_components}  conditional={args.conditional_model}/{args.segments}  "
        f"rho_rel={metrics['density_relative_rmse']:.4e}  psi_rel={metrics['potential_relative_rmse']:.4e}  "
        f"val_nll={metrics['validation_nll']:.4e}  val_cbe={metrics['validation_cbe_rms']:.4e}  "
        f"val_poisson={metrics['validation_poisson_rms']:.4e}"
    )
    if "norm_audit_ratio_max" in metrics:
        print(
            f"norm_audit(q{metrics['norm_audit_quadrature']}) "
            f"median={metrics['norm_audit_ratio_median']:.3e}  "
            f"p99={metrics['norm_audit_ratio_p99']:.3e}  "
            f"max={metrics['norm_audit_ratio_max']:.3e}"
        )
    elif metrics.get("norm_audit_exact", False):
        print("norm_audit=analytic")
    if not args.no_plot:
        print(
            f"proj_rel_rmse={metrics['projection_relative_rmse']:.4e}  "
            f"proj_model_mass={metrics['projection_model_mass']:.4e}  "
            f"spatial_rel_rmse={metrics['spatial_true_model_relative_rmse']:.4e}  "
            f"psi_profile_rel_rmse={metrics['psi_profile_relative_rmse']:.4e}"
        )
        print(f"Saved figure to {Path(args.output).resolve()}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
