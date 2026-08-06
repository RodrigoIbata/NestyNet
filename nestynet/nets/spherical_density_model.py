# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math

import torch
import torch.nn.functional as F

from .base import Segmented_Base_Model
from .builder import register
from .pdf_canonical import PDFCanonicalMixin
from .radial_mixture_base import FlatTopBumpRadialKernel
from .spherical_df_model import _softplus_inverse


@register
class Spherical_Density_Model(PDFCanonicalMixin, Segmented_Base_Model):
    """Spherical 3D PDF mixture over Cartesian ``(x, y, z)``.

    This is the density-only analogue of ``Spherical_DF_Model``.  Each segment
    is centred at the origin and rotationally invariant by construction:

        q_s = exp(2u_s) (x^2 + y^2 + z^2).

    The kernel can be ``"gaussian"``, ``"student-t"`` or ``"bump"``.  Mixture
    weights are softmax-normalized, so the model is positive and integrates to
    one structurally.
    """

    _flag_overrides = dict(K_Hermitian=False)

    def __init__(
        self,
        Nout_size,
        Nx_size,
        num_segments,
        model_scale,
        dtype,
        device,
        seg_width=None,
        a_piece_decay_factor=0.01,
        kernel="gaussian",
        nu_floor=1.0e-3,
        student_nu=8.0,
        inner_radius=0.0,
        outer_radius=1.0,
        quadrature_nodes=4097,
    ):
        self.spherical_kernel = self._normalize_kernel_name(kernel)
        super().__init__(
            Nout_size,
            Nx_size,
            num_segments,
            model_scale,
            dtype,
            device,
            seg_width=seg_width,
            a_piece_decay_factor=a_piece_decay_factor,
        )
        if Nout_size != 1:
            raise ValueError("Spherical_Density_Model supports Nout_size == 1 only")
        if Nx_size != 3:
            raise ValueError("Spherical_Density_Model expects Nx_size == 3 with input (x,y,z)")

        self.nu_floor = torch.as_tensor(float(nu_floor), dtype=self.dtype, device=self.device)
        if self.spherical_kernel == "student-t":
            if float(student_nu) <= float(self.nu_floor):
                raise ValueError("student_nu must be larger than nu_floor")
            c0 = _softplus_inverse(
                torch.as_tensor(float(student_nu), dtype=self.dtype, device=self.device) - self.nu_floor
            )
            for c in self.c_pieces_fixed:
                c.fill_(c0)

        self.bump_kernel = None
        if self.spherical_kernel == "bump":
            self.bump_kernel = FlatTopBumpRadialKernel(
                inner_radius=inner_radius,
                outer_radius=outer_radius,
                quadrature_nodes=quadrature_nodes,
            )

        if self.num_segments > 1:
            grid = torch.linspace(-1.0, 1.0, self.num_segments, dtype=self.dtype, device=self.device)
        else:
            grid = torch.zeros(1, dtype=self.dtype, device=self.device)
        for s in range(self.num_segments):
            self.K_pieces_fixed[s].fill_(0.75 * grid[s])
            self.a_pieces_fixed[s].zero_()

        self.commit_fixed_parameters_to_fit_()

    @staticmethod
    def _normalize_kernel_name(kernel):
        name = str(kernel).strip().lower().replace("_", "-")
        aliases = {
            "p": "gaussian",
            "p-model": "gaussian",
            "pmodel": "gaussian",
            "gauss": "gaussian",
            "gaussian": "gaussian",
            "t": "student-t",
            "t-model": "student-t",
            "tmodel": "student-t",
            "student": "student-t",
            "student-t": "student-t",
            "studentt": "student-t",
            "ellipsoidalbump": "bump",
            "ellipsoidalbump-model": "bump",
            "ellipsoidal-bump": "bump",
            "ellipsoidal-bump-model": "bump",
            "bump": "bump",
        }
        if name not in aliases:
            raise ValueError("kernel must be one of 'gaussian', 'student-t' or 'bump'")
        return aliases[name]

    def _custom_segment_parameter_sizes(self, Nout_size, Nx_size, seg_width):
        if Nout_size != 1:
            raise ValueError("Spherical_Density_Model supports Nout_size == 1 only")
        if Nx_size != 3:
            raise ValueError("Spherical_Density_Model expects Nx_size == 3")
        return {
            "a_size": 1,
            "b_size": 0,
            "c_size": 1 if self.spherical_kernel == "student-t" else 0,
            "K_size": 1,
        }

    def _parse_data(self, data):
        if not isinstance(data, (tuple, list)):
            raise TypeError("data must be a tuple/list")
        if len(data) == 2:
            x, y = data
            y_sigma = None
        elif len(data) >= 3:
            x, y, y_sigma = data[0], data[1], data[2]
        else:
            raise ValueError("data must be (x,y) or (x,y,y_sigma)")
        return x, y, y_sigma

    def _gather_params(self, segments):
        seg_t = self._normalize_segments(segments, device=self.device)
        a_list, _, c_list, K_list = self.get_parameters()

        logits_all = torch.stack([a.reshape(-1) for a in a_list], dim=-1)
        alpha_all = torch.softmax(logits_all, dim=-1).squeeze(0)
        alpha = alpha_all.index_select(0, seg_t).contiguous()

        K_all = torch.stack([k.reshape(-1) for k in K_list], dim=0)
        u = K_all.index_select(0, seg_t).squeeze(-1).contiguous()
        p = torch.exp(u)
        lam = p.square()
        logdet = 3.0 * u

        nu = None
        dnudc = None
        if self.spherical_kernel == "student-t":
            c_all = torch.stack([c.reshape(-1) for c in c_list], dim=0)
            c_sel = c_all.index_select(0, seg_t).squeeze(-1)
            nu = (self.nu_floor + F.softplus(c_sel)).contiguous()
            dnudc = torch.sigmoid(c_sel).contiguous()

        return {
            "segments": seg_t,
            "alpha": alpha,
            "u": u,
            "p": p.contiguous(),
            "lam": lam.contiguous(),
            "logdet": logdet.contiguous(),
            "nu": nu,
            "dnudc": dnudc,
        }

    def _kernel_value_d1_d2(self, t, params):
        dtype, device = t.dtype, t.device
        if self.spherical_kernel == "gaussian":
            eta = torch.exp(-0.5 * t)
            return (
                torch.as_tensor((2.0 * math.pi) ** -1.5, dtype=dtype, device=device),
                eta,
                -0.5 * eta,
                0.25 * eta,
                None,
            )
        if self.spherical_kernel == "bump":
            eta, eta1, eta2 = self.bump_kernel.value_d1_d2(t)
            return self.bump_kernel.normalisation_constant(3, dtype, device), eta, eta1, eta2, None

        nu = params["nu"]
        beta = 0.5 * (nu + 3.0)
        log_q = torch.log1p(t / nu.view(1, -1))
        eta = torch.exp(-beta.view(1, -1) * log_q)
        eta1 = -(beta.view(1, -1) / (nu.view(1, -1) + t)) * eta
        eta2 = (
            beta.view(1, -1)
            * (beta.view(1, -1) + 1.0)
            / (nu.view(1, -1) + t).square()
            * eta
        )
        log_c = (
            torch.lgamma(beta)
            - torch.lgamma(0.5 * nu)
            - 1.5 * (torch.log(nu) + math.log(math.pi))
        )
        dlog_c = 0.5 * (torch.special.digamma(beta) - torch.special.digamma(0.5 * nu)) - 1.5 / nu
        dlog_eta = -0.5 * log_q + beta.view(1, -1) * t / (nu.view(1, -1) * (nu.view(1, -1) + t))
        return torch.exp(log_c), eta, eta1, eta2, dlog_c.view(1, -1) + dlog_eta

    def _kernel_eta3(self, cache):
        if self.spherical_kernel == "bump":
            raise NotImplementedError("Spherical_Density_Model Laplacian parameter Jacobian is not implemented for bump kernels")
        if self.spherical_kernel == "gaussian":
            return -0.125 * cache["eta"]

        nu = cache["nu"]
        beta = 0.5 * (nu + 3.0)
        return (
            -beta.view(1, -1)
            * (beta.view(1, -1) + 1.0)
            * (beta.view(1, -1) + 2.0)
            / (nu.view(1, -1) + cache["t"]).pow(3)
            * cache["eta"]
        )

    def _student_laplacian_dnu_terms(self, cache):
        nu = cache["nu"]
        beta = 0.5 * (nu + 3.0)
        t = cache["t"]
        log_q = torch.log1p(t / nu.view(1, -1))
        dlog_eta = -0.5 * log_q + beta.view(1, -1) * t / (nu.view(1, -1) * (nu.view(1, -1) + t))
        dlog_normal = 0.5 * (torch.special.digamma(beta) - torch.special.digamma(0.5 * nu)) - 1.5 / nu
        dlog_eta1 = 0.5 / beta.view(1, -1) - 1.0 / (nu.view(1, -1) + t) + dlog_eta
        dlog_eta2 = (
            0.5 / beta.view(1, -1)
            + 0.5 / (beta.view(1, -1) + 1.0)
            - 2.0 / (nu.view(1, -1) + t)
            + dlog_eta
        )
        deta1_dnu = cache["eta1"] * dlog_eta1
        deta2_dnu = cache["eta2"] * dlog_eta2
        return dlog_normal.view(1, -1), deta1_dnu, deta2_dnu

    def _evaluate_components(self, x, segments):
        x = x.reshape(-1, 3)
        params = self._gather_params(segments)
        r2 = (x * x).sum(dim=-1)

        lam = params["lam"]
        t = lam.view(1, -1) * r2.view(-1, 1)
        normal_c, eta, eta1, eta2, dlog_dnu = self._kernel_value_d1_d2(t, params)
        normal = torch.exp(params["logdet"]) * normal_c
        G = normal.view(1, -1) * eta
        f = torch.einsum("s,bs->b", params["alpha"], G).unsqueeze(-1).contiguous()

        dt_du = 2.0 * lam.view(1, -1) * r2.view(-1, 1)
        dG_dK = (normal.view(1, -1) * (3.0 * eta + eta1 * dt_du)).unsqueeze(-1)

        dG_dc = None
        if self.spherical_kernel == "student-t":
            dG_dc = G * dlog_dnu * params["dnudc"].view(1, -1)

        eye3 = torch.eye(3, dtype=x.dtype, device=x.device)
        omega = lam.view(-1, 1, 1) * eye3.view(1, 3, 3)
        grad_t = 2.0 * torch.einsum("sij,bj->bsi", omega, x)

        return {
            "SegmentedModel": True,
            "Nx": 3,
            "S": int(params["segments"].numel()),
            "O": 1,
            "Pseg": self.Psm,
            "x": x.contiguous(),
            "r2": r2.contiguous(),
            "alpha": params["alpha"],
            "u": params["u"],
            "p": params["p"],
            "lam": lam,
            "nu": params["nu"],
            "dnudc": params["dnudc"],
            "t": t.contiguous(),
            "normal": normal.contiguous(),
            "eta": eta.contiguous(),
            "eta1": eta1.contiguous(),
            "eta2": eta2.contiguous(),
            "G": G.contiguous(),
            "dG_dK_unweighted": dG_dK.contiguous(),
            "dG_dc_unweighted": None if dG_dc is None else dG_dc.contiguous(),
            "omega": omega.contiguous(),
            "grad_t": grad_t.contiguous(),
            "f": f,
        }

    def build_cache(self, data, segments):
        x, y, y_sigma = self._parse_data(data)
        cache = self._evaluate_components(x, segments)
        cache["y"] = y.contiguous()
        B = x.shape[0]
        if y_sigma is not None:
            sig = torch.as_tensor(y_sigma, device=x.device, dtype=x.dtype)
            if sig.ndim == 0:
                sig = sig.expand(B, 1)
            elif sig.ndim == 1:
                sig = sig.unsqueeze(-1)
            elif sig.ndim >= 3:
                sig = torch.sqrt((sig * sig).mean(dim=tuple(range(2, sig.ndim))))
            eps = torch.finfo(sig.dtype).eps
            sig = sig.clamp_min(eps)
            cache["target_sigma"] = sig.contiguous()
            cache["sample_weights"] = (1.0 / (sig * sig)).contiguous()
        return cache

    def forward(self, x):
        segments = torch.arange(self.num_segments, device=x.device, dtype=torch.long)
        return self._evaluate_components(x, segments)["f"]

    def grad(self, x):
        with torch.no_grad():
            cache = self._evaluate_components(x, torch.arange(self.num_segments, device=x.device, dtype=torch.long))
            coeff = cache["alpha"].view(1, -1) * cache["normal"].view(1, -1) * cache["eta1"]
            grad = torch.einsum("bs,bsi->bi", coeff, cache["grad_t"])
            return grad.unsqueeze(1).contiguous()

    def grad_grad(self, x):
        with torch.no_grad():
            cache = self._evaluate_components(x, torch.arange(self.num_segments, device=x.device, dtype=torch.long))
            coeff2 = cache["alpha"].view(1, -1) * cache["normal"].view(1, -1) * cache["eta2"]
            coeff1 = cache["alpha"].view(1, -1) * cache["normal"].view(1, -1) * cache["eta1"]
            outer = torch.einsum("bsi,bsj->bsij", cache["grad_t"], cache["grad_t"])
            H = torch.einsum("bs,bsij->bij", coeff2, outer) + 2.0 * torch.einsum("bs,sij->bij", coeff1, cache["omega"])
            return H.unsqueeze(1).contiguous()

    def _laplacian_components_from_cache(self, cache):
        lam = cache["lam"].view(1, -1)
        t = cache["t"]
        return cache["normal"].view(1, -1) * lam * (4.0 * t * cache["eta2"] + 6.0 * cache["eta1"])

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        comp = self._laplacian_components_from_cache(cache)
        trace = torch.einsum("s,bs->b", cache["alpha"], comp).unsqueeze(-1).contiguous()
        return trace[:, 0] if out_dim is not None else trace

    def grad_grad_trace_analytic_jacobian_from_cache(self, cache, out_dim=None):
        if self.spherical_kernel == "bump":
            raise NotImplementedError("Spherical_Density_Model Laplacian parameter Jacobian is not implemented for bump kernels")
        alpha = cache["alpha"]
        comp = self._laplacian_components_from_cache(cache)
        trace = torch.einsum("s,bs->b", alpha, comp)
        B, S = comp.shape

        d_a = alpha.view(1, S) * (comp - trace.view(B, 1))
        blocks = [d_a.unsqueeze(1).unsqueeze(2)]

        if self.spherical_kernel == "student-t":
            lam = cache["lam"].view(1, -1)
            t = cache["t"]
            A = 4.0 * t * cache["eta2"] + 6.0 * cache["eta1"]
            dlog_normal, deta1_dnu, deta2_dnu = self._student_laplacian_dnu_terms(cache)
            dA_dnu = 4.0 * t * deta2_dnu + 6.0 * deta1_dnu
            d_comp_dnu = cache["normal"].view(1, -1) * lam * (dlog_normal * A + dA_dnu)
            d_c = alpha.view(1, S) * d_comp_dnu * cache["dnudc"].view(1, -1)
            blocks.append(d_c.unsqueeze(1).unsqueeze(2))

        eta3 = self._kernel_eta3(cache)
        A = 4.0 * cache["t"] * cache["eta2"] + 6.0 * cache["eta1"]
        dA_dt = 10.0 * cache["eta2"] + 4.0 * cache["t"] * eta3
        d_comp_du = cache["normal"].view(1, -1) * cache["lam"].view(1, -1) * (5.0 * A + 2.0 * cache["t"] * dA_dt)
        d_k = alpha.view(1, S, 1) * d_comp_du.unsqueeze(-1)
        blocks.append(d_k.permute(0, 2, 1).unsqueeze(1))

        block = torch.cat(blocks, dim=2)
        J = block.permute(0, 1, 3, 2).contiguous().view(B, 1, S * self.Psm)
        return J[:, 0] if out_dim is not None else J

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        J = self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=None)
        v_flat = torch.as_tensor(v, device=J.device, dtype=J.dtype).reshape(-1)
        if v_flat.numel() != J.shape[-1]:
            raise ValueError(f"v has wrong length: expected {J.shape[-1]}, got {v_flat.numel()}")
        out = torch.einsum("bop,p->bo", J, v_flat)
        return out[:, 0] if out_dim is not None else out

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, a, out_dim=None):
        J = self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=None)
        B = J.shape[0]
        a_flat = torch.as_tensor(a, device=J.device, dtype=J.dtype).reshape(B, -1)[:, :1]
        out = torch.einsum("bo,bop->op", a_flat, J)
        return out[0] if out_dim is not None else out

    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        alpha = cache["alpha"]
        G = cache["G"]
        f = cache["f"][:, 0]
        B, S = G.shape

        d_a = alpha.view(1, S) * (G - f.view(B, 1))
        blocks = [d_a.unsqueeze(1).unsqueeze(2)]

        if self.spherical_kernel == "student-t":
            d_c = alpha.view(1, S) * cache["dG_dc_unweighted"]
            blocks.append(d_c.unsqueeze(1).unsqueeze(2))

        d_k = alpha.view(1, S, 1) * cache["dG_dK_unweighted"]
        blocks.append(d_k.permute(0, 2, 1).unsqueeze(1))

        block = torch.cat(blocks, dim=2)
        J = block.permute(0, 1, 3, 2).contiguous().view(B, 1, S * self.Psm)
        return J[:, 0] if out_dim is not None else J

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        J = self.analytic_jacobian_from_cache(cache, out_dim=None)
        v_flat = torch.as_tensor(v, device=J.device, dtype=J.dtype).reshape(-1)
        if v_flat.numel() != J.shape[-1]:
            raise ValueError(f"v has wrong length: expected {J.shape[-1]}, got {v_flat.numel()}")
        out = torch.einsum("bop,p->bo", J, v_flat)
        return out[:, 0] if out_dim is not None else out

    def analytic_vjp_from_cache(self, cache, w, out_dim=None, **kwargs):
        J = self.analytic_jacobian_from_cache(cache, out_dim=None)
        B = J.shape[0]
        w_flat = torch.as_tensor(w, device=J.device, dtype=J.dtype).reshape(B, -1)[:, :1]
        out = torch.einsum("bo,bop->op", w_flat, J)
        return out[0] if out_dim is not None else out

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        J = self.analytic_jacobian_from_cache(cache, out_dim=None)
        sw = cache.get("sample_weights")
        if sw is None:
            H = torch.einsum("bop,boq->opq", J, J)
        else:
            w = torch.as_tensor(sw, device=J.device, dtype=J.dtype).reshape(J.shape[0], -1)[:, :1]
            H = torch.einsum("bo,bop,boq->opq", w, J, J)
        return H[0] if out_dim is not None else H

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        H = self.analytic_Hessian_from_cache(cache, out_dim=None)
        diag = torch.diagonal(H, dim1=-2, dim2=-1).contiguous()
        return diag[0] if out_dim is not None else diag

    def analytic_normal_equations_from_cache(self, cache, rhs, out_dim=None):
        J = self.analytic_jacobian_from_cache(cache, out_dim=None)
        B = J.shape[0]
        rhs_flat = torch.as_tensor(rhs, device=J.device, dtype=J.dtype).reshape(B, -1)[:, :1]
        JTrhs = torch.einsum("bo,bop->op", rhs_flat, J)
        sw = cache.get("sample_weights")
        if sw is None:
            H = torch.einsum("bop,boq->opq", J, J)
        else:
            w = torch.as_tensor(sw, device=J.device, dtype=J.dtype).reshape(B, -1)[:, :1]
            H = torch.einsum("bo,bop,boq->opq", w, J, J)
        diag = torch.diagonal(H, dim1=-2, dim2=-1).contiguous()
        return JTrhs.to(self.dtype), H.to(self.dtype), diag.to(self.dtype)

    def integrated_mass(self, segments=None):
        params = self._gather_params(
            torch.arange(self.num_segments, device=self.device, dtype=torch.long)
            if segments is None
            else segments
        )
        return params["alpha"].sum()

    def _canonical_pdf_default_nu(self):
        return 8.0

    def _canonical_pdf_evaluate_components(self, x, segments):
        return self._evaluate_components(x, segments)["G"]

    def _canonical_kernel_second_moment(self, default_nu=None):
        if self.spherical_kernel == "gaussian":
            return torch.ones((), dtype=self.dtype, device=self.device)
        if self.spherical_kernel == "bump":
            return self.bump_kernel.second_moment_per_coordinate(3, self.dtype, self.device)
        nu = torch.as_tensor(default_nu or self._canonical_pdf_default_nu(), dtype=self.dtype, device=self.device)
        if float(nu) <= 2.0:
            raise ValueError("Student-t spherical canonical moments require nu > 2")
        return nu / (nu - 2.0)

    def _canonical_pdf_component_from_moments(self, mu, cov, **kwargs):
        cov = 0.5 * (cov + cov.T)
        r_var = (torch.trace(cov[:3, :3]) / 3.0).clamp_min(torch.finfo(cov.dtype).eps)
        default_nu = kwargs.get("default_nu", None) or self._canonical_pdf_default_nu()
        moment = self._canonical_kernel_second_moment(default_nu=default_nu).to(cov)
        component = {"K": 0.5 * torch.log(moment / r_var).reshape(1)}
        if self.spherical_kernel == "student-t":
            floor = self.nu_floor.to(dtype=cov.dtype, device=cov.device)
            nu = torch.as_tensor(default_nu, dtype=cov.dtype, device=cov.device)
            component["c"] = torch.log(torch.expm1((nu - floor).clamp_min(torch.finfo(cov.dtype).eps))).reshape(1)
        return component

    def _canonical_pdf_set_segment(self, seg_idx, component, *, refresh=True, update_seed=False):
        kwargs = {"K": component["K"], "refresh": refresh, "update_seed": update_seed}
        if self.spherical_kernel == "student-t" and "c" in component:
            kwargs["c"] = component["c"]
        self.set_segment_parameters(int(seg_idx), **kwargs)

    def component_parameters(self, segments=None):
        params = self._gather_params(
            torch.arange(self.num_segments, device=self.device, dtype=torch.long)
            if segments is None
            else segments
        )
        return {
            "alpha": params["alpha"],
            "spatial_precision": params["lam"],
            "nu": params["nu"],
        }

    def to_p_model(self):
        if self.spherical_kernel != "gaussian":
            raise ValueError("to_p_model is only exact for kernel='gaussian'")
        from .nestynet import NestyNet_Model

        wrapper = NestyNet_Model(
            "P_Model",
            1,
            3,
            self.num_segments,
            self.model_scale,
            self.dtype,
            self.device,
        ).to(self.device).to(self.dtype)
        leaf = wrapper.base_model
        params = self._gather_params(torch.arange(self.num_segments, device=self.device, dtype=torch.long))
        a_list, _, _, _ = self.get_parameters()
        tri = torch.tril_indices(3, 3, 0, device=self.device)
        eye3 = torch.eye(3, dtype=self.dtype, device=self.device)
        for s in range(self.num_segments):
            omega = params["lam"][s] * eye3
            A = torch.linalg.cholesky(omega)
            leaf.set_segment_parameters(
                s,
                a=a_list[s],
                b=torch.zeros(3, dtype=self.dtype, device=self.device),
                K=A[tri[0], tri[1]].reshape(1, -1),
                refresh=False,
                update_seed=True,
            )
        leaf.commit_fixed_parameters_to_fit_()
        return wrapper
