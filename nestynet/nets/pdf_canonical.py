# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math

import torch


class PDFCanonicalMixin:
    """Greedy canonical initializer for normalized one-output PDF mixtures."""

    def _canonical_pdf_component_from_moments(self, mu, cov, **kwargs):
        raise NotImplementedError

    def _canonical_pdf_evaluate_components(self, x, segments):
        raise NotImplementedError

    def _canonical_pdf_set_segment(self, seg_idx, component, *, refresh=True, update_seed=False):
        raise NotImplementedError

    def _canonical_pdf_default_nu(self):
        return None

    def _canonical_pdf_sample_weight(self, sample_weight, sigma, B, *, device, dtype):
        if sample_weight is None:
            w = torch.ones(B, 1, device=device, dtype=dtype)
        else:
            w = torch.as_tensor(sample_weight, device=device, dtype=dtype)
            if w.ndim == 0:
                w = w.expand(B, 1)
            elif w.ndim == 1:
                w = w.reshape(B, 1)
            else:
                w = w.reshape(B, -1).mean(dim=1, keepdim=True)
            w = w.clamp_min(0.0)
        if sigma is not None:
            w = w / sigma.square()
        return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

    def _canonical_pdf_objective(self, y, pred, weight):
        residual = y - pred
        val = (weight * residual.square()).sum()
        return float(torch.nan_to_num(val, nan=0.0, posinf=math.inf, neginf=math.inf).item())

    def _canonical_pdf_weighted_moments(
        self,
        x,
        mass_weight,
        *,
        covariance_floor=1.0e-6,
        covariance_abs_floor=1.0e-12,
    ):
        dev, dt = x.device, x.dtype
        w = torch.as_tensor(mass_weight, device=dev, dtype=dt).reshape(-1).clamp_min(0.0)
        total = w.sum()
        if (not torch.isfinite(total)) or float(total.item()) <= torch.finfo(dt).eps:
            w = torch.ones(x.shape[0], device=dev, dtype=dt)
            total = w.sum()
        mu = (w[:, None] * x).sum(dim=0) / total
        xc = x - mu.reshape(1, -1)
        cov = torch.einsum("b,bi,bj->ij", w, xc, xc) / total
        cov = 0.5 * (cov + cov.T)
        trace = torch.trace(cov).clamp_min(torch.as_tensor(covariance_abs_floor, device=dev, dtype=dt))
        floor = float(covariance_floor) * trace / float(x.shape[1])
        floor = floor + torch.as_tensor(covariance_abs_floor, device=dev, dtype=dt)
        cov = cov + floor * torch.eye(x.shape[1], dtype=dt, device=dev)
        return mu, cov, total

    def _canonical_pdf_weighted_quantile(self, values, weights, q):
        v = values.reshape(-1)
        w = weights.reshape(-1).clamp_min(0.0).to(v)
        finite = torch.isfinite(v) & torch.isfinite(w) & (w > 0.0)
        if not bool(finite.any()):
            return torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).median()
        v = v[finite]
        w = w[finite]
        order = torch.argsort(v)
        v = v.index_select(0, order)
        w = w.index_select(0, order)
        cdf = torch.cumsum(w, dim=0)
        cutoff = torch.clamp(torch.as_tensor(float(q), dtype=v.dtype, device=v.device), 0.0, 1.0) * cdf[-1]
        idx = torch.searchsorted(cdf, cutoff).clamp(max=v.numel() - 1)
        return v[idx]

    def _canonical_pdf_alpha_vector(self):
        a_list, _, _, _ = self.get_parameters()
        logits = torch.stack([a.view(-1) for a in a_list], dim=-1)
        if logits.size(0) != 1:
            raise ValueError("PDF canonical initialization currently supports Nout_size == 1 only")
        return torch.softmax(logits, dim=-1)[0]

    def _canonical_pdf_set_alpha_from_active(self, active, active_alpha, *, alpha_floor=1.0e-12, refresh=True):
        dev, dt = self._infer_param_device_dtype()
        floor = torch.as_tensor(float(alpha_floor), device=dev, dtype=dt)
        if float(floor.item()) <= 0.0:
            raise ValueError("alpha_floor must be positive")
        if float(floor.item()) * max(0, self.num_segments - 1) >= 1.0:
            raise ValueError("alpha_floor is too large for the number of segments")

        alpha = torch.full((self.num_segments,), float(floor.item()), dtype=dt, device=dev)
        active = [int(s) for s in active]
        if active:
            aa = torch.as_tensor(active_alpha, device=dev, dtype=dt).reshape(-1).clamp_min(0.0)
            if aa.numel() != len(active):
                raise ValueError("active_alpha length does not match active segments")
            total = aa.sum()
            if (not torch.isfinite(total)) or float(total.item()) <= torch.finfo(dt).eps:
                aa = torch.full((len(active),), 1.0 / len(active), dtype=dt, device=dev)
            else:
                aa = aa / total
            inactive_count = self.num_segments - len(active)
            active_mass = 1.0 - float(floor.item()) * inactive_count
            alpha[torch.as_tensor(active, device=dev, dtype=torch.long)] = aa * active_mass
        else:
            alpha.fill_(1.0 / float(self.num_segments))

        alpha = alpha / alpha.sum()
        logits = torch.log(alpha.clamp_min(floor))
        logits = logits - logits.mean()
        for s in range(self.num_segments):
            self.set_segment_parameters(s, a=logits[s : s + 1], refresh=False, update_seed=False)
        if refresh:
            self.commit_fixed_parameters_to_fit_()
        return alpha

    def _canonical_pdf_simplex_weight_refit(self, G, y, weight, *, ridge=1.0e-10):
        dev, dt = G.device, G.dtype
        yv = y.reshape(-1).to(device=dev, dtype=dt)
        w = weight.reshape(-1).to(device=dev, dtype=dt).clamp_min(0.0)
        G = torch.nan_to_num(G.to(device=dev, dtype=dt), nan=0.0, posinf=0.0, neginf=0.0)
        n = int(G.shape[1])
        if n == 0:
            return torch.empty(0, dtype=dt, device=dev)
        if n == 1:
            return torch.ones(1, dtype=dt, device=dev)

        active = torch.ones(n, dtype=torch.bool, device=dev)
        eye_full = torch.eye(n, dtype=dt, device=dev)
        alpha = torch.full((n,), 1.0 / n, dtype=dt, device=dev)
        for _ in range(n):
            idx = torch.nonzero(active, as_tuple=False).flatten()
            if int(idx.numel()) == 1:
                alpha.zero_()
                alpha[idx[0]] = 1.0
                return alpha
            Ga = G.index_select(1, idx)
            H = Ga.T @ (w[:, None] * Ga) + float(ridge) * eye_full[: idx.numel(), : idx.numel()]
            c = Ga.T @ (w * yv)
            ones = torch.ones(idx.numel(), 1, dtype=dt, device=dev)
            kkt = torch.cat(
                (
                    torch.cat((H, ones), dim=1),
                    torch.cat((ones.T, torch.zeros(1, 1, dtype=dt, device=dev)), dim=1),
                ),
                dim=0,
            )
            rhs = torch.cat((c, torch.ones(1, dtype=dt, device=dev)), dim=0)
            try:
                sol = torch.linalg.solve(kkt, rhs)[: idx.numel()]
            except RuntimeError:
                jitter = max(float(ridge), 1.0e-8)
                H = H + jitter * torch.eye(idx.numel(), dtype=dt, device=dev)
                kkt[: idx.numel(), : idx.numel()] = H
                sol = torch.linalg.solve(kkt, rhs)[: idx.numel()]

            if bool(torch.all(sol >= -1.0e-12)):
                alpha.zero_()
                alpha.index_copy_(0, idx, sol.clamp_min(0.0))
                total = alpha.sum()
                if float(total.item()) <= torch.finfo(dt).eps:
                    alpha.index_fill_(0, idx, 1.0 / idx.numel())
                else:
                    alpha = alpha / total
                return alpha

            worst = idx[torch.argmin(sol)]
            active[worst] = False

        alpha = alpha.clamp_min(0.0)
        return alpha / alpha.sum().clamp_min(torch.finfo(dt).eps)

    def _canonical_pdf_condition_number(self, cov):
        try:
            vals = torch.linalg.eigvalsh(cov)
            vals = vals.clamp_min(torch.finfo(cov.dtype).eps)
            return float((vals[-1] / vals[0]).detach().cpu())
        except RuntimeError:
            return math.inf

    def _canonical_pdf_prepare_dormant(
        self,
        x,
        y,
        weight,
        *,
        covariance_floor=1.0e-6,
        covariance_abs_floor=1.0e-12,
        dormant_covariance_scale=4.0,
        default_nu=None,
        update_seed=False,
    ):
        mass_weight = y.clamp_min(0.0) * weight
        mu, cov, _ = self._canonical_pdf_weighted_moments(
            x,
            mass_weight,
            covariance_floor=covariance_floor,
            covariance_abs_floor=covariance_abs_floor,
        )
        dormant_cov = cov * float(dormant_covariance_scale) ** 2
        component = self._canonical_pdf_component_from_moments(
            mu,
            dormant_cov,
            X=x,
            moment_weight=mass_weight,
            bump_quantile=None,
            default_nu=default_nu,
        )
        for s in range(self.num_segments):
            self._canonical_pdf_set_segment(s, component, refresh=False, update_seed=update_seed)
        self._canonical_pdf_set_alpha_from_active([], [], refresh=False)
        self.commit_fixed_parameters_to_fit_()

    @torch.no_grad()
    def canonical_init_pdf_greedy(
        self,
        x,
        y,
        y_sigma=None,
        *,
        sample_weight=None,
        segments=None,
        alpha_floor=1.0e-12,
        ridge=1.0e-10,
        covariance_floor=1.0e-6,
        covariance_abs_floor=1.0e-12,
        dormant_covariance_scale=4.0,
        refit_weights=True,
        bump_quantile=0.90,
        default_nu=None,
        update_seed=False,
        collect_metrics=False,
    ):
        """Initialise a normalized PDF mixture by residual-moment components."""
        if self.Nout_size != 1:
            raise ValueError("canonical_init_pdf_greedy currently supports one-output PDF models only")

        dev, dt = self._infer_param_device_dtype()
        X = torch.as_tensor(x, device=dev, dtype=dt).reshape(-1, self.Nx_size)
        Y = torch.as_tensor(y, device=dev, dtype=dt)
        if Y.ndim == 1:
            Y = Y.unsqueeze(1)
        Y = Y.reshape(-1, 1)
        if X.shape[0] != Y.shape[0]:
            raise ValueError("x and y must have the same batch dimension")

        sigma = self._canonical_normalize_sigma(y_sigma, Y.shape[0], 1, device=dev, dtype=dt)
        weight = self._canonical_pdf_sample_weight(sample_weight, sigma, Y.shape[0], device=dev, dtype=dt)
        seg_t = self._normalize_segments(segments, device=dev)
        seg_list = torch.unique(seg_t.clamp(0, self.num_segments - 1)).tolist()
        seg_list = sorted(int(s) for s in seg_list)
        if not seg_list:
            raise ValueError("segments must be non-empty")

        if default_nu is None:
            default_nu = self._canonical_pdf_default_nu()

        self._canonical_pdf_prepare_dormant(
            X,
            Y,
            weight,
            covariance_floor=covariance_floor,
            covariance_abs_floor=covariance_abs_floor,
            dormant_covariance_scale=dormant_covariance_scale,
            default_nu=default_nu,
            update_seed=update_seed,
        )

        objective_pre = self._canonical_pdf_objective(Y, self.forward(X), weight)
        active = []
        rows = []

        for s in seg_list:
            pred_before = self.forward(X)
            objective_before = self._canonical_pdf_objective(Y, pred_before, weight)
            residual_positive = (Y - pred_before).clamp_min(0.0)
            if not active:
                residual_positive = Y.clamp_min(0.0)
            moment_weight = residual_positive * weight
            if float(moment_weight.sum().item()) <= torch.finfo(dt).eps:
                moment_weight = Y.clamp_min(0.0) * weight

            mu, cov, positive_mass = self._canonical_pdf_weighted_moments(
                X,
                moment_weight,
                covariance_floor=covariance_floor,
                covariance_abs_floor=covariance_abs_floor,
            )
            component = self._canonical_pdf_component_from_moments(
                mu,
                cov,
                X=X,
                moment_weight=moment_weight,
                bump_quantile=bump_quantile,
                default_nu=default_nu,
            )
            self._canonical_pdf_set_segment(s, component, refresh=True, update_seed=update_seed)
            g = self._canonical_pdf_evaluate_components(X, [s])[:, :1]

            if not active:
                active = [s]
                active_alpha = torch.ones(1, dtype=dt, device=dev)
                eta = torch.ones((), dtype=dt, device=dev)
            else:
                h = g - pred_before
                numerator = (weight * (Y - pred_before) * h).sum()
                denominator = (weight * h.square()).sum() + float(ridge)
                eta = (numerator / denominator).clamp(0.0, 1.0)
                old_alpha = self._canonical_pdf_alpha_vector().index_select(
                    0, torch.as_tensor(active, dtype=torch.long, device=dev)
                )
                old_alpha = old_alpha / old_alpha.sum().clamp_min(torch.finfo(dt).eps)
                active = [*active, s]
                active_alpha = torch.cat(((1.0 - eta) * old_alpha, eta.reshape(1)))

            if refit_weights:
                G_active = self._canonical_pdf_evaluate_components(X, active)
                active_alpha = self._canonical_pdf_simplex_weight_refit(G_active, Y, weight, ridge=ridge)

            self._canonical_pdf_set_alpha_from_active(
                active,
                active_alpha,
                alpha_floor=alpha_floor,
                refresh=True,
            )
            pred_after = self.forward(X)
            objective_after = self._canonical_pdf_objective(Y, pred_after, weight)

            if collect_metrics:
                alpha_now = self._canonical_pdf_alpha_vector()
                rows.append(
                    {
                        "segment": int(s),
                        "objective_before": objective_before,
                        "objective_after": objective_after,
                        "delta_s": float(objective_before - objective_after),
                        "eta": float(eta.detach().cpu()),
                        "alpha_s": float(alpha_now[s].detach().cpu()),
                        "residual_positive_mass": float(positive_mass.detach().cpu()),
                        "covariance_condition": self._canonical_pdf_condition_number(cov),
                    }
                )

        objective_post = self._canonical_pdf_objective(Y, self.forward(X), weight)
        info = {
            "segments_requested": [int(s) for s in seg_list],
            "segments_active": [int(s) for s in active],
            "refit_weights": bool(refit_weights),
            "weighted": bool(sample_weight is not None or y_sigma is not None),
            "objective_pre": objective_pre,
            "objective_post": objective_post,
            "delta_total": float(objective_pre - objective_post),
        }
        if collect_metrics:
            info["segments"] = rows
        return {"_canonical_pdf_metrics": info}
