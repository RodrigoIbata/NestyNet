# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from typing import Any, Iterable

import torch

from nestynet.adaptors.param_refresh import _refresh_NestyNet_params_many
from nestynet.optimizer.registry import OptimRegistry, iter_provider_graph, use_active_registry

Tensor = torch.Tensor

class ParamsMixin:
    # -------------------------------------------------------------------------
    # region Parameter mapping & model sync
    # -------------------------------------------------------------------------
    def _flat_params(self) -> Tensor:
        """Concatenate the optimizer's parameter tensors into a single flat vector."""
        return torch.cat([parameter.reshape(-1) for parameter in self.params])

    def parameter_vector(self) -> Tensor:
        """Return a detached copy of the optimizer-facing parameter vector."""
        return self._flat_params().detach().clone()

    def load_parameter_vector(
        self,
        values: torch.Tensor,
        *,
        reset_optimizer_state: bool = True,
    ) -> None:
        """Restore an optimizer-facing parameter vector and analytic model state.

        Unlike copying ``nn.Module.state_dict()``, this method also refreshes
        NestyNet's optimizer-order mappings and fixed analytic parameter pieces.
        When training will continue, the default reset forces the next LM step
        to rebuild its objective and trajectory state at the restored point.
        """
        current = self._flat_params()
        vector = torch.as_tensor(values, device=current.device, dtype=current.dtype).reshape(-1)
        if vector.numel() != current.numel():
            raise ValueError(
                f"Parameter vector has {vector.numel()} elements; expected {current.numel()}."
            )
        if not bool(torch.isfinite(vector).all()):
            raise ValueError("Parameter vector contains non-finite values.")
        vector = vector.detach().clone()
        self._copy_into_params(self.params, vector)
        self.state["theta"] = vector.clone()
        if reset_optimizer_state:
            self.soft_reset()
            self.state["init"] = True

    def _module_residual_count(self, rm: Any, *, cache_name: str = "_loss_metric_nres_cache") -> int | None:
        """Best-effort count of scalar residuals contributed by one ResidualsModule."""
        if rm is None:
            return None
        state = getattr(self, "state", None)
        cache = None
        if isinstance(state, dict):
            raw_cache = state.get(cache_name)
            if not isinstance(raw_cache, dict):
                raw_cache = {}
                state[cache_name] = raw_cache
            cache = raw_cache
            cached = cache.get(int(id(rm)), None)
            if cached is not None:
                try:
                    return int(cached)
                except Exception:
                    pass

        total = 0
        try:
            providers = list(getattr(rm, "providers", ()) or ())
            if not providers:
                return None
            for x, y, y_sigma in rm.prepared_batches(self.device, force_cache=True):
                batch = (x, y) if y_sigma is None else (x, y, y_sigma)
                for pr in providers:
                    cache_loc = pr.build_cache(batch)
                    data = None if (x is None and y is None) else batch
                    r = pr.residuals(cache_loc, data)
                    total += int(torch.as_tensor(r).numel())
        except Exception:
            return None

        if cache is not None:
            cache[int(id(rm))] = int(total)
        return int(total)

    def _module_loss_breakdown(
        self,
        rm: Any,
        *,
        objective_value: float | None = None,
        nres_hint: int | None = None,
    ) -> dict[str, Any]:
        """Return mean/sum loss for one residual module in its native normalization."""
        if rm is None:
            return {
                "objective": None,
                "mean_loss": None,
                "sum_loss": None,
                "n_residuals": None,
                "normalization": None,
            }

        normalization = str(getattr(rm, "normalization", "mean") or "mean").strip().lower()
        if normalization not in {"mean", "sum"}:
            raise ValueError(f"Unknown residual normalization '{normalization}'")

        if objective_value is None:
            p_flat = self._flat_params().detach()
            objective_value = float(self.accum_f_sq([rm], p_flat).item())
        else:
            objective_value = float(objective_value)

        n_residuals = int(nres_hint) if nres_hint is not None else self._module_residual_count(rm)
        mean_loss = None
        sum_loss = None
        if normalization == "sum":
            sum_loss = float(objective_value)
            if n_residuals is not None and n_residuals > 0:
                mean_loss = float(objective_value) / float(n_residuals)
        else:
            mean_loss = float(objective_value)
            if n_residuals is not None:
                sum_loss = float(objective_value) * float(n_residuals)

        return {
            "objective": float(objective_value),
            "mean_loss": mean_loss,
            "sum_loss": sum_loss,
            "n_residuals": n_residuals,
            "normalization": normalization,
        }

    def latest_loss_metrics(self, *, target_module_index: int | None = None) -> dict[str, Any]:
        """
        Return the latest train/validation objective and plain target-module data losses.

        This keeps ``step()`` backward-compatible while exposing stable data-loss
        metrics for callers that need to distinguish plain data fit from augmented
        objectives (e.g. Evidence or extra train-only residual modules).
        """
        state = getattr(self, "state", {}) or {}
        base_modules = list(getattr(self, "base_residual_modules", None) or getattr(self, "residual_modules", []) or [])
        val_modules = list(getattr(self, "residual_modules_val", None) or [])
        evidence_ctrl = getattr(self, "evidence_controller", None)
        evidence_cfg = getattr(self, "evidence_cfg", None)
        evidence_active = evidence_ctrl is not None

        if target_module_index is None:
            if evidence_active and evidence_cfg is not None:
                try:
                    target_idx = int(getattr(evidence_cfg, "target_module_index", 0))
                except Exception:
                    target_idx = 0
            else:
                target_idx = 0
        else:
            target_idx = int(target_module_index)

        train_objective = state.get("f_sq", None)
        if torch.is_tensor(train_objective):
            train_objective = float(train_objective.item())
        elif train_objective is not None:
            train_objective = float(train_objective)

        val_objective = state.get("fval_sq", None)
        if torch.is_tensor(val_objective):
            val_objective = float(val_objective.item())
        elif val_objective is not None:
            val_objective = float(val_objective)

        target_train_rm = base_modules[target_idx] if 0 <= target_idx < len(base_modules) else None
        target_val_rm = val_modules[target_idx] if 0 <= target_idx < len(val_modules) else None

        train_metrics = None
        train_metric_source = None
        if target_train_rm is not None and evidence_active and evidence_cfg is not None:
            evidence_target_idx = int(getattr(evidence_cfg, "target_module_index", 0))
            if target_idx == evidence_target_idx:
                terms = evidence_ctrl.objective_terms()
                train_metrics = {
                    "objective": train_objective,
                    "mean_loss": float(terms.get("chisq_data_mean")),
                    "sum_loss": float(terms.get("chisq_data")),
                    "n_residuals": int(terms.get("n_residuals", 0)),
                    "normalization": str(getattr(target_train_rm, "normalization", "sum") or "sum").strip().lower(),
                }
                train_metric_source = "evidence_terms"

        if train_metrics is None and target_train_rm is not None:
            can_use_cached = (
                train_objective is not None
                and target_idx == 0
                and len(base_modules) == 1
                and len(getattr(self, "residual_modules", []) or []) == 1
            )
            train_metrics = self._module_loss_breakdown(
                target_train_rm,
                objective_value=train_objective if can_use_cached else None,
                nres_hint=(
                    int(state.get("_evidence_train_nres", 0))
                    if can_use_cached and int(state.get("_evidence_train_nres", 0) or 0) > 0
                    else None
                ),
            )
            train_metric_source = "cached_objective" if can_use_cached else "recomputed_target"

        val_metrics = None
        val_metric_source = None
        if target_val_rm is not None:
            can_use_cached_val = (
                val_objective is not None
                and target_idx == 0
                and len(val_modules) == 1
            )
            val_nres_hint = None
            if can_use_cached_val:
                raw_nres_val = state.get("_evidence_val_nres", None)
                if raw_nres_val is not None:
                    try:
                        val_nres_hint = int(raw_nres_val)
                    except Exception:
                        val_nres_hint = None
            val_metrics = self._module_loss_breakdown(
                target_val_rm,
                objective_value=val_objective if can_use_cached_val else None,
                nres_hint=val_nres_hint,
            )
            val_metric_source = "cached_objective" if can_use_cached_val else "recomputed_target"

        objective_is_augmented = bool(
            evidence_active
            or len(getattr(self, "residual_modules", []) or []) != len(base_modules)
        )
        train_matches = (
            (train_metrics is not None)
            and (train_objective is not None)
            and (train_metrics.get("mean_loss") is not None)
            and bool(abs(float(train_objective) - float(train_metrics["mean_loss"])) <= 1.0e-12 * max(1.0, abs(float(train_objective))))
        )
        val_matches = (
            (val_metrics is not None)
            and (val_objective is not None)
            and (val_metrics.get("mean_loss") is not None)
            and bool(abs(float(val_objective) - float(val_metrics["mean_loss"])) <= 1.0e-12 * max(1.0, abs(float(val_objective))))
        )

        return {
            "target_module_index": int(target_idx),
            "evidence_active": bool(evidence_active),
            "objective_is_augmented": objective_is_augmented,
            "train_objective": train_objective,
            "val_objective": val_objective,
            "train_data_mean_loss": None if train_metrics is None else train_metrics.get("mean_loss"),
            "train_data_sum_loss": None if train_metrics is None else train_metrics.get("sum_loss"),
            "train_n_residuals": None if train_metrics is None else train_metrics.get("n_residuals"),
            "val_data_mean_loss": None if val_metrics is None else val_metrics.get("mean_loss"),
            "val_data_sum_loss": None if val_metrics is None else val_metrics.get("sum_loss"),
            "val_n_residuals": None if val_metrics is None else val_metrics.get("n_residuals"),
            "train_metric_source": train_metric_source,
            "val_metric_source": val_metric_source,
            "train_objective_matches_target_data": bool(train_matches),
            "val_objective_matches_target_data": bool(val_matches),
        }

    def _copy_into_params(self, params_list: Iterable[torch.Tensor], p_flat: torch.Tensor) -> None:
        """Scatter `p_flat` into the optimizer-owned nn.Parameters and refresh adaptor caches.

        The full scatter + provider refresh is skipped when nothing changed
        since the previous call: the token below fingerprints the pushed
        vector (object identity + in-place version) and every destination
        tensor (optimizer params and base-model pieces, via their in-place
        version counters), so any mutation anywhere re-triggers the real work.
        """
        params_list = list(params_list)
        expected = sum(parameter.numel() for parameter in params_list)
        if p_flat.ndim != 1 or p_flat.numel() != expected:
            raise ValueError(
                "Parameter synchronization needs the exact canonical flat vector: "
                f"expected shape ({expected},), got {tuple(p_flat.shape)}."
            )

        token = getattr(self, "_params_sync_token", None)
        if token is not None:
            tok_p, tok_p_ver, tok_param_keys, tok_bm_keys = token
            try:
                if (
                    tok_p is p_flat
                    and p_flat._version == tok_p_ver
                    and tok_param_keys == tuple((id(t), t.data_ptr(), t._version) for t in params_list)
                    and all(key == bm._param_state_key() for bm, key in tok_bm_keys)
                ):
                    return
            except AttributeError:
                pass

        pointer = 0
        with torch.no_grad():
            for param in params_list:
                n = param.numel()
                param.copy_(p_flat[pointer:pointer+n].view_as(param))
                pointer += n

        # Providers’ analytic buffers depend on ParamPack layout; make sure the
        # active registry is this optimizer’s holder while we refresh.
        assert isinstance(self.provider_offsets, OptimRegistry), \
            "self.provider_offsets must be an OptimRegistry in the new ParamPack design."

        with use_active_registry(self.provider_offsets):
            providers = [
                pr
                for rm in self.residual_modules            # training modules
                for pr in getattr(rm, "providers", [])
            ]
            if self.residual_modules_val is not None:      # validation modules
                providers.extend(
                    pr
                    for rm in self.residual_modules_val
                    for pr in getattr(rm, "providers", [])
                )
            # one refresh pass => shared base models are updated exactly once
            bms = _refresh_NestyNet_params_many(providers, p_flat)

        try:
            self._params_sync_token = (
                p_flat,
                p_flat._version,
                tuple((id(t), t.data_ptr(), t._version) for t in params_list),
                tuple((bm, bm._param_state_key()) for bm in (bms or [])),
            )
        except AttributeError:
            # a leaf base model without _param_state_key -> never skip
            self._params_sync_token = None

    def _update_param_groups(self, p: torch.Tensor) -> None:
        """Scatter values from a flat vector into each `param_group`."""
        pointer = 0
        with torch.no_grad():
            for group in self.param_groups:
                for param in group['params']:
                    n = param.numel()
                    param.copy_(p[pointer:pointer+n].view_as(param))
                    pointer += n

    def _rebuild_provider_offsets(self) -> None:
        """Rebuild the frozen provider ledger after a parameterization change."""
        reg = self.provider_offsets
        assert isinstance(reg, OptimRegistry), \
            "self.provider_offsets must be an OptimRegistry."
        reg.reset()

        # Register every relevant provider inside the *active* registry scope.
        with use_active_registry(reg):
            for rm in (self.residual_modules + (self.residual_modules_val or [])):
                plist = getattr(rm, "providers", None) or ([getattr(rm, "adaptor", None)]
                        if hasattr(rm, "adaptor") else [])
                for pr in plist:
                    if pr is None:
                        continue
                    for node in iter_provider_graph(pr):
                        reg.register_provider(node)
            reg.finalize(self.params)

        self.total_parameters = reg.param_registry.total_params()

    def _find_base_model(self) -> Any | None:
        """Depth-first search for any .base_model reachable from providers."""
        if hasattr(self, "_cached_base_model"):
            return self._cached_base_model

        modules_for_search = getattr(self, "base_residual_modules", None)
        if modules_for_search is None:
            modules_for_search = getattr(self, "residual_modules", [])

        for rm in modules_for_search:
            for pr in getattr(rm, "providers", []):
                for node in iter_provider_graph(pr):
                    base_model = getattr(node, "base_model", None)
                    if base_model is not None:
                        self._cached_base_model = base_model
                        return base_model
        self._cached_base_model = None
        return None

    def _sample_residual_batch(self, p_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            x_b : (B, Nx)
            r_b : (B, Nout)     with r = y - f(x) at parameters p_vec
        """
        modules_for_search = getattr(self, "base_residual_modules", None)
        if modules_for_search is None:
            modules_for_search = self.residual_modules

        rm_with_data = next((rm for rm in modules_for_search if rm.dataloader is not None), None)
        if rm_with_data is None:
            bm = self._find_base_model()
            Nx = getattr(bm, "Nx_size", 1)
            Ny = getattr(bm, "Nout_size", 1)
            x_b = torch.zeros(1, Nx, device=self.device, dtype=self.params[0].dtype)
            y_b = torch.zeros(1, Ny, device=self.device, dtype=self.params[0].dtype)
        else:
            batch = next(iter(rm_with_data.dataloader))
            # use ResidualsModule normalization so shapes match later code
            x_b, y_b, _ = rm_with_data.get_data_batch(batch, self.device)

        # Make sure live tensors reflect p_vec
        self._copy_into_params(self.params, p_vec)

        # forward via any provider’s model (SegmentedAdaptors expose .model)
        target_pr = next((pr for rm in modules_for_search
                            for pr in getattr(rm, "providers", [])
                            if hasattr(pr, "model")), None)
        assert target_pr is not None, "No provider with a .model attribute was found."
        f_b = target_pr.model(x_b)
        r_b = (y_b - f_b).detach()
        return x_b.detach(), r_b
    # endregion
