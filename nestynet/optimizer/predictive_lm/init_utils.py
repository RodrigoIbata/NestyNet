# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

# region imports
import torch

from nestynet.utils.dtype_utils import get_real_dtype

Tensor = torch.Tensor
# endregion

_COLIN_WARN_TAU = 0.95
_COLIN_WARN_GROUP_TAU = 0.95
_COLIN_WARN_CROSS_FRAC = 0.10
_COLIN_WARN_MIN_OFFENDERS = 8
_COLIN_WARN_MAX_VECTOR_PAIRS = 200_000
_COLIN_WARN_MAX_GROUP_PAIRS = 50_000
_MAGENTA = "\033[95m"
_RESET = "\033[0m"

class InitUtilsMixin:
    # -------------------------------------------------------------------------
    # region Init-only helpers (called only from __init__)
    # -------------------------------------------------------------------------
    def _warn_large_batch_sizes(self) -> None:
        """
        Print an informational note for every dataloader that produces >1 batch.
        Called once from __init__.

        Multi-batch LM is mathematically equivalent to single-batch LM up to
        floating-point roundoff: both the acceptance loss and the normal
        equations are accumulated as dataset-wide means over the consumed
        residuals, so repartitioning the same data across batches does not
        change the objective being solved. The only practical overhead is the
        Python loop and per-batch kernel launches, which is typically
        negligible compared to the algebra. Multiple batches are *necessary*
        when the full dataset does not fit in device memory.
        """
        for rm in self.residual_modules:
            dl = rm.dataloader
            if dl is None:
                continue                              # analytic / PDE provider
            try:
                nb = len(dl)
            except TypeError:                         # iterable without __len__
                continue
            if nb > 1:
                provs = getattr(rm, "providers", None)
                prov_name = type(provs[0]).__name__ if provs else type(rm).__name__
                print(f"[info] dataloader for provider {prov_name} yields {nb} batches "
                      f"(equivalent to a single batch up to floating-point roundoff; "
                      f"minor Python-loop overhead per batch).")

    def _warn_segment_colinearity(self) -> None:
        """One-time warning for segmented models with severe K-vector crowding."""
        if not bool(getattr(self, "colinearity_warning_enable", True)):
            return

        tau = float(getattr(self, "colinearity_warning_tau", _COLIN_WARN_TAU))
        group_tau = float(getattr(self, "colinearity_warning_group_tau", _COLIN_WARN_GROUP_TAU))
        cross_frac_thresh = float(getattr(self, "colinearity_warning_cross_frac", _COLIN_WARN_CROSS_FRAC))
        min_offenders_thresh = int(getattr(self, "colinearity_warning_min_offenders", _COLIN_WARN_MIN_OFFENDERS))

        def _walk_provider_nodes(root, prefix):
            stack = [(root, prefix)]
            seen = set()
            while stack:
                obj, label = stack.pop()
                if obj is None:
                    continue
                oid = id(obj)
                if oid in seen:
                    continue
                seen.add(oid)
                yield obj, label

                for name in (
                    "provider", "inner", "base", "pot", "model", "module", "adaptor",
                    "_segprov0", "_segprov1", "up", "down",
                    "stage0", "stage1", "_stage0", "_stage1",
                ):
                    child = getattr(obj, name, None)
                    if child is not None:
                        stack.append((child, f"{label}.{name}"))

                stages = getattr(obj, "_stages", None)
                if stages is not None:
                    for i, st in enumerate(stages):
                        stack.append((st, f"{label}._stages[{i}]"))

        def _pair_count(n: int) -> int:
            return 0 if n < 2 else (n * (n - 1)) // 2

        def _cos_abs(pair) -> float:
            value = pair["cos"]
            if isinstance(value, Tensor):
                value = value.item()
            return float(abs(value))

        def _format_cross_pair(pair):
            if pair is None:
                return "none"
            return (
                f"seg {int(pair['seg_i'])}/out {int(pair['out_i'])} ↔ "
                f"seg {int(pair['seg_j'])}/out {int(pair['out_j'])} "
                f"|cos|={_cos_abs(pair):.4f}"
            )

        def _format_group_pair(pair):
            if pair is None:
                return "none"
            return (
                f"seg {int(pair['seg_i'])} ↔ seg {int(pair['seg_j'])} "
                f"|cos|={_cos_abs(pair):.4f}"
            )

        seen_models = set()
        for rm_i, rm in enumerate(self.residual_modules):
            providers = getattr(rm, "providers", None)
            if providers is None:
                adaptor = getattr(rm, "adaptor", None)
                providers = [] if adaptor is None else [adaptor]

            for pr_i, provider in enumerate(providers):
                for node, label in _walk_provider_nodes(provider, f"rm[{rm_i}].providers[{pr_i}]"):
                    bm = getattr(node, "base_model", None)
                    if bm is None:
                        continue
                    bmid = id(bm)
                    if bmid in seen_models:
                        continue
                    seen_models.add(bmid)

                    if not hasattr(bm, "report_K_colinearity"):
                        continue
                    if not hasattr(bm, "report_segment_group_colinearity"):
                        continue

                    n_segments = int(getattr(bm, "num_segments", 0))
                    n_outputs = int(getattr(bm, "Nout_size", 0))
                    seg_width = int(getattr(bm, "seg_width", 0))
                    k_dim = int(getattr(bm, "Nx_size", 0)) * max(1, seg_width)

                    n_vectors = n_segments * n_outputs
                    total_cross_pairs = _pair_count(n_vectors) - n_segments * _pair_count(n_outputs)
                    total_group_pairs = _pair_count(n_segments)
                    if total_cross_pairs <= 0:
                        continue
                    if total_cross_pairs > _COLIN_WARN_MAX_VECTOR_PAIRS or total_group_pairs > _COLIN_WARN_MAX_GROUP_PAIRS:
                        continue

                    all_pairs = bm.report_K_colinearity(tau=-1.0, top_k=None, silent=True)
                    cross_pairs = [pair for pair in all_pairs if int(pair["seg_i"]) != int(pair["seg_j"])]
                    if not cross_pairs:
                        continue
                    cross_offenders = [pair for pair in cross_pairs if _cos_abs(pair) > tau]
                    worst_cross = max(cross_pairs, key=_cos_abs, default=None)
                    cross_frac = len(cross_offenders) / max(1, len(cross_pairs))

                    grouped_pairs = bm.report_segment_group_colinearity(tau=-1.0, top_k=None, silent=True)
                    grouped_offenders = [pair for pair in grouped_pairs if _cos_abs(pair) > group_tau]
                    worst_group = max(grouped_pairs, key=_cos_abs, default=None)

                    severe_grouped = len(grouped_offenders) > 0
                    severe_channel_crowding = (
                        len(cross_offenders) >= min_offenders_thresh
                        and cross_frac >= cross_frac_thresh
                    )
                    # In a one-dimensional K space every pair of nonzero
                    # channel vectors has |cos|=1 identically, so the
                    # channel-level statistic is vacuous.  Retain the grouped
                    # segment diagnostic, whose output-channel geometry can
                    # still reveal a genuine overlap.
                    if k_dim == 1 and not severe_grouped:
                        continue
                    if not (severe_grouped or severe_channel_crowding):
                        continue

                    low_dim_note = ""
                    if k_dim > 0 and k_dim <= 4:
                        low_dim_note = (
                            f" This model uses low-dimensional K-vectors (Nx*seg_width={k_dim}), "
                            "so channel-level directional crowding can appear before whole segments overlap."
                        )

                    self.logger.warning(
                        _MAGENTA + "[LM] Potential K-colinearity issue in %s (%s, segments=%d, outputs=%d, seg_width=%d): "
                        "%d/%d cross-segment channel pairs exceed |cos|>%.2f (worst %s). "
                        "Grouped segment pairs: %d/%d exceed |cos|>%.2f (worst %s). "
                        "This can make LM/direct_solve ill-conditioned; consider increasing seg_width, reducing "
                        "segment count, or using a more diversity-preserving initialization.%s" + _RESET,
                        label,
                        type(bm).__name__,
                        n_segments,
                        n_outputs,
                        seg_width,
                        len(cross_offenders),
                        len(cross_pairs),
                        tau,
                        _format_cross_pair(worst_cross),
                        len(grouped_offenders),
                        len(grouped_pairs),
                        group_tau,
                        _format_group_pair(worst_group),
                        low_dim_note,
                    )

    def _assert_train_val_disjoint(self) -> None:
        """
        Ensure the validation set contains no sample that also appears in the
        training set.  Only checks providers that *have* dataloaders.
        Called once from __init__ when val_dataset_check=True.
        """
        if not self.val_dataset_check or self.residual_modules_val is None:
            return

        def _flatten(x):                             # collapse feature dims
            return x.reshape(x.size(0), -1)

        # grab *one* provider with data - enough to catch leaks
        dl_train = next((rm.dataloader for rm in self.residual_modules
                        if rm.dataloader is not None), None)
        dl_val   = next((rm.dataloader for rm in self.residual_modules_val
                        if rm.dataloader is not None), None)
        if dl_train is None or dl_val is None:
            return

        # Move to CPU and compare full rows exactly (robust, one-off check).
        x_train = torch.cat([_flatten(b[0]) for b in dl_train]).detach().cpu()
        x_val   = torch.cat([_flatten(b[0]) for b in dl_val]).detach().cpu()
        # Exact match set; if floats are noisy this can be relaxed.
        train_set = {tuple(row.tolist()) for row in x_train}
        common = sum(1 for row in x_val if tuple(row.tolist()) in train_set)
        assert common == 0, f"train / val overlap: {common} duplicated rows"
    # endregion Init-only helpers

    # -------------------------------------------------------------------------
    # region Small utilities
    # -------------------------------------------------------------------------
    def _reset_lambda(self):
        """Set λ back to its initial value from cfg."""
        self.state['lam'] = self.lam0

    def soft_reset(self):
        # Do NOT touch lambda here - preserve the current trust-region size.
        # self._reset_lambda()               # lambda <- lam0
        self.quadratic_p_buffer.clear()    # drop history
        self.state['h_prev']  = None
        self.state['its_prev'] = 0
        for key in (
            "_block_damping_cache_key",
            "_block_damping_multiplier_full",
            "_block_damping_multiplier_target",
            "exact_curvature_last_info",
            "local_subspace_exact_correction_used",
            "local_subspace_exact_correction_rank",
            "local_subspace_exact_correction_shift",
            "local_subspace_exact_correction_lift",
            "local_subspace_exact_correction_eigmin",
            "local_subspace_exact_correction_norm",
            "local_subspace_exact_correction_eta_corr",
            "local_subspace_exact_correction_eta_step",
            "local_subspace_exact_correction_eta_step_guard",
            "local_subspace_exact_correction_eta_step_corr",
            "local_subspace_exact_correction_eta_omega",
            "local_subspace_exact_correction_beta_blind",
            "local_subspace_exact_correction_eta_cross",
            "local_subspace_exact_response_rank",
            "local_subspace_exact_correction_negative_eig_count",
            "exact_curvature_live_probe_basis",
            "exact_curvature_live_probe_EZ",
            "exact_curvature_live_probe_info",
            "exact_curvature_live_probe_amap_union",
            "exact_curvature_live_probe_iter",
        ):
            self.state.pop(key, None)
        if hasattr(self, '_lbfgs_warm_clear'):
            self._lbfgs_warm_clear()
        if hasattr(self, '_secant_diag_clear_stash'):
            self._secant_diag_clear_stash()

    def _compute_quadratic_coeffs(self) -> torch.Tensor | None:
        """
        Returns a (3, P) tensor [a, b, c] of a + b*x + c*x**2 if we have at least buffer_size points, else None.
        """
        if len(self.quadratic_p_buffer) < self.quadratic_buffer_size:
            return None

        # Stack into (N, P)
        P_mat = torch.stack(list(self.quadratic_p_buffer), dim=0)  # N×P
        N, P = P_mat.shape
        dtype, device = P_mat.dtype, P_mat.device

        # Vandermonde: columns [1, i, i**2]
        # Use real dtype for arange (complex types not supported), then cast to original dtype
        real_dtype = get_real_dtype(dtype)
        i = torch.arange(N, device=device, dtype=real_dtype)
        V = torch.stack([torch.ones(N, device=device, dtype=real_dtype), i, i**2], dim=1).to(dtype)  # N×3

        # least-squares solve; solution shape (3, P)
        sol = torch.linalg.lstsq(V, P_mat).solution
        return sol
    # endregion Small utilities
