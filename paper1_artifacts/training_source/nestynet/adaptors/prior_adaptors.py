# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from typing import Any, Dict

import torch

from nestynet.adaptors._capability_guard import raise_if_cache_sensitive
from nestynet.adaptors._protocols import LAProvider


def _flatten_piece_list(pieces) -> torch.Tensor:
    flats = [p.flatten() for p in pieces if torch.is_tensor(p) and p.numel()]
    if not flats:
        return torch.empty(0)
    return torch.cat(flats, dim=0)


def _current_full_parameter_vector(base_model) -> torch.Tensor:
    a_pieces, b_pieces, c_pieces, K_pieces = base_model.get_parameters()
    parts = [
        _flatten_piece_list(a_pieces),
        _flatten_piece_list(b_pieces),
        _flatten_piece_list(c_pieces),
        _flatten_piece_list(K_pieces),
    ]
    parts = [p for p in parts if p.numel()]
    if not parts:
        dev = getattr(base_model, "device", torch.device("cpu"))
        dt = getattr(base_model, "dtype", torch.float64)
        return torch.empty(0, device=dev, dtype=dt)
    return torch.cat(parts, dim=0)


class PriorResidualProvider(torch.nn.Module, LAProvider):
    """Linear Gaussian segment-prior residual provider.

    The provider exposes a single full-parameter residual block whose rows are the
    active segment prior residuals stacked together:

        r_prior = [ sqrt(alpha_s) * sqrt(R_s) * (theta_s - theta0_s) ]_s
    """

    def __init__(
        self,
        provider: LAProvider,
        *,
        segment_maps: Dict[int, torch.Tensor],
        alpha_getter,
        center_getter,
        scale_diag_getter,
        active_segments_getter,
        block_segments_expander=None,
    ) -> None:
        torch.nn.Module.__init__(self)
        self.provider = provider
        self.segment_maps = {int(k): v.long().contiguous() for k, v in segment_maps.items()}
        self._segment_order = {int(seg): idx for idx, seg in enumerate(self.segment_maps)}
        self._alpha_getter = alpha_getter
        self._center_getter = center_getter
        # Getter returns the segment precision diagonal R_s used in the Gaussian prior.
        self._scale_diag_getter = scale_diag_getter
        self._active_segments_getter = active_segments_getter
        self._block_segments_expander = block_segments_expander
        self.uses_dataloader = False
        self.is_evidence_provider = True
        self.disable_robust_loss = True
        self.disable_robust_scale = True
        self.disable_observation_temperature = True

        P = int(provider.num_parameters())
        dev = next((p.device for p in provider.parameters()), torch.device("cpu"))
        self.register_buffer("_global_identity", torch.arange(P, device=dev, dtype=torch.long))
        self._active_block: Dict[str, Any] | None = None

    # Batched-kernel capability probes must FAIL on this provider instead of
    # delegating to the wrapped model.  Optimiser fast paths pair the probed
    # method with THIS provider's segment-prior cache, while the wrapped
    # model's kernels read their own cache layout (e.g. the dual adaptor's
    # cache["stage0"]/cache["stage1"]); a delegated probe therefore routes a
    # prior cache into a kernel that cannot read it (KeyError: 'stage0' in the
    # matfree normal/matmat paths, an internal_error Nystrom fallback under
    # automatic SPLA).  The provider's linear-algebra surface is its own
    # jvp/vjp over its own cache; see adaptors/_capability_guard.py for the
    # full guarded family.
    def __getattr__(self, name):
        raise_if_cache_sensitive(self, name)
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.provider, name)

    def base_models(self):
        if hasattr(self.provider, "base_models"):
            return self.provider.base_models()
        bm = getattr(self.provider, "base_model", None)
        return [] if bm is None else [bm]

    def requests_primary(self, bm) -> bool:
        del bm
        return False

    def output_major(self, bm) -> bool:
        del bm
        return False

    def num_parameters(self) -> int:
        return int(self.provider.num_parameters())

    @property
    def n_params(self) -> int:
        return self.num_parameters()

    @property
    def n_outputs(self) -> int:
        return 1

    def _active_segments(self) -> list[int]:
        raw = self._active_segments_getter()
        if torch.is_tensor(raw):
            return [int(v) for v in raw.detach().cpu().tolist()]
        return [int(v) for v in raw]

    @staticmethod
    def _normalize_segment_ids(raw) -> list[int]:
        if raw is None:
            return []
        if torch.is_tensor(raw):
            return [int(v) for v in raw.detach().cpu().tolist()]
        return [int(v) for v in raw]

    def _expand_block_segments(self, raw) -> list[int]:
        segs = self._normalize_segment_ids(raw)
        expander = self._block_segments_expander
        if expander is None:
            return segs
        expanded = expander(segs)
        out: list[int] = []
        seen: set[int] = set()
        for seg in self._normalize_segment_ids(expanded):
            if seg in seen:
                continue
            seen.add(seg)
            out.append(seg)
        return out

    def _candidate_segment_ids(self, selected_segments=None) -> list[int]:
        active = set(self._active_segments())
        if selected_segments is None:
            return [
                int(seg_idx)
                for seg_idx in self.segment_maps
                if int(seg_idx) in active and float(self._alpha_getter(seg_idx)) > 0.0
            ]

        out: list[int] = []
        seen: set[int] = set()
        for seg_idx in self._normalize_segment_ids(selected_segments):
            seg = int(seg_idx)
            if seg in seen or seg not in self.segment_maps or seg not in active:
                continue
            seen.add(seg)
            if float(self._alpha_getter(seg)) <= 0.0:
                continue
            out.append(seg)
        out.sort(key=lambda seg: self._segment_order[seg])
        return out

    def _live_full_theta(self) -> torch.Tensor:
        base_model = getattr(self.provider, "base_model", None)
        if base_model is None:
            raise ValueError("PriorResidualProvider requires provider.base_model")
        outer = getattr(base_model, "_o", None)
        if outer is not None and hasattr(outer, "_stage0") and hasattr(outer, "_stage1"):
            parts = [
                _current_full_parameter_vector(outer._stage0.base_model),
                _current_full_parameter_vector(outer._stage1.base_model),
            ]
            parts = [p for p in parts if p.numel()]
            if parts:
                return torch.cat(parts, dim=0)
        return _current_full_parameter_vector(base_model)

    def _segment_rows(
        self,
        theta_full: torch.Tensor,
        *,
        selected_segments: set[int] | None = None,
        full_to_local: torch.Tensor | None = None,
        candidate_segments: list[int] | None = None,
    ) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        seg_ids: list[int] = []
        maps: list[torch.Tensor] = []
        scales: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []
        candidates = candidate_segments if candidate_segments is not None else self._candidate_segment_ids(selected_segments)
        for seg_idx in candidates:
            gmap = self.segment_maps[int(seg_idx)]
            alpha = float(self._alpha_getter(seg_idx))
            center = torch.as_tensor(self._center_getter(seg_idx), device=theta_full.device, dtype=theta_full.dtype)
            precision_diag = torch.as_tensor(
                self._scale_diag_getter(seg_idx),
                device=theta_full.device,
                dtype=theta_full.dtype,
            )
            gmap_dev = gmap.to(theta_full.device)
            if full_to_local is not None:
                local_map = full_to_local.index_select(0, gmap_dev)
                keep = local_map >= 0
                if not bool(keep.any().item()):
                    continue
                local_map = local_map[keep]
                center = center[keep]
                precision_diag = precision_diag[keep]
                theta_seg = theta_full.index_select(0, gmap_dev[keep])
            else:
                local_map = gmap_dev
                theta_seg = theta_full.index_select(0, gmap_dev)
            seg_ids.append(seg_idx)
            maps.append(local_map)
            scales.append(
                (alpha ** 0.5)
                * torch.sqrt(precision_diag.clamp_min(torch.finfo(precision_diag.dtype).eps))
            )
            deltas.append(theta_seg - center)
        return seg_ids, maps, scales, deltas

    @staticmethod
    def _row_weights(cache, n_rows: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        w = cache.get("sample_weights", None)
        if w is None:
            return None
        w_t = torch.as_tensor(w, device=device, dtype=dtype).reshape(-1)
        if int(w_t.numel()) == 1:
            return w_t.expand(n_rows)
        if int(w_t.numel()) != int(n_rows):
            raise ValueError(
                f"PriorResidualProvider expected {n_rows} row weights, got {int(w_t.numel())}"
            )
        return w_t

    def build_cache(self, _data_unused=None, **kw):
        theta_full = self._live_full_theta()
        block = self._active_block or {}
        seg_raw = block.get("segments", None)
        selected_segments = None
        candidate_segments = None
        if seg_raw is not None:
            expanded_segments = self._expand_block_segments(seg_raw)
            selected_segments = set(expanded_segments)
            candidate_segments = self._candidate_segment_ids(expanded_segments)

        analytic_map = block.get("analytic_map", None)
        global_map = block.get("global_map", None)
        if torch.is_tensor(analytic_map):
            analytic_map = analytic_map.to(device=theta_full.device, dtype=torch.long).contiguous()
        if torch.is_tensor(global_map):
            global_map = global_map.to(device=theta_full.device, dtype=torch.long).contiguous()

        use_aligned_global_to_analytic = (
            torch.is_tensor(analytic_map)
            and torch.is_tensor(global_map)
            and int(analytic_map.numel()) == int(global_map.numel())
            and not torch.equal(analytic_map, global_map)
        )
        if use_aligned_global_to_analytic:
            block_param_map = analytic_map
            P_local = int(analytic_map.max().item()) + 1 if int(analytic_map.numel()) else 0
            full_to_local = torch.full(
                (self.num_parameters(),),
                -1,
                device=theta_full.device,
                dtype=torch.long,
            )
            full_to_local[global_map] = analytic_map
        elif torch.is_tensor(analytic_map):
            block_param_map = analytic_map
            P_local = int(block_param_map.numel())
            full_to_local = None
            if not torch.equal(block_param_map, self._global_identity.to(device=theta_full.device)):
                full_to_local = torch.full(
                    (self.num_parameters(),),
                    -1,
                    device=theta_full.device,
                    dtype=torch.long,
                )
                full_to_local[block_param_map] = torch.arange(P_local, device=theta_full.device, dtype=torch.long)
        else:
            block_param_map = self._global_identity.to(device=theta_full.device)
            P_local = int(block_param_map.numel())
            full_to_local = None

        seg_ids, maps, scales, deltas = self._segment_rows(
            theta_full,
            selected_segments=selected_segments,
            full_to_local=full_to_local,
            candidate_segments=candidate_segments,
        )
        n_rows = sum(int(m.numel()) for m in maps)
        target_sigma = torch.ones(max(1, n_rows), 1, device=theta_full.device, dtype=theta_full.dtype)
        return {
            "theta_full": theta_full,
            "block_param_map": block_param_map,
            "segment_ids": seg_ids,
            "segment_maps": maps,
            "segment_scales": scales,
            "segment_deltas": deltas,
            "target_sigma": target_sigma,
            "x": target_sigma,
            "y": target_sigma,
            "O": 1,
            "S": 1,
            "Pseg": P_local,
            "SegmentedModel": False,
        }

    def residuals(self, cache, _data_unused=None, track_grad: bool = False):
        rows = []
        for scale, delta in zip(cache["segment_scales"], cache["segment_deltas"]):
            rows.append(scale * delta)
        if not rows:
            return cache["target_sigma"].new_zeros(cache["target_sigma"].shape)
        return torch.cat(rows, dim=0).unsqueeze(-1)

    def residuals_lm(self, _p, _model_fn, _data, track_grad: bool = False):
        cache = self.build_cache(None)
        return self.residuals(cache, None, track_grad=track_grad)

    def dense_jacobian(self, cache=None, *_, dtype=None, device=None, **__):
        if not isinstance(cache, dict):
            cache = self.build_cache(None)
        P = int(cache["Pseg"])
        theta_full = cache["theta_full"]
        dev = device if device is not None else theta_full.device
        dt = dtype if dtype is not None else theta_full.dtype
        n_rows = sum(int(gmap.numel()) for gmap in cache["segment_maps"])
        J = torch.zeros(n_rows, P, device=theta_full.device, dtype=theta_full.dtype)
        ptr = 0
        for gmap, scale in zip(cache["segment_maps"], cache["segment_scales"]):
            gmap = gmap.to(device=theta_full.device, dtype=torch.long).reshape(-1)
            scale = scale.to(device=theta_full.device, dtype=theta_full.dtype).reshape(-1)
            n = int(gmap.numel())
            if n <= 0:
                continue
            rows = torch.arange(ptr, ptr + n, device=theta_full.device, dtype=torch.long)
            J[rows, gmap] = scale
            ptr += n
        return J.to(device=dev, dtype=dt)

    def jvp(self, cache, v, out_dim=None):
        v_full = torch.as_tensor(v, device=cache["theta_full"].device, dtype=cache["theta_full"].dtype).flatten()
        rows = []
        for gmap, scale in zip(cache["segment_maps"], cache["segment_scales"]):
            rows.append(scale * v_full.index_select(0, gmap))
        if not rows:
            return cache["target_sigma"].new_zeros(cache["target_sigma"].shape[0])
        return torch.cat(rows, dim=0)

    def vjp(self, cache, w, out_dim=None, **kwargs):
        w_vec = torch.as_tensor(w, device=cache["theta_full"].device, dtype=cache["theta_full"].dtype).reshape(-1)
        g = torch.zeros(int(cache["Pseg"]), device=w_vec.device, dtype=w_vec.dtype)
        ptr = 0
        for gmap, scale in zip(cache["segment_maps"], cache["segment_scales"]):
            n = int(gmap.numel())
            if n <= 0:
                continue
            seg_w = w_vec[ptr : ptr + n]
            g.index_add_(0, gmap, scale * seg_w)
            ptr += n
        return g

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        P = int(cache["Pseg"])
        theta_full = cache["theta_full"]
        H = torch.zeros(P, P, device=theta_full.device, dtype=theta_full.dtype)
        n_rows = sum(int(gmap.numel()) for gmap in cache["segment_maps"])
        w = self._row_weights(cache, n_rows, device=theta_full.device, dtype=theta_full.dtype)
        ptr = 0
        for gmap, scale in zip(cache["segment_maps"], cache["segment_scales"]):
            n = int(gmap.numel())
            if n <= 0:
                continue
            coeff = scale * scale
            if w is not None:
                coeff = coeff * w[ptr : ptr + n]
            H[gmap, gmap] = H[gmap, gmap] + coeff
            ptr += n
        return H.unsqueeze(0)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        P = int(cache["Pseg"])
        theta_full = cache["theta_full"]
        D = torch.zeros(P, device=theta_full.device, dtype=theta_full.dtype)
        n_rows = sum(int(gmap.numel()) for gmap in cache["segment_maps"])
        w = self._row_weights(cache, n_rows, device=theta_full.device, dtype=theta_full.dtype)
        ptr = 0
        for gmap, scale in zip(cache["segment_maps"], cache["segment_scales"]):
            n = int(gmap.numel())
            if n <= 0:
                continue
            coeff = scale * scale
            if w is not None:
                coeff = coeff * w[ptr : ptr + n]
            D.index_add_(0, gmap, coeff)
            ptr += n
        return D.unsqueeze(0)

    def dense(self, cache, out_dim=None):
        return self.analytic_Hessian_from_cache(cache, out_dim=out_dim)

    def diag(self, cache, out_dim=None):
        return self.analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)

    def blocks(self, block_size=None, shuffle: bool = False):
        active = set(self._active_segments())
        for blk in self.provider.blocks(block_size, shuffle=shuffle):
            segs = blk.get("segments", None) if isinstance(blk, dict) else getattr(blk, "segments", None)
            if segs is not None:
                seg_list = self._expand_block_segments(segs)
                if not any((seg in active) and (float(self._alpha_getter(seg)) > 0.0) for seg in seg_list):
                    continue
            elif not any(float(self._alpha_getter(seg)) > 0.0 for seg in active):
                continue
            b = dict(blk)
            b["owner"] = id(self)
            yield b

    def pre_block(self, *args, **kwargs):
        block = kwargs.get("block", None)
        if block is None and args:
            cand = args[0]
            if isinstance(cand, dict):
                block = cand
        if block is None:
            self._active_block = None
        else:
            def _get(name):
                if isinstance(block, dict):
                    return block.get(name, None)
                return getattr(block, name, None)

            self._active_block = {
                "segments": self._expand_block_segments(_get("segments")),
                "global_map": _get("global_map"),
                "analytic_map": _get("analytic_map"),
                "dimension_map": _get("dimension_map"),
            }
        if hasattr(self.provider, "pre_block"):
            return self.provider.pre_block(*args, **kwargs)
        return None
