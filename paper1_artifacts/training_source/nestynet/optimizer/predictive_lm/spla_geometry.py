# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class AtomicHingeDescriptor:
    """One scalar-output, scalar-width softplus hinge in parameter space."""

    key: Any
    channel_key: Any
    stage_key: Any
    coordinate_key: Any
    segment_index: int
    width_index: int
    parameter_indices: Tensor
    amplitude: Tensor
    affine: Tensor
    active: bool = True
    block_key: Any = None
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    design_key: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def parameter_count(self) -> int:
        return int(self.parameter_indices.numel())

    @property
    def affine_dim(self) -> int:
        return int(self.affine.numel())


@dataclass(frozen=True)
class HingeChannelGeometry:
    """Design metric used to compare affine hinge vectors in one channel.

    ``design_metric`` and ``row_weights`` describe the analytic geometry metric
    on atomic model-output rows. They are deliberately separate from the full LM
    residual operator weights used by certification products.
    """

    channel_key: Any
    design_metric: Tensor
    row_weights: Tensor | None = None
    live_basis: Tensor | None = None
    live_sqrt_evals: Tensor | None = None
    design_key: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CollisionCluster:
    """Radius-bounded hinge cluster in whitened design coordinates."""

    kind: str
    channel_key: Any
    members: tuple[Any, ...]
    member_indices: tuple[int, ...]
    radius: float
    max_pair_distance: float
    activity_floor: float
    amplitude_floor: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CollisionCandidateColumn:
    """One analytic coarse candidate before B-projected certification."""

    vector: Tensor
    source_kind: str
    tail: str
    cluster_keys: tuple[Any, ...]
    support_indices: tuple[int, ...]
    radius: float
    exact: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CollisionCandidateSet:
    """Dense candidate matrix plus per-column provenance."""

    Z: Tensor
    columns: tuple[CollisionCandidateColumn, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def shift_hinge_descriptor(desc: AtomicHingeDescriptor, offset: int) -> AtomicHingeDescriptor:
    """Return a descriptor whose parameter indices are shifted by a provider offset."""

    if int(offset) == 0:
        return desc
    idx = desc.parameter_indices + int(offset)
    return replace(desc, parameter_indices=idx)


def _nullspace_row(row: Tensor, *, tol: float = 1e-12) -> Tensor:
    row = row.reshape(1, -1)
    if row.numel() == 0:
        return row.new_zeros((0, 0))
    try:
        _u, svals, vh = torch.linalg.svd(row, full_matrices=True)
    except RuntimeError:
        # Fallback for tiny real vectors: QR on a normalized row.
        v = row.reshape(-1)
        n = int(v.numel())
        eye = torch.eye(n, dtype=v.dtype, device=v.device)
        q, _r = torch.linalg.qr(torch.cat([v.reshape(n, 1), eye], dim=1), mode="complete")
        return q[:, 1:].contiguous()
    rank = int(torch.count_nonzero(svals.real > float(tol) * svals.real.max().clamp_min(float(tol))).item())
    return vh.mH[:, rank:].contiguous()


def _live_whitener(geometry: HingeChannelGeometry, *, tol: float = 1e-12) -> Tensor:
    M = geometry.design_metric
    if M.dim() != 2 or int(M.shape[0]) != int(M.shape[1]):
        raise ValueError("design_metric must be square")
    M = 0.5 * (M + M.mH)
    evals, vecs = torch.linalg.eigh(M)
    emax = evals.real.max().clamp_min(0.0)
    keep = torch.nonzero(evals.real > max(float(tol), float(tol) * float(emax.item())), as_tuple=False).flatten()
    if keep.numel() == 0:
        return M.new_zeros((0, int(M.shape[0])))
    return (evals.index_select(0, keep).real.sqrt().to(dtype=M.dtype).view(-1, 1) * vecs.index_select(1, keep).mH).contiguous()


def whitened_affines(
    hinges: Sequence[AtomicHingeDescriptor],
    geometry: HingeChannelGeometry,
    *,
    live_tol: float = 1e-12,
) -> Tensor:
    """Map affine vectors to live whitened design coordinates."""

    if not hinges:
        return geometry.design_metric.new_zeros((0, 0))
    W = _live_whitener(geometry, tol=live_tol)
    aff = torch.stack([h.affine.to(device=W.device, dtype=W.dtype).reshape(-1) for h in hinges], dim=1)
    return (W @ aff).mH.contiguous()


def _cdist_input(Y: Tensor) -> Tensor:
    if Y.is_complex():
        return torch.view_as_real(Y).reshape(int(Y.shape[0]), -1)
    return Y.reshape(int(Y.shape[0]), -1).real


def _pairwise_distances(Y: Tensor, *, opposed: bool = False) -> Tensor:
    n = int(Y.shape[0])
    if n == 0:
        return Y.new_zeros((0, 0), dtype=Y.real.dtype)
    X = _cdist_input(Y)
    X_other = _cdist_input(-Y if opposed else Y)
    D = torch.cdist(X, X_other, p=2).to(device=Y.device, dtype=Y.real.dtype)
    if opposed:
        D = 0.5 * (D + D.mT)
    D = D.clone()
    D.fill_diagonal_(0.0)
    return D


def _pairwise_distances_explicit(Y: Tensor) -> Tensor:
    return _pairwise_distances(Y, opposed=False)


def _radius_neighbor_sets(
    Y: Tensor,
    radius: float,
    *,
    opposed: bool = False,
    chunk_size: int = 1024,
    max_grid_dim: int = 8,
    max_grid_neighbor_cells: int = 6561,
) -> tuple[list[set[int]], dict[str, Any]]:
    n = int(Y.shape[0])
    if n <= 0:
        return [], {"method": "empty", "edge_count": 0, "candidate_checks": 0}
    X = _cdist_input(Y)
    X_other = _cdist_input(-Y if opposed else Y)
    dim = int(X.shape[1])
    radius_f = max(0.0, float(radius))
    neighbors: list[set[int]] = [set() for _ in range(n)]
    info: dict[str, Any] = {
        "method": "chunked_cdist",
        "edge_count": 0,
        "candidate_checks": 0,
        "dimension": int(dim),
    }

    if radius_f > 0.0 and dim <= int(max_grid_dim):
        offsets = tuple(itertools.product((-1, 0, 1), repeat=dim))
        if len(offsets) <= int(max_grid_neighbor_cells):
            info["method"] = "grid_radius"
            buckets: dict[tuple[int, ...], list[int]] = {}
            cells_other = torch.floor(X_other / radius_f).to(dtype=torch.long)
            for j in range(n):
                key = tuple(int(v) for v in cells_other[j].detach().cpu().tolist())
                buckets.setdefault(key, []).append(j)
            cells = torch.floor(X / radius_f).to(dtype=torch.long)
            r2 = radius_f * radius_f
            checks = 0
            for i in range(n):
                base = tuple(int(v) for v in cells[i].detach().cpu().tolist())
                for off in offsets:
                    key = tuple(base[d] + int(off[d]) for d in range(dim))
                    for j in buckets.get(key, ()):
                        if (not opposed) and int(i) == int(j):
                            continue
                        checks += 1
                        diff = X[i] - X_other[j]
                        if float(torch.dot(diff, diff).real.item()) <= r2:
                            neighbors[i].add(int(j))
            info["candidate_checks"] = int(checks)
            if opposed:
                info["edge_count"] = int(sum(len(s) for s in neighbors))
            else:
                info["edge_count"] = int(sum(len(s) for s in neighbors) // 2)
            return neighbors, info

    chunk = max(1, int(chunk_size))
    checks = 0
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        D = torch.cdist(X[i0:i1], X_other, p=2)
        mask = D <= radius_f
        if not opposed:
            cols = torch.arange(n, dtype=torch.long, device=mask.device)
            rows = torch.arange(i0, i1, dtype=torch.long, device=mask.device).reshape(-1, 1)
            mask = mask & (cols.reshape(1, -1) != rows)
        nz = torch.nonzero(mask, as_tuple=False)
        checks += int(D.numel())
        for row, col in nz.detach().cpu().tolist():
            neighbors[int(i0 + row)].add(int(col))
    info["candidate_checks"] = int(checks)
    if opposed:
        info["edge_count"] = int(sum(len(s) for s in neighbors))
    else:
        info["edge_count"] = int(sum(len(s) for s in neighbors) // 2)
    return neighbors, info


def _budgeted_neighbor_sets(
    Y: Tensor,
    *,
    opposed: bool = False,
    topk: int = 8,
    budget: int = 0,
    exact_nmax: int = 256,
    projection_count: int = 4,
    projection_window: int = 16,
    radius_guard: float = 0.0,
    pair_filter: Callable[[int, int], str | None] | None = None,
) -> tuple[list[set[int]], dict[str, Any]]:
    """Return a budgeted nearest-neighbour proposal graph.

    This is deliberately a proposal mechanism: it ranks nearby whitened hinge
    pairs and leaves mathematical acceptance to the downstream complete-linkage
    threshold and projected certification tests.
    """

    n = int(Y.shape[0])
    if n <= 0:
        return [], {"method": "empty", "edge_count": 0, "candidate_checks": 0}
    X = _cdist_input(Y)
    X_other = _cdist_input(-Y if opposed else Y)
    dim = int(X.shape[1])
    k = max(0, int(topk))
    if k <= 0:
        return [set() for _ in range(n)], {
            "method": "topk_zero",
            "edge_count": 0,
            "candidate_checks": 0,
            "dimension": int(dim),
            "proposal_topk": 0,
            "proposal_budget": int(max(0, int(budget))),
        }

    budget_i = max(0, int(budget))
    exact_limit = max(0, int(exact_nmax))
    radius_guard_f = max(0.0, float(radius_guard))
    per_row: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    info: dict[str, Any] = {
        "method": "exact_topk" if exact_limit > 0 and n <= exact_limit else "projection_sort",
        "edge_count": 0,
        "candidate_checks": 0,
        "dimension": int(dim),
        "proposal_topk": int(k),
        "proposal_budget": int(budget_i),
        "proposal_exact_nmax": int(exact_limit),
        "proposal_projection_count": int(max(0, int(projection_count))),
        "proposal_projection_window": int(max(0, int(projection_window))),
        "proposal_radius_guard": float(radius_guard_f),
        "proposal_radius_guard_pruned": 0,
        "proposal_filter_pruned": 0,
        "proposal_filter_pruned_counts": {},
        "proposal_duplicate_checks": 0,
        "proposal_budget_pruned": 0,
    }

    def reject_reason(i: int, j: int) -> str | None:
        if (not opposed) and int(i) == int(j):
            return "self"
        if pair_filter is None:
            return None
        reason = pair_filter(int(i), int(j))
        return None if reason is None else str(reason)

    def record_filter(reason: str) -> None:
        info["proposal_filter_pruned"] = int(info.get("proposal_filter_pruned", 0) or 0) + 1
        counts = dict(info.get("proposal_filter_pruned_counts", {}) or {})
        counts[str(reason)] = int(counts.get(str(reason), 0) or 0) + 1
        info["proposal_filter_pruned_counts"] = counts

    def add_candidate(i: int, j: int, dist: float) -> None:
        if not math.isfinite(float(dist)):
            return
        if radius_guard_f > 0.0 and float(dist) > radius_guard_f:
            info["proposal_radius_guard_pruned"] = int(info.get("proposal_radius_guard_pruned", 0) or 0) + 1
            return
        reason = reject_reason(int(i), int(j))
        if reason is not None:
            record_filter(reason)
            return
        per_row[int(i)].append((float(dist), int(j)))

    if str(info["method"]) == "exact_topk":
        D = torch.cdist(X, X_other, p=2)
        info["candidate_checks"] = int(D.numel())
        for i in range(n):
            row = D[i]
            order = torch.argsort(row)
            kept = 0
            for j_t in order.detach().cpu().tolist():
                j = int(j_t)
                add_candidate(i, j, float(row[j].item()))
                if len(per_row[i]) > kept:
                    kept = len(per_row[i])
                if kept >= min(k, n):
                    break
    else:
        proj_count = max(1, int(projection_count))
        window = max(1, int(projection_window))
        if dim <= 0:
            return [set() for _ in range(n)], info
        ar = torch.arange(dim, dtype=X.dtype, device=X.device)
        seen_checks: set[tuple[int, int]] = set()
        for p in range(proj_count):
            if p < dim:
                direction = torch.zeros(dim, dtype=X.dtype, device=X.device)
                direction[p] = 1.0
            else:
                direction = torch.cos((ar + 1.0) * (12.9898 * float(p + 1)) + 78.233)
            direction = direction / torch.linalg.vector_norm(direction).clamp_min(torch.finfo(X.dtype).tiny)
            s = X @ direction
            t = X_other @ direction
            t_sorted, t_order = torch.sort(t)
            positions = torch.searchsorted(t_sorted, s).detach().cpu().tolist()
            for i, pos_raw in enumerate(positions):
                pos = int(pos_raw)
                lo = max(0, pos - window)
                hi = min(n, pos + window + 1)
                for q in range(lo, hi):
                    j = int(t_order[q].item())
                    key = (int(i), int(j))
                    if key in seen_checks:
                        info["proposal_duplicate_checks"] = int(info.get("proposal_duplicate_checks", 0) or 0) + 1
                        continue
                    seen_checks.add(key)
                    diff = X[int(i)] - X_other[int(j)]
                    dist = float(torch.linalg.vector_norm(diff).real.item())
                    info["candidate_checks"] = int(info.get("candidate_checks", 0) or 0) + 1
                    add_candidate(int(i), int(j), dist)

    pair_map: dict[tuple[int, int], tuple[float, int, int]] = {}
    for i, row in enumerate(per_row):
        if not row:
            continue
        row_sorted = sorted(row, key=lambda item: (float(item[0]), int(item[1])))[:k]
        for dist, j in row_sorted:
            if opposed:
                key = (min(int(i), int(j)), max(int(i), int(j)))
            else:
                key = (min(int(i), int(j)), max(int(i), int(j)))
            old = pair_map.get(key)
            if old is None or float(dist) < float(old[0]):
                pair_map[key] = (float(dist), int(i), int(j))

    selected = sorted(pair_map.values(), key=lambda item: (float(item[0]), int(item[1]), int(item[2])))
    info["proposal_pair_count_uncapped"] = int(len(selected))
    if budget_i > 0 and len(selected) > budget_i:
        info["proposal_budget_pruned"] = int(len(selected) - budget_i)
        selected = selected[:budget_i]

    neighbors: list[set[int]] = [set() for _ in range(n)]
    for _dist, i, j in selected:
        neighbors[int(i)].add(int(j))
        if int(i) != int(j):
            neighbors[int(j)].add(int(i))
    info["edge_count"] = int(len(selected))
    return neighbors, info


def _diag_min_update(diag: dict[str, Any], key: str, value: Tensor) -> None:
    vals = value.reshape(-1)
    if vals.numel() == 0:
        return
    vals = vals[torch.isfinite(vals)]
    if vals.numel() == 0:
        return
    val = float(vals.min().real.item())
    old = diag.get(key, None)
    if old is None:
        diag[key] = val
        return
    try:
        old_f = float(old)
    except Exception:
        diag[key] = val
        return
    if not math.isfinite(old_f) or val < old_f:
        diag[key] = val


def _diag_count_add(diag: dict[str, Any], key: str, value: int) -> None:
    diag[key] = int(diag.get(key, 0) or 0) + int(value)


def _diag_method_update(diag: dict[str, Any], key: str, value: Any) -> None:
    value_s = str(value)
    old = diag.get(key, None)
    if old is None:
        diag[key] = value_s
    elif str(old) != value_s:
        diag[key] = "mixed"


def _record_distance_diagnostics(
    diag: dict[str, Any],
    D: Tensor,
    hinges: Sequence[AtomicHingeDescriptor],
    *,
    radius: float,
) -> None:
    n = int(D.shape[0])
    if n < 2:
        return
    pair_mask = torch.triu(torch.ones((n, n), dtype=torch.bool, device=D.device), diagonal=1)
    vals = D[pair_mask]
    vals = vals[torch.isfinite(vals)]
    if vals.numel() == 0:
        return

    _diag_count_add(diag, "coincident_pair_count", int(vals.numel()))
    _diag_min_update(diag, "coincident_min_distance", vals)
    for suffix, scale in (
        ("within_radius", 1.0),
        ("within_10x_radius", 10.0),
        ("within_100x_radius", 100.0),
        ("within_1000x_radius", 1000.0),
    ):
        _diag_count_add(
            diag,
            f"coincident_pairs_{suffix}",
            int((vals <= max(0.0, float(radius) * scale)).sum().item()),
        )

    block_map: dict[Any, int] = {}
    block_ids = []
    next_id = 0
    for h in hinges:
        key = h.block_key
        if key is None:
            block_ids.append(-1)
            continue
        try:
            hash(key)
            map_key = key
        except Exception:
            map_key = repr(key)
        if map_key not in block_map:
            block_map[map_key] = next_id
            next_id += 1
        block_ids.append(block_map[map_key])
    ids = torch.tensor(block_ids, dtype=torch.long, device=D.device)
    known = ids >= 0
    known_pair = known[:, None] & known[None, :]
    same_pair = known_pair & (ids[:, None] == ids[None, :])
    cross_pair = known_pair & (ids[:, None] != ids[None, :])

    for prefix, mask in (("same_block", same_pair), ("cross_block", cross_pair)):
        vals_kind = D[pair_mask & mask]
        vals_kind = vals_kind[torch.isfinite(vals_kind)]
        if vals_kind.numel() == 0:
            continue
        _diag_count_add(diag, f"coincident_{prefix}_pair_count", int(vals_kind.numel()))
        _diag_min_update(diag, f"coincident_{prefix}_min_distance", vals_kind)
        for suffix, scale in (
            ("within_radius", 1.0),
            ("within_10x_radius", 10.0),
            ("within_100x_radius", 100.0),
            ("within_1000x_radius", 1000.0),
        ):
            _diag_count_add(
                diag,
                f"coincident_{prefix}_pairs_{suffix}",
                int((vals_kind <= max(0.0, float(radius) * scale)).sum().item()),
            )


def _upper_pair_from_linear(n: int, k: int) -> tuple[int, int]:
    # Map 0 <= k < n*(n-1)//2 to row-major upper-triangular pair (i, j).
    n_i = max(0, int(n))
    if n_i < 2:
        return 0, 0
    total = n_i * (n_i - 1) // 2
    k_i = min(max(0, int(k)), max(0, total - 1))
    # Solve i * (2n - i - 1) / 2 <= k for the upper-triangle row.
    root = math.sqrt(max(0.0, float((2 * n_i - 1) ** 2 - 8 * k_i)))
    i = int(math.floor((float(2 * n_i - 1) - root) / 2.0))
    i = min(max(0, i), n_i - 2)
    row_start = i * (2 * n_i - i - 1) // 2
    while i > 0 and row_start > k_i:
        i -= 1
        row_start = i * (2 * n_i - i - 1) // 2
    while i < n_i - 2:
        next_start = (i + 1) * (2 * n_i - (i + 1) - 1) // 2
        if next_start > k_i:
            break
        i += 1
        row_start = next_start
    return int(i), int(i + 1 + (k_i - row_start))


def _record_distance_diagnostics_bounded(
    diag: dict[str, Any],
    Y: Tensor,
    hinges: Sequence[AtomicHingeDescriptor],
    *,
    radius: float,
    pair_cap: int = 200_000,
) -> None:
    n = int(Y.shape[0])
    total = n * (n - 1) // 2
    diag["coincident_diagnostic_pair_count_total"] = int(total)
    if total <= 0:
        return
    cap = max(0, int(pair_cap))
    if cap <= 0 or total <= cap:
        D = _pairwise_distances(Y, opposed=False)
        diag["coincident_diagnostic_pairs_sampled"] = False
        diag["coincident_diagnostic_pair_count_inspected"] = int(total)
        _record_distance_diagnostics(diag, D, hinges, radius=radius)
        return

    diag["coincident_diagnostic_pairs_sampled"] = True
    diag["coincident_diagnostic_pair_count_inspected"] = int(cap)
    step = max(1, total // cap)
    values = []
    same_values = []
    cross_values = []

    block_map: dict[Any, int] = {}
    block_ids = []
    next_id = 0
    for h in hinges:
        key = h.block_key
        if key is None:
            block_ids.append(-1)
            continue
        try:
            hash(key)
            map_key = key
        except Exception:
            map_key = repr(key)
        if map_key not in block_map:
            block_map[map_key] = next_id
            next_id += 1
        block_ids.append(block_map[map_key])

    pos = 0
    while len(values) < cap and pos < total:
        i, j = _upper_pair_from_linear(n, int(pos))
        d = float(torch.linalg.vector_norm(Y[int(i)] - Y[int(j)]).real.item())
        values.append(d)
        bi = int(block_ids[int(i)])
        bj = int(block_ids[int(j)])
        if bi >= 0 and bj >= 0:
            if bi == bj:
                same_values.append(d)
            else:
                cross_values.append(d)
        pos += step

    def add_values(prefix: str, vals_raw: list[float]) -> None:
        if not vals_raw:
            return
        vals = torch.tensor(vals_raw, dtype=Y.real.dtype, device=Y.device)
        _diag_count_add(diag, f"{prefix}pair_count", int(vals.numel()))
        _diag_min_update(diag, f"{prefix}min_distance", vals)
        for suffix, scale in (
            ("within_radius", 1.0),
            ("within_10x_radius", 10.0),
            ("within_100x_radius", 100.0),
            ("within_1000x_radius", 1000.0),
        ):
            _diag_count_add(
                diag,
                f"{prefix}pairs_{suffix}",
                int((vals <= max(0.0, float(radius) * scale)).sum().item()),
            )

    add_values("coincident_", values)
    add_values("coincident_same_block_", same_values)
    add_values("coincident_cross_block_", cross_values)


def _greedy_complete_linkage(D: Tensor, radius: float, order: list[int]) -> list[list[int]]:
    clusters: list[list[int]] = []
    for idx in order:
        placed = False
        for cluster in clusters:
            if all(float(D[idx, j].item()) <= float(radius) for j in cluster):
                cluster.append(idx)
                placed = True
                break
        if not placed:
            clusters.append([idx])
    return clusters


def _greedy_complete_linkage_from_neighbors(
    neighbors: Sequence[set[int]],
    order: list[int],
) -> list[list[int]]:
    clusters: list[list[int]] = []
    for idx in order:
        placed = False
        for cluster in clusters:
            if all(int(j) in neighbors[int(idx)] for j in cluster):
                cluster.append(int(idx))
                placed = True
                break
        if not placed:
            clusters.append([int(idx)])
    return clusters


def _as_real_float(value: Any, default: float | None = None) -> float | None:
    try:
        if torch.is_tensor(value):
            if value.numel() == 0:
                return default
            return float(value.detach().reshape(-1)[0].real.item())
        return float(value)
    except Exception:
        return default


def _metadata_tensor(value: Any, *, dtype: torch.dtype, device: torch.device) -> Tensor | None:
    if torch.is_tensor(value):
        return value.detach().to(device=device, dtype=dtype)
    return None


def _geometry_design_rows(geometry: HingeChannelGeometry) -> Tensor | None:
    M = geometry.design_metric
    rows = _metadata_tensor(geometry.metadata.get("design_rows", None), dtype=M.dtype, device=M.device)
    if rows is not None and rows.dim() == 2 and int(rows.shape[1]) == int(M.shape[0]):
        return rows
    rows = _metadata_tensor(geometry.metadata.get("X_aug", None), dtype=M.dtype, device=M.device)
    if rows is not None and rows.dim() == 2 and int(rows.shape[1]) == int(M.shape[0]):
        return rows
    return None


def _geometry_row_weights(geometry: HingeChannelGeometry, n_rows: int | None = None) -> Tensor | None:
    M = geometry.design_metric
    if geometry.metadata.get("geometry_weight_valid", True) is False:
        return None
    w = geometry.row_weights
    if torch.is_tensor(w):
        out = w.detach().to(device=M.device, dtype=M.real.dtype).reshape(-1)
        if n_rows is None or int(out.numel()) == int(n_rows):
            return out.clamp_min(0.0)
    value = geometry.metadata.get("row_weights", None)
    if torch.is_tensor(value):
        out = value.detach().to(device=M.device, dtype=M.real.dtype).reshape(-1)
        if n_rows is None or int(out.numel()) == int(n_rows):
            return out.clamp_min(0.0)
    return None


def _geometry_weight_unavailable_reasons(geometry: HingeChannelGeometry) -> tuple[str, ...]:
    if geometry.metadata.get("geometry_weight_valid", True) is not False:
        return ()
    reason = geometry.metadata.get("geometry_weight_unavailable_reason", "invalid_diagonal_geometry_weight")
    return (str(reason),)


def _normalized_geometry_row_weights(
    geometry: HingeChannelGeometry,
    n_rows: int,
) -> tuple[Tensor | None, tuple[str, ...]]:
    invalid = _geometry_weight_unavailable_reasons(geometry)
    if invalid:
        return None, invalid
    M = geometry.design_metric
    w = _geometry_row_weights(geometry, int(n_rows))
    if w is None:
        w = torch.ones(int(n_rows), dtype=M.real.dtype, device=M.device)
    w = w.to(device=M.device, dtype=M.real.dtype).reshape(-1).clamp_min(0.0)
    total = w.sum()
    tiny = torch.finfo(M.real.dtype).tiny
    if float(total.item()) <= tiny:
        return None, ("zero_geometry_weight",)
    return (w / total.clamp_min(tiny)).contiguous(), ()


def atomic_hinge_activity_from_rows(
    amplitude: Tensor,
    affine: Tensor,
    design_rows: Tensor,
    row_weights: Tensor | None = None,
    *,
    live_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute ``beta_h`` from the tiny weighted atomic-hinge Gram."""

    if not torch.is_tensor(design_rows) or design_rows.dim() != 2:
        return {"beta_h": None, "rank": 0, "unavailable": ("design_rows",)}
    rows = design_rows.detach()
    affine_t = affine.detach().to(device=rows.device, dtype=rows.dtype).reshape(-1)
    if int(rows.shape[1]) != int(affine_t.numel()):
        return {"beta_h": None, "rank": 0, "unavailable": ("affine_dim",)}
    n_rows = int(rows.shape[0])
    if n_rows <= 0:
        return {"beta_h": None, "rank": 0, "unavailable": ("empty_design_rows",)}
    if torch.is_tensor(row_weights):
        w = row_weights.detach().to(device=rows.device, dtype=rows.real.dtype).reshape(-1).clamp_min(0.0)
        if int(w.numel()) != n_rows:
            return {"beta_h": None, "rank": 0, "unavailable": ("row_weights_shape",)}
    else:
        w = torch.ones(n_rows, dtype=rows.real.dtype, device=rows.device)
    total = w.sum()
    tiny = torch.finfo(rows.real.dtype).tiny
    if float(total.item()) <= tiny:
        return {"beta_h": None, "rank": 0, "unavailable": ("zero_geometry_weight",)}
    w = w / total.clamp_min(tiny)
    z = rows @ affine_t
    phi = torch.nn.functional.softplus(z).reshape(-1, 1)
    gate = torch.sigmoid(z).reshape(-1, 1)
    amp = amplitude.detach().to(device=rows.device, dtype=rows.dtype).reshape(())
    J = torch.cat([phi, amp * gate * rows], dim=1)
    G = J.mH @ (w.to(dtype=J.dtype).reshape(-1, 1) * J)
    G = 0.5 * (G + G.mH)
    try:
        evals = torch.linalg.eigvalsh(G).real
    except Exception:
        return {"beta_h": None, "rank": 0, "unavailable": ("gram_eigh",)}
    if int(evals.numel()) == 0:
        return {"beta_h": None, "rank": 0, "unavailable": ("empty_gram",)}
    emax = float(evals.max().clamp_min(0.0).item())
    tol = max(float(live_tol), float(live_tol) * emax)
    keep = evals > tol
    rank = int(torch.count_nonzero(keep).item())
    if rank < int(G.shape[0]):
        beta = 0.0
    else:
        beta = float(evals.min().clamp_min(0.0).sqrt().item())
    return {
        "beta_h": float(beta),
        "rank": int(rank),
        "parameter_count": int(G.shape[0]),
        "gram_eig_min": float(evals.min().item()),
        "gram_eig_max": float(evals.max().item()),
        "unavailable": (),
    }


def atomic_hinge_activity_from_geometry(
    hinge: AtomicHingeDescriptor,
    geometry: HingeChannelGeometry | None,
    *,
    live_tol: float = 1e-12,
) -> dict[str, Any]:
    if geometry is None:
        return {"beta_h": None, "rank": 0, "unavailable": ("geometry",)}
    rows = _geometry_design_rows(geometry)
    if rows is None:
        return {"beta_h": None, "rank": 0, "unavailable": ("design_rows",)}
    weights, reasons = _normalized_geometry_row_weights(geometry, int(rows.shape[0]))
    if weights is None:
        return {"beta_h": None, "rank": 0, "unavailable": tuple(reasons)}
    out = atomic_hinge_activity_from_rows(
        hinge.amplitude,
        hinge.affine,
        rows,
        weights,
        live_tol=float(live_tol),
    )
    out["source"] = "weighted_atomic_gram"
    return out


def _geometry_spectral_stats(
    geometry: HingeChannelGeometry,
    *,
    live_tol: float,
) -> dict[str, float | None]:
    M = 0.5 * (geometry.design_metric + geometry.design_metric.mH)
    if M.numel() == 0:
        return {"ell_max": None, "x_norm_w": None, "live_rank": 0}
    try:
        evals, vecs = torch.linalg.eigh(M)
    except Exception:
        return {"ell_max": None, "x_norm_w": None, "live_rank": 0}
    emax = float(evals.real.max().clamp_min(0.0).item()) if int(evals.numel()) else 0.0
    keep = torch.nonzero(evals.real > max(float(live_tol), float(live_tol) * emax), as_tuple=False).flatten()
    x_norm_w = emax**0.5 if emax > 0.0 else 0.0
    ell_max = _as_real_float(geometry.metadata.get("ell_max", None), None)
    rows = _geometry_design_rows(geometry)
    if ell_max is None and rows is not None and int(keep.numel()) > 0:
        weights, reasons = _normalized_geometry_row_weights(geometry, int(rows.shape[0]))
        if weights is None and not reasons:
            positive = torch.ones(int(rows.shape[0]), dtype=torch.bool, device=rows.device)
        elif weights is None:
            positive = torch.zeros(int(rows.shape[0]), dtype=torch.bool, device=rows.device)
        else:
            positive = weights > 0
        if bool(positive.any().item()):
            live_vecs = vecs.index_select(1, keep)
            live_evals = evals.index_select(0, keep).real.clamp_min(torch.finfo(evals.real.dtype).tiny)
            coords = rows.index_select(0, torch.nonzero(positive, as_tuple=False).flatten()) @ live_vecs
            coords = coords / live_evals.sqrt().to(dtype=coords.dtype).reshape(1, -1)
            ell_max = float(torch.linalg.vector_norm(coords, dim=1).real.max().item())
    return {
        "ell_max": ell_max,
        "x_norm_w": x_norm_w,
        "live_rank": int(keep.numel()),
    }


def _activity_failure_kind(
    hinge: AtomicHingeDescriptor,
    geometry: HingeChannelGeometry | None,
    *,
    amplitude_floor: float,
    gate_saturation_tol: float,
) -> str | None:
    amp = abs(float(hinge.amplitude.detach().reshape(()).real.item()))
    if amp < float(amplitude_floor):
        return "tiny_amplitude"
    if geometry is None:
        return None
    rows = _geometry_design_rows(geometry)
    if rows is None:
        return None
    try:
        z = (rows @ hinge.affine.to(device=rows.device, dtype=rows.dtype).reshape(-1)).real
        gate = torch.sigmoid(z)
    except Exception:
        return None
    tol = max(float(gate_saturation_tol), 0.0)
    if bool((gate <= tol).all().item()):
        return "negative_saturation"
    if bool((gate >= 1.0 - tol).all().item()):
        return "positive_saturation"
    return None


def _cluster_spread(Y: Tensor, members_local: Sequence[int]) -> tuple[float, float]:
    if len(members_local) <= 1:
        return 0.0, 0.0
    max_pair = 0.0
    for pos, i in enumerate(members_local):
        for j in members_local[pos + 1 :]:
            max_pair = max(max_pair, float(torch.linalg.vector_norm(Y[int(i)] - Y[int(j)]).real.item()))
    centroid = Y[list(members_local)].mean(dim=0)
    radius = max(float(torch.linalg.vector_norm(Y[int(i)] - centroid).real.item()) for i in members_local)
    return float(radius), float(max_pair)


def _cluster_threshold_metadata(
    member_hinges: Sequence[AtomicHingeDescriptor],
    geometry: HingeChannelGeometry,
    *,
    radius: float,
    live_tol: float,
    theta_target: float | None,
) -> dict[str, Any]:
    stats = _geometry_spectral_stats(geometry, live_tol=live_tol)
    activity_infos = [
        atomic_hinge_activity_from_geometry(h, geometry, live_tol=float(live_tol))
        for h in member_hinges
    ]
    computed_beta = [
        _as_real_float(info.get("beta_h", None), None)
        for info in activity_infos
        if not tuple(info.get("unavailable", ()) or ())
    ]
    if len(computed_beta) == len(member_hinges):
        beta_vals = computed_beta
        beta_source = "weighted_atomic_gram"
    else:
        beta_vals = [
            _as_real_float(h.metadata.get("block_activity_floor", h.metadata.get("beta_C", None)), None)
            for h in member_hinges
        ]
        beta_source = "metadata_fallback"
    beta_live = [float(v) for v in beta_vals if v is not None and float(v) >= 0.0]
    beta_c = min(beta_live) if beta_live else None
    a_max = max((abs(float(h.amplitude.detach().reshape(()).real.item())) for h in member_hinges), default=0.0)
    k = max(1, len(member_hinges))
    x_norm_w = stats.get("x_norm_w", None)
    c_c = None
    if x_norm_w is not None:
        c_c = (float(k) ** 0.5) * (1.0 + (0.25 * float(a_max) * float(x_norm_w)) ** 2) ** 0.5
    ell_max = stats.get("ell_max", None)
    bound = None
    threshold_pass = None
    unavailable = []
    if theta_target is not None and float(theta_target) > 0.0:
        for info in activity_infos:
            for reason in tuple(info.get("unavailable", ()) or ()):
                if str(reason) not in unavailable:
                    unavailable.append(str(reason))
        if c_c is None:
            unavailable.append("c_C")
        if ell_max is None:
            unavailable.append("ell_max")
        if beta_c is None:
            unavailable.append("beta_C")
        if not unavailable and beta_c <= 0.0:
            bound = float("inf")
            threshold_pass = False
        elif not unavailable:
            bound = float(c_c) * float(ell_max) * float(radius) / max(float(beta_c), torch.finfo(geometry.design_metric.real.dtype).tiny)
            threshold_pass = bool(bound <= float(theta_target) ** 0.5)
    return {
        "local_radius": float(radius),
        "ell_max": None if ell_max is None else float(ell_max),
        "x_norm_w": None if x_norm_w is None else float(x_norm_w),
        "beta_C": None if beta_c is None else float(beta_c),
        "beta_C_source": beta_source,
        "a_max": float(a_max),
        "c_C": None if c_c is None else float(c_c),
        "theta_target": None if theta_target is None else float(theta_target),
        "radius_threshold_value": None if bound is None else float(bound),
        "radius_threshold_pass": threshold_pass,
        "radius_threshold_unavailable": tuple(unavailable),
        "live_rank": int(stats.get("live_rank", 0) or 0),
    }


def opposed_softplus_near_bound_diagnostics(
    h0: AtomicHingeDescriptor,
    h1: AtomicHingeDescriptor,
    geometry: HingeChannelGeometry | None,
    *,
    live_tol: float = 1e-12,
    amplitude_floor: float = 0.0,
) -> dict[str, Any]:
    """Evaluate the design-note near-opposed residual bound for one hinge pair.

    The helper uses the same weighted atomic Gram convention as activity
    filtering and returns diagnostics only; proposal generation and
    certification remain responsible for accepting a coarse vector.
    """

    if geometry is None:
        return {"bound_available": False, "reason": "geometry"}
    rows = _geometry_design_rows(geometry)
    if rows is None:
        return {"bound_available": False, "reason": "design_rows"}
    weights, reasons = _normalized_geometry_row_weights(geometry, int(rows.shape[0]))
    if weights is None:
        return {
            "bound_available": False,
            "reason": "row_weights",
            "unavailable": tuple(reasons),
        }
    dtype = rows.dtype
    device = rows.device
    aff0 = h0.affine.detach().to(device=device, dtype=dtype).reshape(-1)
    aff1 = h1.affine.detach().to(device=device, dtype=dtype).reshape(-1)
    if int(aff0.numel()) != int(aff1.numel()) or int(rows.shape[1]) != int(aff0.numel()):
        return {"bound_available": False, "reason": "affine_dim"}
    a0 = h0.amplitude.detach().to(device=device, dtype=dtype).reshape(())
    a1 = h1.amplitude.detach().to(device=device, dtype=dtype).reshape(())
    amp0 = abs(float(a0.real.item()))
    amp1 = abs(float(a1.real.item()))
    if min(amp0, amp1) <= max(0.0, float(amplitude_floor)):
        return {
            "bound_available": False,
            "reason": "inactive_amplitude",
            "amplitude_min": float(min(amp0, amp1)),
        }
    activity0 = atomic_hinge_activity_from_geometry(h0, geometry, live_tol=float(live_tol))
    activity1 = atomic_hinge_activity_from_geometry(h1, geometry, live_tol=float(live_tol))
    unavailable = list(activity0.get("unavailable", ()) or ()) + list(activity1.get("unavailable", ()) or ())
    beta0 = _as_real_float(activity0.get("beta_h", None), None)
    beta1 = _as_real_float(activity1.get("beta_h", None), None)
    if unavailable:
        return {
            "bound_available": False,
            "reason": "activity_unavailable",
            "unavailable": tuple(str(x) for x in unavailable),
        }
    if beta0 is None or beta1 is None or min(float(beta0), float(beta1)) <= 0.0:
        return {
            "bound_available": False,
            "reason": "rank_deficient",
            "beta_h": None if beta0 is None else float(beta0),
            "beta_j": None if beta1 is None else float(beta1),
        }
    beta_hj = min(float(beta0), float(beta1))

    def atomic_jacobian(amplitude: Tensor, affine: Tensor) -> Tensor:
        z = rows @ affine.reshape(-1)
        phi = torch.nn.functional.softplus(z).reshape(-1, 1)
        gate = torch.sigmoid(z).reshape(-1, 1)
        return torch.cat([phi, amplitude.reshape(()) * gate * rows], dim=1)

    J0 = atomic_jacobian(a0, aff0)
    J1 = atomic_jacobian(a1, aff1)
    amp_prod = a0 * a1
    v0 = torch.cat([amp_prod.reshape(1), (-a1 * aff0).reshape(-1)], dim=0)
    v1 = torch.cat([(-amp_prod).reshape(1), (-a0 * aff0).reshape(-1)], dim=0)
    Jv0 = J0 @ v0
    Jv1 = J1 @ v1
    w = weights.to(device=device, dtype=Jv0.real.dtype).reshape(-1)
    num = torch.sum(w.to(dtype=Jv0.dtype) * (Jv0 + Jv1).conj() * (Jv0 + Jv1)).real
    den = (
        torch.sum(w.to(dtype=Jv0.dtype) * Jv0.conj() * Jv0).real
        + torch.sum(w.to(dtype=Jv1.dtype) * Jv1.conj() * Jv1).real
    )
    den_f = float(den.item())
    if den_f <= torch.finfo(den.dtype).tiny:
        return {"bound_available": False, "reason": "zero_atomic_norm"}
    lhs = float((num / den.clamp_min(torch.finfo(den.dtype).tiny)).item())
    M = 0.5 * (geometry.design_metric.to(device=device, dtype=dtype) + geometry.design_metric.to(device=device, dtype=dtype).mH)
    delta_vec = aff0 + aff1
    delta2 = torch.sum(delta_vec.conj() * (M @ delta_vec)).real.clamp_min(0.0)
    delta = float(delta2.sqrt().item())
    stats = _geometry_spectral_stats(geometry, live_tol=float(live_tol))
    x_norm_w = float(stats.get("x_norm_w", 0.0) or 0.0)
    c_star = (1.0 + (0.25 * max(amp0, amp1) * x_norm_w) ** 2) ** 0.5
    rhs = float(delta2.item()) * (1.0 + c_star + 0.25 * delta) ** 2 / (2.0 * beta_hj * beta_hj)
    tol = max(float(live_tol), float(live_tol) * max(1.0, abs(lhs), abs(rhs)))
    return {
        "bound_available": True,
        "reason": None,
        "lhs_ratio": float(lhs),
        "rhs_bound": float(rhs),
        "bound_pass": bool(lhs <= rhs + tol),
        "delta_opp": float(delta),
        "c_star": float(c_star),
        "beta_hj": float(beta_hj),
        "beta_h": float(beta0),
        "beta_j": float(beta1),
        "x_norm_w": float(x_norm_w),
    }


def _threshold_accept(metadata: Mapping[str, Any]) -> bool:
    status = metadata.get("radius_threshold_pass", None)
    return status is not False


def _merge_diagnostic_counts(target: dict[str, Any], key: str, value: str) -> None:
    counts = dict(target.get(key, {}) or {})
    counts[value] = int(counts.get(value, 0) or 0) + 1
    target[key] = counts


def detect_collision_clusters(
    hinges: Sequence[AtomicHingeDescriptor],
    geometries: Mapping[Any, HingeChannelGeometry],
    *,
    radius: float,
    live_tol: float = 1e-12,
    activity_floor: float = 0.0,
    amplitude_floor: float = 0.0,
    opposed_enable: bool = True,
    theta_target: float | None = None,
    gate_saturation_tol: float = 1e-8,
    diagnostic_pair_cap: int = 200_000,
    neighbor_chunk_size: int = 1024,
    neighbor_max_grid_dim: int = 8,
    neighbor_max_grid_cells: int = 6561,
    proposal_enable: bool = False,
    proposal_topk: int = 8,
    proposal_budget: int = 0,
    proposal_exact_nmax: int = 256,
    proposal_projection_count: int = 4,
    proposal_projection_window: int = 16,
    proposal_radius_guard: float = 0.0,
    proposal_pair_policy: str = "all",
    proposal_hard_indices: Tensor | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[list[CollisionCluster], list[tuple[CollisionCluster, CollisionCluster]]]:
    """Detect deterministic radius-bounded coincident clusters and mirror pairs."""

    radius_f = max(0.0, float(radius))
    diag = diagnostics if diagnostics is not None else {}
    diag["input_hinge_count"] = int(len(hinges))
    usable = []
    for i, h in enumerate(hinges):
        geometry = geometries.get(h.channel_key)
        if not bool(h.active):
            _merge_diagnostic_counts(diag, "activity_failure_counts", "inactive")
            continue
        failure = _activity_failure_kind(
            h,
            geometry,
            amplitude_floor=float(amplitude_floor),
            gate_saturation_tol=float(gate_saturation_tol),
        )
        amp = abs(float(h.amplitude.detach().real.item()))
        if amp < float(amplitude_floor):
            _merge_diagnostic_counts(diag, "activity_failure_counts", failure or "tiny_amplitude")
            continue
        activity = atomic_hinge_activity_from_geometry(h, geometry, live_tol=float(live_tol))
        if tuple(activity.get("unavailable", ()) or ()):
            block_floor = _as_real_float(h.metadata.get("block_activity_floor", float("inf")), float("inf"))
            _merge_diagnostic_counts(diag, "activity_source_counts", "metadata_fallback")
        else:
            block_floor = _as_real_float(activity.get("beta_h", None), 0.0)
            _merge_diagnostic_counts(diag, "activity_source_counts", "weighted_atomic_gram")
        if block_floor is not None and block_floor < float(activity_floor):
            _merge_diagnostic_counts(diag, "activity_failure_counts", failure or "low_activity_floor")
            continue
        usable.append((i, h))
    diag["usable_hinge_count"] = int(len(usable))
    by_channel: dict[Any, list[tuple[int, AtomicHingeDescriptor]]] = {}
    for item in usable:
        by_channel.setdefault(item[1].channel_key, []).append(item)

    coincident: list[CollisionCluster] = []
    mirror_pairs: list[tuple[CollisionCluster, CollisionCluster]] = []
    diag["coincident_threshold_rejected"] = 0
    diag["opposed_threshold_rejected"] = 0
    diag["opposed_duplicate_pair_suppressed"] = 0
    diag["opposed_self_mirror_suppressed"] = 0
    diag["collision_proposal_enable"] = bool(proposal_enable)
    diag["collision_proposal_pair_policy"] = str(proposal_pair_policy or "all")
    diag["collision_proposal_topk"] = max(0, int(proposal_topk))
    diag["collision_proposal_budget"] = max(0, int(proposal_budget))
    diag["collision_proposal_exact_nmax"] = max(0, int(proposal_exact_nmax))
    diag["collision_proposal_projection_count"] = max(0, int(proposal_projection_count))
    diag["collision_proposal_projection_window"] = max(0, int(proposal_projection_window))
    diag["collision_proposal_radius_guard"] = max(0.0, float(proposal_radius_guard))
    for key in (
        "coincident_pair_count",
        "coincident_pairs_within_radius",
        "coincident_pairs_within_10x_radius",
        "coincident_pairs_within_100x_radius",
        "coincident_pairs_within_1000x_radius",
        "coincident_same_block_pair_count",
        "coincident_same_block_pairs_within_radius",
        "coincident_same_block_pairs_within_10x_radius",
        "coincident_same_block_pairs_within_100x_radius",
        "coincident_same_block_pairs_within_1000x_radius",
        "coincident_cross_block_pair_count",
        "coincident_cross_block_pairs_within_radius",
        "coincident_cross_block_pairs_within_10x_radius",
        "coincident_cross_block_pairs_within_100x_radius",
        "coincident_cross_block_pairs_within_1000x_radius",
        "coincident_proposal_pair_count_uncapped",
        "coincident_proposal_budget_pruned",
        "coincident_proposal_radius_guard_pruned",
        "coincident_proposal_filter_pruned",
        "coincident_proposal_duplicate_checks",
        "coincident_radius_guard_rejected",
        "opposed_proposal_pair_count_uncapped",
        "opposed_proposal_budget_pruned",
        "opposed_proposal_radius_guard_pruned",
        "opposed_proposal_filter_pruned",
        "opposed_proposal_duplicate_checks",
    ):
        diag[key] = 0
    for key in (
        "coincident_min_distance",
        "coincident_same_block_min_distance",
        "coincident_cross_block_min_distance",
    ):
        diag[key] = None
    for channel_key, items in sorted(by_channel.items(), key=lambda kv: str(kv[0])):
        geometry = geometries.get(channel_key)
        if geometry is None or len(items) < 2:
            continue
        global_indices = [i for i, _h in items]
        local_hinges = [h for _i, h in items]
        Y = whitened_affines(local_hinges, geometry, live_tol=live_tol)
        if Y.numel() == 0:
            continue
        order = sorted(range(len(local_hinges)), key=lambda j: str(local_hinges[j].key))
        hard_set: set[int] = set()
        if torch.is_tensor(proposal_hard_indices) and proposal_hard_indices.numel() > 0:
            hard_set = {int(v) for v in proposal_hard_indices.detach().cpu().reshape(-1).tolist()}
        policy = str(proposal_pair_policy or "all").lower()

        def local_pair_filter(i: int, j: int) -> str | None:
            hi = local_hinges[int(i)]
            hj = local_hinges[int(j)]
            if policy in {"cross_block", "full", "full_space"}:
                if hi.block_key is not None and hj.block_key is not None and hi.block_key == hj.block_key:
                    return "same_block"
            elif policy in {"hard_schur", "schur"} and hard_set:
                idx_i = {int(v) for v in hi.parameter_indices.detach().cpu().reshape(-1).tolist()}
                idx_j = {int(v) for v in hj.parameter_indices.detach().cpu().reshape(-1).tolist()}
                if idx_i and idx_j and idx_i.issubset(hard_set) and idx_j.issubset(hard_set):
                    return "inside_hard"
            return None

        proposal_guard = max(0.0, float(proposal_radius_guard))
        if bool(proposal_enable) and proposal_guard <= 0.0:
            # Budgeted proposals must stay within the collision radius even in
            # theta-target mode: unbounded top-k edges let complete linkage
            # merge genuine tight pairs into sprawling clusters whose radius
            # then fails the theta threshold, destroying recall.  The theta
            # check remains the downstream cluster certifier; this guard only
            # keeps the proposal graph consistent with the radius-scan path.
            proposal_guard = radius_f

        if bool(proposal_enable):
            plus_neighbors, plus_info = _budgeted_neighbor_sets(
                Y,
                opposed=False,
                topk=int(proposal_topk),
                budget=int(proposal_budget),
                exact_nmax=int(proposal_exact_nmax),
                projection_count=int(proposal_projection_count),
                projection_window=int(proposal_projection_window),
                radius_guard=float(proposal_guard),
                pair_filter=local_pair_filter,
            )
        else:
            plus_neighbors, plus_info = _radius_neighbor_sets(
                Y,
                radius_f,
                opposed=False,
                chunk_size=int(neighbor_chunk_size),
                max_grid_dim=int(neighbor_max_grid_dim),
                max_grid_neighbor_cells=int(neighbor_max_grid_cells),
            )
        _diag_method_update(diag, "coincident_neighbor_search_method", plus_info.get("method", "unknown"))
        _diag_count_add(diag, "coincident_neighbor_candidate_checks", int(plus_info.get("candidate_checks", 0) or 0))
        _diag_count_add(diag, "coincident_neighbor_edge_count", int(plus_info.get("edge_count", 0) or 0))
        for raw, out in (
            ("proposal_pair_count_uncapped", "coincident_proposal_pair_count_uncapped"),
            ("proposal_budget_pruned", "coincident_proposal_budget_pruned"),
            ("proposal_radius_guard_pruned", "coincident_proposal_radius_guard_pruned"),
            ("proposal_filter_pruned", "coincident_proposal_filter_pruned"),
            ("proposal_duplicate_checks", "coincident_proposal_duplicate_checks"),
        ):
            _diag_count_add(diag, out, int(plus_info.get(raw, 0) or 0))
        if plus_info.get("proposal_filter_pruned_counts", None):
            counts = dict(diag.get("coincident_proposal_filter_pruned_counts", {}) or {})
            for reason, value in dict(plus_info.get("proposal_filter_pruned_counts", {}) or {}).items():
                counts[str(reason)] = int(counts.get(str(reason), 0) or 0) + int(value)
            diag["coincident_proposal_filter_pruned_counts"] = counts
        _record_distance_diagnostics_bounded(
            diag,
            Y,
            local_hinges,
            radius=radius_f,
            pair_cap=int(diagnostic_pair_cap),
        )
        plus_groups = _greedy_complete_linkage_from_neighbors(plus_neighbors, order)
        for members_local in plus_groups:
            if len(members_local) < 2:
                continue
            rad, max_pair = _cluster_spread(Y, members_local)
            if bool(proposal_enable) and (theta_target is None or float(theta_target) <= 0.0) and float(max_pair) > radius_f:
                _diag_count_add(diag, "coincident_radius_guard_rejected", 1)
                continue
            member_hinges = [local_hinges[i] for i in members_local]
            threshold_md = _cluster_threshold_metadata(
                member_hinges,
                geometry,
                radius=float(rad),
                live_tol=float(live_tol),
                theta_target=theta_target,
            )
            if not _threshold_accept(threshold_md):
                diag["coincident_threshold_rejected"] = int(diag["coincident_threshold_rejected"]) + 1
                continue
            exact_duplicate = bool(float(max_pair) <= 0.0)
            coincident.append(
                CollisionCluster(
                    kind="coincident",
                    channel_key=channel_key,
                    members=tuple(h.key for h in member_hinges),
                    member_indices=tuple(global_indices[i] for i in members_local),
                    radius=float(rad),
                    max_pair_distance=float(max_pair),
                    activity_floor=float(activity_floor),
                    amplitude_floor=float(amplitude_floor),
                    metadata={
                        "complete_linkage_radius": radius_f,
                        "exact_duplicate": exact_duplicate,
                        "duplicate_action": "merge_or_prune" if exact_duplicate else None,
                        **threshold_md,
                    },
                )
            )
        if opposed_enable:
            if bool(proposal_enable):
                opposed_neighbors, opposed_info = _budgeted_neighbor_sets(
                    Y,
                    opposed=True,
                    topk=int(proposal_topk),
                    budget=int(proposal_budget),
                    exact_nmax=int(proposal_exact_nmax),
                    projection_count=int(proposal_projection_count),
                    projection_window=int(proposal_projection_window),
                    radius_guard=float(proposal_guard),
                    pair_filter=local_pair_filter,
                )
            else:
                opposed_neighbors, opposed_info = _radius_neighbor_sets(
                    Y,
                    radius_f,
                    opposed=True,
                    chunk_size=int(neighbor_chunk_size),
                    max_grid_dim=int(neighbor_max_grid_dim),
                    max_grid_neighbor_cells=int(neighbor_max_grid_cells),
                )
            _diag_method_update(diag, "opposed_neighbor_search_method", opposed_info.get("method", "unknown"))
            _diag_count_add(diag, "opposed_neighbor_candidate_checks", int(opposed_info.get("candidate_checks", 0) or 0))
            _diag_count_add(diag, "opposed_neighbor_edge_count", int(opposed_info.get("edge_count", 0) or 0))
            for raw, out in (
                ("proposal_pair_count_uncapped", "opposed_proposal_pair_count_uncapped"),
                ("proposal_budget_pruned", "opposed_proposal_budget_pruned"),
                ("proposal_radius_guard_pruned", "opposed_proposal_radius_guard_pruned"),
                ("proposal_filter_pruned", "opposed_proposal_filter_pruned"),
                ("proposal_duplicate_checks", "opposed_proposal_duplicate_checks"),
            ):
                _diag_count_add(diag, out, int(opposed_info.get(raw, 0) or 0))
            if opposed_info.get("proposal_filter_pruned_counts", None):
                counts = dict(diag.get("opposed_proposal_filter_pruned_counts", {}) or {})
                for reason, value in dict(opposed_info.get("proposal_filter_pruned_counts", {}) or {}).items():
                    counts[str(reason)] = int(counts.get(str(reason), 0) or 0) + int(value)
                diag["opposed_proposal_filter_pruned_counts"] = counts
            group_by_local = {
                int(member): int(group_id)
                for group_id, members in enumerate(plus_groups)
                for member in members
            }
            candidate_group_pairs: set[tuple[int, int]] = set()
            group_pair_checks = 0
            for group_id, plus_local_raw in enumerate(plus_groups):
                plus_local = [int(i) for i in plus_local_raw]
                if not plus_local:
                    continue
                possible: set[int] | None = None
                for i in plus_local:
                    mids = {
                        int(group_by_local[int(j)])
                        for j in opposed_neighbors[int(i)]
                        if int(j) in group_by_local
                    }
                    possible = mids if possible is None else possible.intersection(mids)
                    if not possible:
                        break
                for mirror_group_id in sorted(possible or ()):
                    minus_local = [int(i) for i in plus_groups[int(mirror_group_id)]]
                    if not minus_local:
                        continue
                    group_pair_checks += 1
                    if all(int(j) in opposed_neighbors[int(i)] for i in plus_local for j in minus_local):
                        candidate_group_pairs.add((int(group_id), int(mirror_group_id)))
            _diag_count_add(diag, "opposed_mirror_group_pair_checks", int(group_pair_checks))

            emitted_pairs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
            for group_id, mirror_group_id in sorted(candidate_group_pairs):
                plus_local = sorted(int(i) for i in plus_groups[int(group_id)])
                minus_local = sorted(int(i) for i in plus_groups[int(mirror_group_id)])
                overlap = set(plus_local).intersection(minus_local)
                if overlap:
                    diag["opposed_self_mirror_suppressed"] = int(diag["opposed_self_mirror_suppressed"]) + len(overlap)
                    plus_local = [i for i in plus_local if i not in overlap]
                    minus_local = [i for i in minus_local if i not in overlap]
                if not plus_local or not minus_local:
                    continue
                plus_global = tuple(global_indices[i] for i in plus_local)
                minus_global = tuple(global_indices[i] for i in minus_local)
                pair_key = tuple(sorted((tuple(sorted(plus_global)), tuple(sorted(minus_global)))))
                if pair_key in emitted_pairs:
                    diag["opposed_duplicate_pair_suppressed"] = int(diag["opposed_duplicate_pair_suppressed"]) + 1
                    continue
                emitted_pairs.add(pair_key)
                plus_hinges = [local_hinges[i] for i in plus_local]
                minus_hinges = [local_hinges[i] for i in minus_local]
                plus_rad, plus_pair = _cluster_spread(Y, plus_local)
                minus_rad, minus_pair = _cluster_spread(Y, minus_local)
                max_mirror = max(float(torch.linalg.vector_norm(Y[i] + Y[j]).real.item()) for i in plus_local for j in minus_local)
                if max_mirror > radius_f:
                    continue
                threshold_radius = max(float(plus_rad), float(minus_rad), float(max_mirror))
                threshold_md = _cluster_threshold_metadata(
                    plus_hinges + minus_hinges,
                    geometry,
                    radius=threshold_radius,
                    live_tol=float(live_tol),
                    theta_target=theta_target,
                )
                if not _threshold_accept(threshold_md):
                    diag["opposed_threshold_rejected"] = int(diag["opposed_threshold_rejected"]) + 1
                    continue
                mirror_md = {
                    "mirror_distance": float(max_mirror),
                    "signed_augmented": True,
                    "direct_mirror_search": True,
                    "mirror_complete_linkage_radius": radius_f,
                    **threshold_md,
                }
                exact_mirror = bool(max(float(plus_pair), float(minus_pair), float(max_mirror)) <= 0.0)
                c_plus = CollisionCluster(
                    kind="opposed_cluster",
                    channel_key=channel_key,
                    members=tuple(h.key for h in plus_hinges),
                    member_indices=plus_global,
                    radius=float(max(plus_rad, max_mirror)),
                    max_pair_distance=float(plus_pair),
                    activity_floor=float(activity_floor),
                    amplitude_floor=float(amplitude_floor),
                    metadata={
                        "complete_linkage_radius": radius_f,
                        "exact_mirror": exact_mirror,
                        "duplicate_action": "merge_or_prune" if exact_mirror else None,
                        **mirror_md,
                    },
                )
                c_minus = CollisionCluster(
                    kind="opposed_cluster",
                    channel_key=channel_key,
                    members=tuple(h.key for h in minus_hinges),
                    member_indices=minus_global,
                    radius=float(max(minus_rad, max_mirror)),
                    max_pair_distance=float(minus_pair),
                    activity_floor=float(activity_floor),
                    amplitude_floor=float(amplitude_floor),
                    metadata={
                        "complete_linkage_radius": radius_f,
                        "exact_mirror": exact_mirror,
                        "duplicate_action": "merge_or_prune" if exact_mirror else None,
                        **mirror_md,
                    },
                )
                mirror_pairs.append((c_plus, c_minus))
    diag["coincident_cluster_count"] = int(len(coincident))
    diag["opposed_pair_count"] = int(len(mirror_pairs))
    return coincident, mirror_pairs


def _empty_candidate_set(n_parameters: int, *, dtype: torch.dtype, device: torch.device, diagnostics: dict[str, Any]) -> CollisionCandidateSet:
    return CollisionCandidateSet(
        Z=torch.zeros(n_parameters, 0, dtype=dtype, device=device),
        columns=(),
        diagnostics=diagnostics,
    )


def _append_column(
    cols: list[CollisionCandidateColumn],
    vec: Tensor,
    *,
    source_kind: str,
    tail: str,
    cluster_keys: tuple[Any, ...],
    support_indices: tuple[int, ...],
    radius: float,
    exact: bool,
    metadata: dict[str, Any],
) -> None:
    if not bool(torch.isfinite(vec).all().item()):
        return
    if float(torch.linalg.vector_norm(vec).real.item()) <= 0.0:
        return
    cols.append(
        CollisionCandidateColumn(
            vector=vec,
            source_kind=source_kind,
            tail=tail,
            cluster_keys=cluster_keys,
            support_indices=support_indices,
            radius=float(radius),
            exact=bool(exact),
            metadata=metadata,
        )
    )


def _candidate_source_priority(source_kind: str) -> int:
    priority = {
        "opposed_softplus": 0,
        "coincident_lower_amplitude": 1,
        "coincident_lower_affine": 2,
        "coincident_upper_collective": 3,
    }
    return int(priority.get(str(source_kind), 99))


def _candidate_tail_priority(tail: str) -> int:
    if str(tail) == "lower":
        return 0
    if str(tail) == "upper":
        return 1
    return 2


def _rank_cap_collision_columns(
    cols: list[CollisionCandidateColumn],
    rank_cap: int | None,
    diagnostics: dict[str, Any],
) -> list[CollisionCandidateColumn]:
    raw = int(len(cols))
    diagnostics["candidate_rank_uncapped"] = raw
    diagnostics["lower_candidate_rank_uncapped"] = int(sum(1 for c in cols if c.tail == "lower"))
    diagnostics["upper_candidate_rank_uncapped"] = int(sum(1 for c in cols if c.tail == "upper"))
    cap = 0
    if rank_cap is not None:
        try:
            cap = max(0, int(rank_cap))
        except Exception:
            cap = 0
    diagnostics["candidate_rank_cap"] = int(cap)
    diagnostics["candidate_rank_cap_pruned"] = 0
    diagnostics["candidate_rank_cap_applied_before_stack"] = True
    diagnostics["lower_candidate_rank_cap_kept"] = int(diagnostics["lower_candidate_rank_uncapped"])
    diagnostics["upper_candidate_rank_cap_kept"] = int(diagnostics["upper_candidate_rank_uncapped"])
    if cap <= 0 or raw <= cap:
        return cols

    def sort_key(item: tuple[int, CollisionCandidateColumn]) -> tuple[int, int, float, int, str, int]:
        pos, col = item
        radius = float(col.radius)
        if not math.isfinite(radius):
            radius = float("inf")
        return (
            _candidate_tail_priority(col.tail),
            _candidate_source_priority(col.source_kind),
            radius,
            int(len(col.support_indices)),
            repr(col.cluster_keys),
            int(pos),
        )

    selected = sorted(enumerate(cols), key=sort_key)[:cap]
    selected_ids = {int(pos) for pos, _ in selected}
    capped = [col for pos, col in enumerate(cols) if int(pos) in selected_ids]
    diagnostics["candidate_rank_cap_pruned"] = int(raw - len(capped))
    diagnostics["lower_candidate_rank_cap_kept"] = int(sum(1 for c in capped if c.tail == "lower"))
    diagnostics["upper_candidate_rank_cap_kept"] = int(sum(1 for c in capped if c.tail == "upper"))
    return capped


def build_collision_candidates(
    hinges: Sequence[AtomicHingeDescriptor],
    coincident_clusters: Sequence[CollisionCluster],
    mirror_pairs: Sequence[tuple[CollisionCluster, CollisionCluster]],
    *,
    n_parameters: int,
    lower_enable: bool = True,
    upper_enable: bool = False,
    opposed_enable: bool = True,
    amplitude_floor: float = 1e-12,
    suppress_same_block: bool = True,
    exact_duplicate_policy: str = "mark",
    exact_tol: float = 0.0,
    rank_cap: int | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> CollisionCandidateSet:
    """Construct analytic collision candidate columns in parameter coordinates."""

    if dtype is None:
        dtype = hinges[0].affine.dtype if hinges else torch.float64
    if device is None:
        device = hinges[0].affine.device if hinges else torch.device("cpu")
    diagnostics: dict[str, Any] = {
        "coincident_cluster_count": int(len(coincident_clusters)),
        "opposed_pair_count": int(len(mirror_pairs)),
        "same_block_suppressed": 0,
        "exact_duplicate_marked": 0,
        "exact_duplicate_pruned": 0,
        "exact_opposed_marked": 0,
        "exact_opposed_pruned": 0,
        "exact_gauge_pruned": 0,
        "exact_gauge_pruned_reason": None,
        "exact_duplicate_policy": str(exact_duplicate_policy),
    }
    if not hinges:
        return _empty_candidate_set(n_parameters, dtype=dtype, device=device, diagnostics=diagnostics)

    cols: list[CollisionCandidateColumn] = []
    hinge_by_index = {i: h for i, h in enumerate(hinges)}

    def same_block(member_indices: Sequence[int]) -> bool:
        keys = {hinge_by_index[int(i)].block_key for i in member_indices}
        if any(key is None for key in keys):
            return False
        return len(keys) == 1

    for cluster in coincident_clusters:
        member_indices = tuple(int(i) for i in cluster.member_indices)
        if len(member_indices) < 2:
            continue
        if suppress_same_block and same_block(member_indices):
            diagnostics["same_block_suppressed"] = int(diagnostics["same_block_suppressed"]) + 1
            continue
        member_hinges = [hinge_by_index[i] for i in member_indices]
        k = len(member_hinges)
        p = int(member_hinges[0].parameter_count)
        if any(int(h.parameter_count) != p for h in member_hinges):
            continue
        exact = float(cluster.max_pair_distance) <= float(exact_tol)
        duplicate_md = {
            "exact_duplicate": bool(exact),
            "duplicate_action": "merge_or_prune" if exact else None,
        }
        if exact:
            if str(exact_duplicate_policy).lower() in {"prune", "skip", "drop"}:
                diagnostics["exact_duplicate_pruned"] = int(diagnostics["exact_duplicate_pruned"]) + 1
                diagnostics["exact_gauge_pruned"] = int(diagnostics["exact_gauge_pruned"]) + 1
                diagnostics["exact_gauge_pruned_reason"] = "exact_duplicate_gauge_redundant"
                continue
            diagnostics["exact_duplicate_marked"] = int(diagnostics["exact_duplicate_marked"]) + 1
        a_vec = torch.stack([h.amplitude.to(device=device, dtype=dtype).reshape(()) for h in member_hinges])
        if lower_enable:
            N1 = _nullspace_row(torch.ones(k, dtype=dtype, device=device))
            Na = _nullspace_row(a_vec)
            for col in range(int(N1.shape[1])):
                v = torch.zeros(n_parameters, dtype=dtype, device=device)
                for row, h in enumerate(member_hinges):
                    idx = h.parameter_indices.to(device=device, dtype=torch.long)
                    v[int(idx[0].item())] = N1[row, col]
                _append_column(
                    cols,
                    v,
                    source_kind="coincident_lower_amplitude",
                    tail="lower",
                    cluster_keys=tuple(cluster.members),
                    support_indices=member_indices,
                    radius=float(cluster.radius),
                    exact=exact,
                    metadata={"channel_key": cluster.channel_key, "coordinate": "amplitude", **duplicate_md},
                )
            for affine_coord in range(p - 1):
                for col in range(int(Na.shape[1])):
                    v = torch.zeros(n_parameters, dtype=dtype, device=device)
                    for row, h in enumerate(member_hinges):
                        idx = h.parameter_indices.to(device=device, dtype=torch.long)
                        v[int(idx[1 + affine_coord].item())] = Na[row, col]
                    _append_column(
                        cols,
                        v,
                        source_kind="coincident_lower_affine",
                        tail="lower",
                        cluster_keys=tuple(cluster.members),
                        support_indices=member_indices,
                        radius=float(cluster.radius),
                        exact=exact,
                        metadata={
                            "channel_key": cluster.channel_key,
                            "affine_coord": int(affine_coord),
                            **duplicate_md,
                        },
                    )
        if upper_enable and bool((a_vec.abs() >= float(amplitude_floor)).all().item()):
            for coord in range(p):
                v = torch.zeros(n_parameters, dtype=dtype, device=device)
                for h in member_hinges:
                    idx = h.parameter_indices.to(device=device, dtype=torch.long)
                    if coord == 0:
                        v[int(idx[0].item())] = 1.0
                    else:
                        v[int(idx[coord].item())] = 1.0 / h.amplitude.to(device=device, dtype=dtype)
                _append_column(
                    cols,
                    v,
                    source_kind="coincident_upper_collective",
                    tail="upper",
                    cluster_keys=tuple(cluster.members),
                    support_indices=member_indices,
                    radius=float(cluster.radius),
                    exact=exact,
                    metadata={"channel_key": cluster.channel_key, "coordinate": int(coord), **duplicate_md},
                )

    if opposed_enable:
        emitted: set[tuple[tuple[Any, ...], tuple[Any, ...]]] = set()
        for c0, c1 in mirror_pairs:
            pair_key = (tuple(c0.members), tuple(c1.members))
            if pair_key in emitted:
                continue
            emitted.add(pair_key)
            all_members = tuple(int(i) for i in c0.member_indices + c1.member_indices)
            if suppress_same_block and same_block(all_members):
                diagnostics["same_block_suppressed"] = int(diagnostics["same_block_suppressed"]) + 1
                continue
            h0 = max((hinge_by_index[i] for i in c0.member_indices), key=lambda h: abs(float(h.amplitude.detach().real.item())))
            h1 = max((hinge_by_index[i] for i in c1.member_indices), key=lambda h: abs(float(h.amplitude.detach().real.item())))
            a0 = h0.amplitude.to(device=device, dtype=dtype)
            a1 = h1.amplitude.to(device=device, dtype=dtype)
            w0 = h0.affine.to(device=device, dtype=dtype)
            idx0 = h0.parameter_indices.to(device=device, dtype=torch.long)
            idx1 = h1.parameter_indices.to(device=device, dtype=torch.long)
            if int(idx0.numel()) != int(idx1.numel()) or int(idx0.numel()) != int(w0.numel()) + 1:
                continue
            mirror_distance = float(c0.metadata.get("mirror_distance", c1.metadata.get("mirror_distance", 0.0)))
            exact = max(
                float(c0.max_pair_distance),
                float(c1.max_pair_distance),
                mirror_distance,
            ) <= float(exact_tol)
            duplicate_md = {
                "exact_mirror": bool(exact),
                "duplicate_action": "merge_or_prune" if exact else None,
            }
            if exact:
                if str(exact_duplicate_policy).lower() in {"prune", "skip", "drop"}:
                    diagnostics["exact_opposed_pruned"] = int(diagnostics["exact_opposed_pruned"]) + 1
                    diagnostics["exact_gauge_pruned"] = int(diagnostics["exact_gauge_pruned"]) + 1
                    diagnostics["exact_gauge_pruned_reason"] = "exact_opposed_gauge_redundant"
                    continue
                diagnostics["exact_opposed_marked"] = int(diagnostics["exact_opposed_marked"]) + 1
            v = torch.zeros(n_parameters, dtype=dtype, device=device)
            v[int(idx0[0].item())] = a0 * a1
            v[int(idx1[0].item())] = -a0 * a1
            v.index_copy_(0, idx0[1:], -a1.reshape(()) * w0.reshape(-1))
            v.index_copy_(0, idx1[1:], -a0.reshape(()) * w0.reshape(-1))
            _append_column(
                cols,
                v,
                source_kind="opposed_softplus",
                tail="lower",
                cluster_keys=tuple(c0.members + c1.members),
                support_indices=all_members,
                radius=max(float(c0.radius), float(c1.radius)),
                exact=exact,
                metadata={
                    "channel_key": c0.channel_key,
                    "mirror_distance": mirror_distance,
                    "signed_augmented": bool(c0.metadata.get("signed_augmented", c1.metadata.get("signed_augmented", False))),
                    **duplicate_md,
                },
            )

    cols = _rank_cap_collision_columns(cols, rank_cap, diagnostics)
    if not cols:
        return _empty_candidate_set(n_parameters, dtype=dtype, device=device, diagnostics=diagnostics)
    Z = torch.stack([c.vector.to(device=device, dtype=dtype) for c in cols], dim=1).contiguous()
    diagnostics["candidate_rank_raw"] = int(Z.shape[1])
    diagnostics["lower_candidate_rank"] = sum(1 for c in cols if c.tail == "lower")
    diagnostics["upper_candidate_rank"] = sum(1 for c in cols if c.tail == "upper")
    return CollisionCandidateSet(Z=Z, columns=tuple(cols), diagnostics=diagnostics)
