# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math
from typing import Iterable

import torch

Circle = tuple[float, float, float]
Rect = tuple[float, float, float, float]
Box3 = tuple[float, float, float, float, float, float]


def sample_hypercube(
    n: int,
    *,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    low: float = 0.0,
    high: float = 1.0,
) -> torch.Tensor:
    pts = torch.rand(int(n), int(dim), device=device, dtype=dtype)
    return float(low) + (float(high) - float(low)) * pts


def sample_hypercube_boundary(
    n: int,
    *,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    low: float = 0.0,
    high: float = 1.0,
) -> torch.Tensor:
    pts = sample_hypercube(
        int(n),
        dim=int(dim),
        device=device,
        dtype=dtype,
        low=low,
        high=high,
    )
    axes = torch.randint(0, int(dim), (int(n),), device=device)
    sides = torch.randint(0, 2, (int(n),), device=device, dtype=torch.long)
    rows = torch.arange(int(n), device=device)
    pts[rows, axes] = torch.where(
        sides == 0,
        pts.new_full((int(n),), float(low)),
        pts.new_full((int(n),), float(high)),
    )
    return pts


def sample_unit_ball(
    n: int,
    *,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    direction = torch.randn(int(n), int(dim), device=device, dtype=dtype)
    direction = direction / direction.norm(dim=1, keepdim=True).clamp_min(1e-12)
    radius = torch.rand(int(n), 1, device=device, dtype=dtype).pow(1.0 / float(dim))
    return direction * radius


def sample_unit_sphere(
    n: int,
    *,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    direction = torch.randn(int(n), int(dim), device=device, dtype=dtype)
    return direction / direction.norm(dim=1, keepdim=True).clamp_min(1e-12)


def sample_box(
    n: int,
    *,
    bounds: tuple[float, float, float, float],
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    x_lo, x_hi, y_lo, y_hi = bounds
    xy = torch.rand(int(n), 2, device=device, dtype=dtype, generator=generator)
    xy[:, 0] = x_lo + (x_hi - x_lo) * xy[:, 0]
    xy[:, 1] = y_lo + (y_hi - y_lo) * xy[:, 1]
    return xy


def sample_box3d(
    n: int,
    *,
    bounds: Box3,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = bounds
    xyz = torch.rand(int(n), 3, device=device, dtype=dtype)
    xyz[:, 0] = x_lo + (x_hi - x_lo) * xyz[:, 0]
    xyz[:, 1] = y_lo + (y_hi - y_lo) * xyz[:, 1]
    xyz[:, 2] = z_lo + (z_hi - z_lo) * xyz[:, 2]
    return xyz


def inside_box_mask(xy: torch.Tensor, bounds: Rect) -> torch.Tensor:
    x_lo, x_hi, y_lo, y_hi = bounds
    return (
        (xy[:, 0] >= float(x_lo))
        & (xy[:, 0] <= float(x_hi))
        & (xy[:, 1] >= float(y_lo))
        & (xy[:, 1] <= float(y_hi))
    )


def inside_box3d_mask(xyz: torch.Tensor, bounds: Box3) -> torch.Tensor:
    x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = bounds
    return (
        (xyz[:, 0] >= float(x_lo))
        & (xyz[:, 0] <= float(x_hi))
        & (xyz[:, 1] >= float(y_lo))
        & (xyz[:, 1] <= float(y_hi))
        & (xyz[:, 2] >= float(z_lo))
        & (xyz[:, 2] <= float(z_hi))
    )


def outside_circles_mask(xy: torch.Tensor, circles: Iterable[Circle]) -> torch.Tensor:
    mask = torch.ones(xy.size(0), device=xy.device, dtype=torch.bool)
    for cx, cy, radius in circles:
        dx = xy[:, 0] - float(cx)
        dy = xy[:, 1] - float(cy)
        mask &= (dx * dx + dy * dy) >= float(radius) ** 2
    return mask


def sample_box_minus_circles(
    n: int,
    *,
    bounds: tuple[float, float, float, float],
    circles: Iterable[Circle],
    device: torch.device,
    dtype: torch.dtype,
    batch_factor: int = 3,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    circles = tuple(circles)
    kept: list[torch.Tensor] = []
    n_keep = 0
    need = int(n)
    while n_keep < need:
        trial = sample_box(
            max(need - n_keep, 256) * max(1, int(batch_factor)),
            bounds=bounds,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        trial = trial[outside_circles_mask(trial, circles)]
        if trial.numel() == 0:
            continue
        take = min(need - n_keep, trial.size(0))
        kept.append(trial[:take])
        n_keep += take
    return torch.cat(kept, dim=0)


def outer_box_boundary_points(
    *,
    bounds: tuple[float, float, float, float],
    n_per_edge: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    x_lo, x_hi, y_lo, y_hi = bounds
    x = torch.linspace(x_lo, x_hi, int(n_per_edge), device=device, dtype=dtype)
    y = torch.linspace(y_lo, y_hi, int(n_per_edge), device=device, dtype=dtype)
    bottom = torch.stack([x, torch.full_like(x, y_lo)], dim=1)
    top = torch.stack([x, torch.full_like(x, y_hi)], dim=1)
    left = torch.stack([torch.full_like(y, x_lo), y], dim=1)
    right = torch.stack([torch.full_like(y, x_hi), y], dim=1)
    return torch.cat([bottom, top, left, right], dim=0)


def circle_boundary_points(
    *,
    center_x: float,
    center_y: float,
    radius: float,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    theta = torch.linspace(
        0.0,
        2.0 * math.pi,
        int(n) + 1,
        device=device,
        dtype=dtype,
    )[:-1]
    x = float(center_x) + float(radius) * torch.cos(theta)
    y = float(center_y) + float(radius) * torch.sin(theta)
    return torch.stack([x, y], dim=1)


def box_minus_circles_boundary_points(
    *,
    bounds: tuple[float, float, float, float],
    circles: Iterable[Circle],
    n_outer_edge: int,
    n_per_circle: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    pieces = [
        outer_box_boundary_points(
            bounds=bounds,
            n_per_edge=n_outer_edge,
            device=device,
            dtype=dtype,
        )
    ]
    for cx, cy, radius in circles:
        pieces.append(
            circle_boundary_points(
                center_x=cx,
                center_y=cy,
                radius=radius,
                n=n_per_circle,
                device=device,
                dtype=dtype,
            )
        )
    return torch.cat(pieces, dim=0)


def l_shape_mask(
    xy: torch.Tensor,
    *,
    outer_bounds: Rect,
    cutout_bounds: Rect,
) -> torch.Tensor:
    return inside_box_mask(xy, outer_bounds) & (~inside_box_mask(xy, cutout_bounds))


def sample_l_shape(
    n: int,
    *,
    outer_bounds: Rect,
    cutout_bounds: Rect,
    device: torch.device,
    dtype: torch.dtype,
    batch_factor: int = 3,
) -> torch.Tensor:
    kept: list[torch.Tensor] = []
    n_keep = 0
    need = int(n)
    while n_keep < need:
        trial = sample_box(
            max(need - n_keep, 256) * max(1, int(batch_factor)),
            bounds=outer_bounds,
            device=device,
            dtype=dtype,
        )
        trial = trial[l_shape_mask(trial, outer_bounds=outer_bounds, cutout_bounds=cutout_bounds)]
        if trial.numel() == 0:
            continue
        take = min(need - n_keep, trial.size(0))
        kept.append(trial[:take])
        n_keep += take
    return torch.cat(kept, dim=0)


def line_segment_points(
    *,
    start: tuple[float, float],
    end: tuple[float, float],
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    t = torch.linspace(0.0, 1.0, int(n), device=device, dtype=dtype)
    x0, y0 = start
    x1, y1 = end
    x = float(x0) + (float(x1) - float(x0)) * t
    y = float(y0) + (float(y1) - float(y0)) * t
    return torch.stack([x, y], dim=1)


def l_shape_boundary_points(
    *,
    outer_bounds: Rect,
    cutout_bounds: Rect,
    n_per_segment: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    x_lo, x_hi, y_lo, y_hi = outer_bounds
    c_x_lo, c_x_hi, c_y_lo, c_y_hi = cutout_bounds
    pieces = [
        line_segment_points(
            start=(x_lo, y_lo),
            end=(x_hi, y_lo),
            n=n_per_segment,
            device=device,
            dtype=dtype,
        ),
        line_segment_points(
            start=(x_lo, y_lo),
            end=(x_lo, y_hi),
            n=n_per_segment,
            device=device,
            dtype=dtype,
        ),
        line_segment_points(
            start=(x_lo, y_hi),
            end=(c_x_lo, y_hi),
            n=n_per_segment,
            device=device,
            dtype=dtype,
        ),
        line_segment_points(
            start=(x_hi, y_lo),
            end=(x_hi, c_y_lo),
            n=n_per_segment,
            device=device,
            dtype=dtype,
        ),
        line_segment_points(
            start=(c_x_lo, c_y_lo),
            end=(c_x_lo, c_y_hi),
            n=n_per_segment,
            device=device,
            dtype=dtype,
        ),
        line_segment_points(
            start=(c_x_lo, c_y_lo),
            end=(c_x_hi, c_y_lo),
            n=n_per_segment,
            device=device,
            dtype=dtype,
        ),
    ]
    return torch.cat(pieces, dim=0)


def sample_l_shape_boundary(
    n: int,
    *,
    outer_bounds: Rect,
    cutout_bounds: Rect,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    x_lo, x_hi, y_lo, y_hi = outer_bounds
    c_x_lo, c_x_hi, c_y_lo, c_y_hi = cutout_bounds
    segments = [
        ((x_lo, y_lo), (x_hi, y_lo)),
        ((x_lo, y_lo), (x_lo, y_hi)),
        ((x_lo, y_hi), (c_x_lo, y_hi)),
        ((x_hi, y_lo), (x_hi, c_y_lo)),
        ((c_x_lo, c_y_lo), (c_x_lo, c_y_hi)),
        ((c_x_lo, c_y_lo), (c_x_hi, c_y_lo)),
    ]
    lengths = torch.tensor(
        [
            math.dist(a, b)
            for a, b in segments
        ],
        device=device,
        dtype=dtype,
    )
    probs = lengths / lengths.sum()
    which = torch.multinomial(probs, int(n), replacement=True)
    tau = torch.rand(int(n), 1, device=device, dtype=dtype)
    pts = torch.empty(int(n), 2, device=device, dtype=dtype)
    for idx, (start, end) in enumerate(segments):
        mask = which == idx
        if not torch.any(mask):
            continue
        p0 = pts.new_tensor(start).view(1, 2)
        p1 = pts.new_tensor(end).view(1, 2)
        pts[mask] = p0 + (p1 - p0) * tau[mask]
    return pts


def l_shape_fd_safe_mask(
    xy: torch.Tensor,
    *,
    outer_bounds: Rect,
    cutout_bounds: Rect,
    pad_x: float,
    pad_y: float,
) -> torch.Tensor:
    shifts = (
        xy,
        xy + xy.new_tensor([[float(pad_x), 0.0]]),
        xy + xy.new_tensor([[-float(pad_x), 0.0]]),
        xy + xy.new_tensor([[0.0, float(pad_y)]]),
        xy + xy.new_tensor([[0.0, -float(pad_y)]]),
    )
    mask = torch.ones(xy.size(0), device=xy.device, dtype=torch.bool)
    for shifted in shifts:
        mask &= l_shape_mask(
            shifted,
            outer_bounds=outer_bounds,
            cutout_bounds=cutout_bounds,
        )
    return mask


def sample_l_shape_fd_safe(
    n: int,
    *,
    outer_bounds: Rect,
    cutout_bounds: Rect,
    pad_x: float,
    pad_y: float,
    device: torch.device,
    dtype: torch.dtype,
    batch_factor: int = 4,
) -> torch.Tensor:
    kept: list[torch.Tensor] = []
    n_keep = 0
    need = int(n)
    while n_keep < need:
        trial = sample_l_shape(
            max(need - n_keep, 256) * max(1, int(batch_factor)),
            outer_bounds=outer_bounds,
            cutout_bounds=cutout_bounds,
            device=device,
            dtype=dtype,
        )
        trial = trial[
            l_shape_fd_safe_mask(
                trial,
                outer_bounds=outer_bounds,
                cutout_bounds=cutout_bounds,
                pad_x=pad_x,
                pad_y=pad_y,
            )
        ]
        if trial.numel() == 0:
            continue
        take = min(need - n_keep, trial.size(0))
        kept.append(trial[:take])
        n_keep += take
    return torch.cat(kept, dim=0)


def corner_cut_cube_mask(
    xyz: torch.Tensor,
    *,
    outer_bounds: Box3,
    cutout_bounds: Box3,
) -> torch.Tensor:
    return inside_box3d_mask(xyz, outer_bounds) & (~inside_box3d_mask(xyz, cutout_bounds))


def sample_corner_cut_cube(
    n: int,
    *,
    outer_bounds: Box3,
    cutout_bounds: Box3,
    device: torch.device,
    dtype: torch.dtype,
    batch_factor: int = 3,
) -> torch.Tensor:
    kept: list[torch.Tensor] = []
    n_keep = 0
    need = int(n)
    while n_keep < need:
        trial = sample_box3d(
            max(need - n_keep, 256) * max(1, int(batch_factor)),
            bounds=outer_bounds,
            device=device,
            dtype=dtype,
        )
        trial = trial[corner_cut_cube_mask(trial, outer_bounds=outer_bounds, cutout_bounds=cutout_bounds)]
        if trial.numel() == 0:
            continue
        take = min(need - n_keep, trial.size(0))
        kept.append(trial[:take])
        n_keep += take
    return torch.cat(kept, dim=0)


def sample_corner_cut_cube_boundary(
    n: int,
    *,
    outer_bounds: Box3,
    cutout_bounds: Box3,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = outer_bounds
    c_x_lo, c_x_hi, c_y_lo, c_y_hi, c_z_lo, c_z_hi = cutout_bounds

    def _surface_area(a0: float, a1: float, b0: float, b1: float) -> float:
        return max(0.0, float(a1) - float(a0)) * max(0.0, float(b1) - float(b0))

    surfaces = [
        ("x", x_lo, (y_lo, y_hi), (z_lo, z_hi)),
        ("y", y_lo, (x_lo, x_hi), (z_lo, z_hi)),
        ("z", z_lo, (x_lo, x_hi), (y_lo, y_hi)),
        ("x", x_hi, (y_lo, c_y_lo), (z_lo, z_hi)),
        ("x", x_hi, (c_y_lo, y_hi), (z_lo, c_z_lo)),
        ("y", y_hi, (x_lo, c_x_lo), (z_lo, z_hi)),
        ("y", y_hi, (c_x_lo, x_hi), (z_lo, c_z_lo)),
        ("z", z_hi, (x_lo, c_x_lo), (y_lo, y_hi)),
        ("z", z_hi, (c_x_lo, x_hi), (y_lo, c_y_lo)),
        ("x", c_x_lo, (c_y_lo, c_y_hi), (c_z_lo, c_z_hi)),
        ("y", c_y_lo, (c_x_lo, c_x_hi), (c_z_lo, c_z_hi)),
        ("z", c_z_lo, (c_x_lo, c_x_hi), (c_y_lo, c_y_hi)),
    ]
    areas = torch.tensor(
        [_surface_area(a0, a1, b0, b1) for _, _, (a0, a1), (b0, b1) in surfaces],
        device=device,
        dtype=dtype,
    )
    probs = areas / areas.sum()
    which = torch.multinomial(probs, int(n), replacement=True)
    uv = torch.rand(int(n), 2, device=device, dtype=dtype)
    pts = torch.empty(int(n), 3, device=device, dtype=dtype)

    for idx, (axis, coord, a_range, b_range) in enumerate(surfaces):
        mask = which == idx
        if not torch.any(mask):
            continue
        a0, a1 = a_range
        b0, b1 = b_range
        a = float(a0) + (float(a1) - float(a0)) * uv[mask, 0]
        b = float(b0) + (float(b1) - float(b0)) * uv[mask, 1]
        if axis == "x":
            pts[mask, 0] = float(coord)
            pts[mask, 1] = a
            pts[mask, 2] = b
        elif axis == "y":
            pts[mask, 0] = a
            pts[mask, 1] = float(coord)
            pts[mask, 2] = b
        else:
            pts[mask, 0] = a
            pts[mask, 1] = b
            pts[mask, 2] = float(coord)
    return pts
