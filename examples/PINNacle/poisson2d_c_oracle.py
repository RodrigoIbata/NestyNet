# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Reference-independent harmonic oracle for PINNacle Poisson2d-C.

The benchmark does not provide a closed-form solution.  This module constructs
a numerical method-of-fundamental-solutions (MFS) representation using only the
known Dirichlet boundary data.  Every logarithmic source lies outside the
perforated domain, so the resulting field is harmonic throughout the domain and
can label arbitrary points independently of the distributed COMSOL values.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

BOUNDS = (-0.5, 0.5, -0.5, 0.5)
CIRCLES = (
    (0.3, 0.3, 0.1),
    (-0.3, 0.3, 0.1),
    (0.3, -0.3, 0.1),
    (-0.3, -0.3, 0.1),
)


@dataclass(frozen=True)
class MFSConfig:
    outer_source_count: int = 240
    inner_source_count_per_hole: int = 60
    outer_collocation_per_edge: int = 240
    inner_collocation_per_hole: int = 240
    outer_source_radius: float = 0.75
    inner_source_radius: float = 0.07
    outer_source_phase: float = 0.31
    inner_source_phase: float = 0.17
    outer_collocation_phase: float = 0.13
    inner_collocation_phase: float = 0.37
    rcond: float = 1.0e-13


def _angles(count: int, phase: float) -> np.ndarray:
    return 2.0 * np.pi * (
        np.arange(int(count), dtype=np.float64) + float(phase)
    ) / float(count)


def _d4_images(points: np.ndarray) -> tuple[np.ndarray, ...]:
    x = points[:, 0]
    y = points[:, 1]
    return (
        np.column_stack((x, y)),
        np.column_stack((-x, y)),
        np.column_stack((x, -y)),
        np.column_stack((-x, -y)),
        np.column_stack((y, x)),
        np.column_stack((-y, x)),
        np.column_stack((y, -x)),
        np.column_stack((-y, -x)),
    )


class Poisson2DCMFSOracle:
    """Boundary-derived numerical oracle evaluable at arbitrary coordinates."""

    def __init__(self, config: MFSConfig | None = None):
        self.config = MFSConfig() if config is None else config
        self._validate_config()
        self.sources = self._source_points()
        boundary_points, boundary_values = self._collocation_data()
        design = self._design_matrix(boundary_points)
        self.design_shape = tuple(int(value) for value in design.shape)
        self.coefficients, _residuals, self.rank, singular_values = np.linalg.lstsq(
            design,
            boundary_values,
            rcond=float(self.config.rcond),
        )
        if not np.isfinite(self.coefficients).all():
            raise RuntimeError("MFS solve produced non-finite coefficients.")
        self.singular_values = singular_values

    def _validate_config(self) -> None:
        cfg = self.config
        count_names = (
            "outer_source_count",
            "inner_source_count_per_hole",
            "outer_collocation_per_edge",
            "inner_collocation_per_hole",
        )
        for name in count_names:
            if int(getattr(cfg, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        square_corner_radius = np.sqrt(0.5)
        if not float(cfg.outer_source_radius) > square_corner_radius:
            raise ValueError(
                "outer_source_radius must place every source outside the square "
                f"(expected > sqrt(0.5), got {cfg.outer_source_radius})."
            )
        minimum_hole_radius = min(radius for _x, _y, radius in CIRCLES)
        if not 0.0 < float(cfg.inner_source_radius) < minimum_hole_radius:
            raise ValueError(
                "inner_source_radius must place every source strictly inside its hole."
            )
        if not 0.0 < float(cfg.rcond) < 1.0:
            raise ValueError("rcond must lie strictly between zero and one.")

    def _source_points(self) -> np.ndarray:
        cfg = self.config
        outer_theta = _angles(cfg.outer_source_count, cfg.outer_source_phase)
        pieces = [
            cfg.outer_source_radius
            * np.column_stack((np.cos(outer_theta), np.sin(outer_theta)))
        ]
        for center_x, center_y, _radius in CIRCLES:
            theta = _angles(
                cfg.inner_source_count_per_hole,
                cfg.inner_source_phase,
            )
            pieces.append(
                np.asarray([center_x, center_y], dtype=np.float64)
                + cfg.inner_source_radius
                * np.column_stack((np.cos(theta), np.sin(theta)))
            )
        return np.ascontiguousarray(np.vstack(pieces), dtype=np.float64)

    def _collocation_data(self) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        count = int(cfg.outer_collocation_per_edge)
        fraction = (
            np.arange(count, dtype=np.float64) + cfg.outer_collocation_phase
        ) / float(count)
        coordinate = -0.5 + fraction
        outer = np.vstack(
            (
                np.column_stack((coordinate, np.full(count, -0.5))),
                np.column_stack((np.full(count, 0.5), coordinate)),
                np.column_stack((-coordinate, np.full(count, 0.5))),
                np.column_stack((np.full(count, -0.5), -coordinate)),
            )
        )
        inner_pieces = []
        for center_x, center_y, radius in CIRCLES:
            theta = _angles(
                cfg.inner_collocation_per_hole,
                cfg.inner_collocation_phase,
            )
            inner_pieces.append(
                np.asarray([center_x, center_y], dtype=np.float64)
                + float(radius) * np.column_stack((np.cos(theta), np.sin(theta)))
            )
        inner = np.vstack(inner_pieces)
        points = np.ascontiguousarray(np.vstack((outer, inner)), dtype=np.float64)
        values = np.vstack(
            (
                np.ones((len(outer), 1), dtype=np.float64),
                np.zeros((len(inner), 1), dtype=np.float64),
            )
        )
        return points, values

    def _design_matrix(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        radius = np.linalg.norm(
            points[:, None, :] - self.sources[None, :, :],
            axis=2,
        )
        if np.any(radius <= 0.0):
            raise ValueError("MFS evaluation point coincides with a source.")
        return np.column_stack((np.ones(len(points)), np.log(radius)))

    def evaluate_numpy(
        self,
        points: np.ndarray,
        *,
        symmetrize: bool = True,
        batch_size: int = 1024,
    ) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        output = np.empty((len(points), 1), dtype=np.float64)
        batch_size = max(1, int(batch_size))
        for start in range(0, len(points), batch_size):
            stop = min(len(points), start + batch_size)
            chunk = points[start:stop]
            # NumPy 2/OpenBLAS can leave spurious floating-point status flags
            # after the rank-deficient least-squares solve.  Suppress those
            # warnings here, then enforce finiteness explicitly below.
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                if symmetrize:
                    value = sum(
                        self._design_matrix(image) @ self.coefficients
                        for image in _d4_images(chunk)
                    ) / 8.0
                else:
                    value = self._design_matrix(chunk) @ self.coefficients
            if not np.isfinite(value).all():
                raise RuntimeError("MFS evaluation produced a non-finite value.")
            output[start:stop] = value
        return output

    def evaluate(
        self,
        points: torch.Tensor,
        *,
        symmetrize: bool = True,
        batch_size: int = 1024,
    ) -> torch.Tensor:
        tensor = torch.as_tensor(points)
        values = self.evaluate_numpy(
            tensor.detach().cpu().numpy(),
            symmetrize=symmetrize,
            batch_size=batch_size,
        )
        return torch.as_tensor(values, device=tensor.device, dtype=tensor.dtype)

    @property
    def coefficient_hash(self) -> str:
        payload = np.ascontiguousarray(self.coefficients).tobytes()
        return hashlib.sha256(payload).hexdigest()

    def source_geometry_diagnostics(self) -> dict[str, float | bool | int]:
        """Certify that all logarithmic singularities lie outside the domain."""
        cfg = self.config
        outer_count = int(cfg.outer_source_count)
        outer = self.sources[:outer_count]
        excess_x = np.maximum(np.abs(outer[:, 0]) - 0.5, 0.0)
        excess_y = np.maximum(np.abs(outer[:, 1]) - 0.5, 0.0)
        outer_clearance = np.sqrt(excess_x**2 + excess_y**2)
        inner_clearance = min(
            radius - float(cfg.inner_source_radius)
            for _x, _y, radius in CIRCLES
        )
        minimum_clearance = min(float(np.min(outer_clearance)), inner_clearance)
        return {
            "source_count": int(len(self.sources)),
            "outer_source_count": outer_count,
            "inner_source_count": int(len(self.sources) - outer_count),
            "outer_minimum_domain_clearance": float(np.min(outer_clearance)),
            "inner_minimum_domain_clearance": float(inner_clearance),
            "minimum_domain_clearance": float(minimum_clearance),
            "all_sources_outside_physical_domain": bool(minimum_clearance > 0.0),
        }

    def solve_diagnostics(self) -> dict[str, float | int | list[int]]:
        """Report conditioning and coefficient-size diagnostics for the MFS solve."""
        singular_values = np.asarray(self.singular_values, dtype=np.float64)
        retained_minimum = singular_values[int(self.rank) - 1]
        return {
            "design_shape": list(self.design_shape),
            "rank": int(self.rank),
            "column_count": int(self.design_shape[1]),
            "retained_condition_number": float(
                singular_values[0] / retained_minimum
            ),
            "largest_singular_value": float(singular_values[0]),
            "smallest_retained_singular_value": float(retained_minimum),
            "coefficient_l2": float(np.linalg.norm(self.coefficients)),
            "coefficient_linf": float(np.max(np.abs(self.coefficients))),
            "rcond": float(self.config.rcond),
        }

    def maximum_principle_certificate(
        self,
        *,
        points_per_component: int = 4096,
    ) -> dict[str, object]:
        """Bound interior oracle error by its sampled boundary discrepancy.

        The MFS field is harmonic in the physical domain because its sources are
        outside it.  Therefore, relative to the exact harmonic Dirichlet solution,
        the maximum principle bounds the interior absolute error by the boundary
        supremum.  The reported numerical bound uses an independent dense boundary
        sample and is labelled as sampled rather than mathematically continuous.
        """
        geometry = self.source_geometry_diagnostics()
        if not geometry["all_sources_outside_physical_domain"]:
            raise RuntimeError("MFS sources are not outside the physical domain.")
        boundary = self.boundary_error(points_per_component=points_per_component)
        return {
            "applicable": True,
            "field_harmonic_in_physical_domain": True,
            "boundary_supremum_kind": "independent dense sampled maximum",
            "sampled_interior_linf_bound": float(boundary["max_abs"]),
            "boundary": boundary,
            "source_geometry": geometry,
        }

    def boundary_error(
        self,
        *,
        points_per_component: int = 4096,
    ) -> dict[str, float]:
        count = int(points_per_component)
        if count <= 0:
            raise ValueError("Boundary diagnostic count must be positive.")
        fraction = (
            np.arange(count, dtype=np.float64) + 0.731
        ) / float(count)
        coordinate = -0.5 + fraction
        outer = np.vstack(
            (
                np.column_stack((coordinate, np.full(count, -0.5))),
                np.column_stack((np.full(count, 0.5), coordinate)),
                np.column_stack((-coordinate, np.full(count, 0.5))),
                np.column_stack((np.full(count, -0.5), -coordinate)),
            )
        )
        inner = []
        for center_x, center_y, radius in CIRCLES:
            theta = _angles(count, 0.837)
            inner.append(
                np.asarray([center_x, center_y], dtype=np.float64)
                + float(radius) * np.column_stack((np.cos(theta), np.sin(theta)))
            )
        inner = np.vstack(inner)
        outer_error = self.evaluate_numpy(outer) - 1.0
        inner_error = self.evaluate_numpy(inner)
        error = np.vstack((outer_error, inner_error))
        return {
            "point_count": int(len(error)),
            "rms": float(np.sqrt(np.mean(np.square(error)))),
            "max_abs": float(np.max(np.abs(error))),
            "outer_rms": float(np.sqrt(np.mean(np.square(outer_error)))),
            "inner_rms": float(np.sqrt(np.mean(np.square(inner_error)))),
        }
