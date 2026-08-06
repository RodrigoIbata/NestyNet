# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Coordinate / feature maps.

This package contains small, differentiable coordinate transforms that can be
composed and then injected into a residual-oriented provider via
``CoordinateMapAdaptor``.

The maps are intentionally lightweight and torch-native; they are meant to
support physics/astro workflows where some inputs are coordinates and we want
stable, derivative-friendly encodings (angles, frames, safe spherical features).
"""

from .maps import (  # noqa: F401
    AffineMap,
    AngleFourierMap,
    ChainMap,
    ConcatMap,
    CoordinateMap,
    IdentityMap,
    LinearAffineMap,
    LogMonomialMap,
    QuadraticFormMap,
    RotateMap,
    SafeUnitVectorMap,
    SelectMap,
    autograd_coordinate_map_jacobian,
    autograd_coordinate_map_weighted_hessian,
    check_coordinate_map_derivatives,
)

__all__ = [
    "CoordinateMap",
    "IdentityMap",
    "SelectMap",
    "AffineMap",
    "LinearAffineMap",
    "RotateMap",
    "QuadraticFormMap",
    "LogMonomialMap",
    "AngleFourierMap",
    "SafeUnitVectorMap",
    "ConcatMap",
    "ChainMap",
    "autograd_coordinate_map_jacobian",
    "autograd_coordinate_map_weighted_hessian",
    "check_coordinate_map_derivatives",
]
