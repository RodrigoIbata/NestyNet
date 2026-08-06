# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NOTE: Providers = packaging for the Levenberg-Marquardt optimizer (data, buckets, offsets, sampling)

from __future__ import annotations

from typing import Protocol, Tuple, runtime_checkable

import torch


@runtime_checkable
class JTJOperator(Protocol):
    """Structural interface for Gauss-Newton operators.

    Concrete operators must implement this interface without inheriting from
    the protocol.  ``has_dense`` is the authoritative runtime capability;
    matrix-free operators deliberately do not need to expose ``dense``.
    """

    @property
    def shape(self) -> Tuple[int, int]: ...
    @property
    def has_dense(self) -> bool: ...
    def matvec(self, v: torch.Tensor) -> torch.Tensor: ...
    def matmat(self, V: torch.Tensor) -> torch.Tensor: ...
    def diag(self)  -> torch.Tensor: ...


def materialize_dense(op: JTJOperator) -> torch.Tensor | None:
    """Return an operator's dense matrix when it advertises that capability.

    Method presence is not a capability check: several operators can only be
    densified for some runtime sizes.  Conversely, an operator returning
    ``None`` after advertising ``has_dense=True`` is a broken contract and
    must fail loudly instead of propagating a silent sentinel.
    """
    if not bool(op.has_dense):
        return None

    dense = getattr(op, "dense", None)
    if not callable(dense):
        raise RuntimeError(
            f"{type(op).__name__} advertises has_dense=True but has no dense() method."
        )

    matrix = dense()
    if not torch.is_tensor(matrix):
        raise RuntimeError(
            f"{type(op).__name__} advertises has_dense=True but dense() did not return a tensor."
        )
    expected_shape = getattr(op, "shape", None)
    if expected_shape is not None and (
        matrix.ndim != 2 or tuple(matrix.shape) != tuple(expected_shape)
    ):
        raise RuntimeError(
            f"{type(op).__name__}.dense() returned shape {tuple(matrix.shape)}; "
            f"expected {tuple(expected_shape)}."
        )
    return matrix
