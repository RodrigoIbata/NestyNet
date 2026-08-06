# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NOTE: Providers = packaging for the Levenberg-Marquardt optimizer (data, buckets, offsets, sampling)

from __future__ import annotations

from typing import Any, Iterable, Iterator, Mapping, Protocol, Sequence, Union, runtime_checkable

import torch

from ._types import BatchLike, Cache, ParamBlock

BlockLike = Union[ParamBlock, Mapping[str, Any]]

@runtime_checkable
class LAProvider(Protocol):
    """Minimal structural contract consumed by the LM optimizer.

    Dense products, input derivatives, exact curvature, and SPLA hooks are
    optional capabilities and therefore do not belong in this base protocol.
    """

    def num_parameters(self) -> int: ...
    def parameters(self, recurse: bool = True) -> Iterator[torch.nn.Parameter]: ...
    def named_parameters(
        self, *args: Any, **kwargs: Any
    ) -> Iterator[tuple[str, torch.nn.Parameter]]: ...
    def named_buffers(
        self, *args: Any, **kwargs: Any
    ) -> Iterator[tuple[str, torch.Tensor]]: ...
    def blocks(
        self, block_size: int | None = None, shuffle: bool = False
    ) -> Iterable[BlockLike]: ...
    def pre_block(
        self,
        block: BlockLike | None = None,
        *,
        theta: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None: ...
    def build_cache(self, data: BatchLike, **kwargs: Any) -> Cache: ...
    def residuals(
        self, cache: Cache, data: BatchLike | None = None, track_grad: bool = False
    ) -> torch.Tensor: ...
    def jvp(
        self, cache: Cache, direction: torch.Tensor, out_dim: int | None = None
    ) -> torch.Tensor: ...
    def vjp(
        self,
        cache: Cache,
        cotangent: torch.Tensor,
        out_dim: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor: ...


@runtime_checkable
class ExactCurvatureProvider(Protocol):
    def residual_hessian_jvp_from_cache(
        self,
        cache: Cache,
        v: torch.Tensor,
        *,
        correction_weights: torch.Tensor | float | None = None,
        out_dim: int | None = None,
    ) -> torch.Tensor | None: ...


@runtime_checkable
class SPLAAtomicHingeProvider(Protocol):
    """Provider hook for collision geometry in global parameter coordinates."""

    def spla_atomic_hinges(
        self,
        cache: Cache,
        solved_context: Mapping[str, Any] | None = None,
    ) -> tuple[Sequence[Any], Mapping[Any, Any]]: ...


@runtime_checkable
class SPLAParameterBlockProvider(Protocol):
    """Provider hook for exact SPLA block ownership in global parameter coordinates."""

    def spla_parameter_blocks(
        self,
        cache: Cache | None = None,
        solved_context: Mapping[str, Any] | None = None,
    ) -> Sequence[BlockLike]: ...


@runtime_checkable
class SPLASolverBlockProvider(Protocol):
    """Provider hook for solver blocks used by SPLA route selection.

    This is the preferred name in the optimistic-centered SPLA design.  Existing
    providers may expose ``spla_parameter_blocks``; wrappers should map both
    names to the same provider-global block descriptors.
    """

    def spla_solver_blocks(
        self,
        cache: Cache | None = None,
        solved_context: Mapping[str, Any] | None = None,
    ) -> Sequence[BlockLike]: ...


@runtime_checkable
class SPLANormalMatmatProvider(Protocol):
    """Provider-native batched normal product ``J^T W J V``."""

    def spla_normal_matmat(
        self,
        cache: Cache,
        V: torch.Tensor,
        *,
        out_dim: int | None = None,
        row_weight: torch.Tensor | float | None = None,
        row_weight_scalar: float | None = None,
    ) -> torch.Tensor: ...


@runtime_checkable
class SPLASelectedNormalProvider(Protocol):
    """Provider-native selected principal Gram ``J_H^T W J_H``.

    ``selected`` is provider-local unless the provider explicitly documents a
    wrapper-global convention in ``spla_cache_semantics``.  The result must be
    undamped and must not include separable priors; SPLA adds priors and
    Levenberg damping exactly once at the optimizer layer.
    """

    def spla_selected_normal(
        self,
        cache: Cache,
        selected: torch.Tensor | Sequence[int],
        *,
        out_dim: int | None = None,
        row_weight: torch.Tensor | float | None = None,
        row_weight_scalar: float | None = None,
        normalize: bool = False,
    ) -> torch.Tensor | None: ...


@runtime_checkable
class SPLADiagJTJProvider(Protocol):
    """Provider-local diagonal of the undamped Gauss-Newton normal matrix."""

    def spla_diag_jtj(self, cache: Cache) -> torch.Tensor | None: ...


@runtime_checkable
class SPLACacheSemanticsProvider(Protocol):
    """Describe provider SPLA cache/index semantics and hook availability."""

    def spla_cache_semantics(
        self,
        cache: Cache | None = None,
    ) -> Mapping[str, Any]: ...


@runtime_checkable
class SPLAResidualProductProvider(Protocol):
    """Provider contract needed by the streaming SPLA product context."""

    def num_parameters(self) -> int: ...
    def residuals(self, cache: Cache, data: BatchLike | None = None, track_grad: bool = False) -> torch.Tensor: ...
    def jvp(self, cache: Cache, v: torch.Tensor, out_dim: int | None = None) -> torch.Tensor: ...
    def vjp(self, cache: Cache, w: torch.Tensor, out_dim: int | None = None, **kwargs: Any) -> torch.Tensor: ...
    def dense_jacobian(self, cache: Cache | None = None, *args: Any, **kwargs: Any) -> torch.Tensor | None: ...


@runtime_checkable
class SPLADirectPriorCurvatureProvider(Protocol):
    """Direct-prior providers expose their local residual curvature as rows."""

    def dense_jacobian(self, cache: Cache | None = None, *args: Any, **kwargs: Any) -> torch.Tensor | None: ...
