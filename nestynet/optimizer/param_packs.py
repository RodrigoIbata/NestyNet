# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Canonical parameter ownership and packing for one LM optimizer."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


def _parameter_description(parameter: torch.Tensor) -> str:
    return f"shape={tuple(parameter.shape)}, dtype={parameter.dtype}, device={parameter.device}"


@dataclass
class ParamPack:
    """The parameters exposed by one base model, in native TSOP order.

    ``ostp_to_tsop`` is a gather map: ``tsop[ostp_to_tsop]`` is the same
    vector in OSTP order.  Global optimizer vectors remain TSOP; the working
    conversion is retained for provider-local code only.
    """

    model: torch.nn.Module
    params_tsop: list[torch.Tensor]
    shapes: list[torch.Size]
    ostp_to_tsop: torch.Tensor
    offset: int = 0
    output_major: bool = False

    def __post_init__(self) -> None:
        self.params_tsop = list(self.params_tsop)
        self.shapes = list(self.shapes)
        self._validate_layout(self.params_tsop, self.shapes, self.ostp_to_tsop)
        # Base models may temporarily replace their registered Parameters while
        # processing a block. Keep the original full tensors as the stable source
        # for reconstructing native TSOP, even when the optimizer owns a subset.
        self._all_params_tsop = list(self.params_tsop)

    @staticmethod
    def _validate_layout(
        params: Sequence[torch.Tensor],
        shapes: Sequence[torch.Size],
        ostp_to_tsop: torch.Tensor,
    ) -> None:
        if len(params) != len(shapes):
            raise ValueError(
                "ParamPack needs one recorded shape per parameter "
                f"({len(params)} parameters, {len(shapes)} shapes)."
            )
        for index, (parameter, shape) in enumerate(zip(params, shapes)):
            if tuple(parameter.shape) != tuple(shape):
                raise ValueError(
                    f"ParamPack shape {index} is {tuple(shape)}, "
                    f"but the parameter shape is {tuple(parameter.shape)}."
                )

        if not torch.is_tensor(ostp_to_tsop):
            raise TypeError("ParamPack.ostp_to_tsop must be a torch.Tensor.")
        if ostp_to_tsop.dtype != torch.long:
            raise TypeError("ParamPack.ostp_to_tsop must have dtype torch.long.")
        if ostp_to_tsop.ndim != 1:
            raise ValueError("ParamPack.ostp_to_tsop must be one-dimensional.")

        total = sum(parameter.numel() for parameter in params)
        if ostp_to_tsop.numel() != total:
            raise ValueError(
                "ParamPack permutation length does not match its parameters: "
                f"got {ostp_to_tsop.numel()}, expected {total}."
            )
        if total == 0:
            return

        expected = torch.arange(total, device=ostp_to_tsop.device, dtype=torch.long)
        if not torch.equal(torch.sort(ostp_to_tsop).values, expected):
            raise ValueError(
                "ParamPack.ostp_to_tsop must be a permutation of "
                f"range({total})."
            )

    def n_params(self) -> int:
        return int(sum(parameter.numel() for parameter in self.params_tsop))

    def flat_tsop(self) -> torch.Tensor:
        if self.params_tsop:
            return torch.cat([parameter.reshape(-1) for parameter in self.params_tsop])
        device = self.ostp_to_tsop.device
        return torch.empty(0, device=device, dtype=torch.get_default_dtype())

    def flat_full_tsop(self) -> torch.Tensor:
        """Return the base model's original full native parameter ledger."""
        if self._all_params_tsop:
            return torch.cat(
                [parameter.reshape(-1) for parameter in self._all_params_tsop]
            )
        return self.flat_tsop()

    def flat_working(self) -> torch.Tensor:
        """Return this pack in its provider-local working convention."""
        tsop = self.flat_tsop()
        if not self.output_major:
            return tsop
        index = self.ostp_to_tsop.to(device=tsop.device)
        return tsop[index]

    def apply_tsop_(self, vector: torch.Tensor) -> None:
        flat = vector.reshape(-1)
        expected = self.n_params()
        if flat.numel() != expected:
            raise ValueError(
                f"ParamPack expected {expected} TSOP values, got {flat.numel()}."
            )

        cursor = 0
        with torch.no_grad():
            # copy_ advances version counters used by parameter-state fingerprints.
            for parameter, shape in zip(self.params_tsop, self.shapes):
                count = parameter.numel()
                parameter.copy_(flat[cursor : cursor + count].view(shape))
                cursor += count

    def apply_working_(self, vector: torch.Tensor) -> None:
        flat = vector.reshape(-1)
        expected = self.n_params()
        if flat.numel() != expected:
            raise ValueError(
                f"ParamPack expected {expected} working-order values, got {flat.numel()}."
            )
        if not self.output_major:
            self.apply_tsop_(flat)
            return

        index = self.ostp_to_tsop.to(device=flat.device)
        tsop = torch.empty_like(flat)
        tsop[index] = flat
        self.apply_tsop_(tsop)

    def restricted_layout(
        self,
        params: Sequence[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Size], torch.Tensor]:
        """Return this layout restricted to whole tensors in ``params``.

        Removing an optimizer-excluded tensor also removes its scalar positions
        from the OSTP permutation and renumbers the retained TSOP positions.
        """
        selected = list(params)
        selected_ids = {id(parameter) for parameter in selected}
        expected = [
            parameter
            for parameter in self.params_tsop
            if id(parameter) in selected_ids
        ]
        if [id(parameter) for parameter in selected] != [id(parameter) for parameter in expected]:
            raise ValueError("ParamPack parameters must retain their native TSOP tensor order.")

        full_total = self.n_params()
        local_total = sum(parameter.numel() for parameter in selected)
        full_to_local = torch.full(
            (full_total,),
            -1,
            device=self.ostp_to_tsop.device,
            dtype=torch.long,
        )

        full_cursor = 0
        local_cursor = 0
        for parameter in self.params_tsop:
            count = parameter.numel()
            if id(parameter) in selected_ids:
                full_to_local[full_cursor : full_cursor + count] = torch.arange(
                    local_cursor,
                    local_cursor + count,
                    device=full_to_local.device,
                    dtype=torch.long,
                )
                local_cursor += count
            full_cursor += count

        mapped = full_to_local[self.ostp_to_tsop]
        restricted_map = mapped[mapped >= 0].contiguous()
        shapes = [parameter.shape for parameter in selected]
        self._validate_layout(selected, shapes, restricted_map)
        if restricted_map.numel() != local_total:  # defensive clarity
            raise RuntimeError("Internal ParamPack restriction produced the wrong map length.")
        return selected, shapes, restricted_map

    def set_layout(
        self,
        params: Sequence[torch.Tensor],
        shapes: Sequence[torch.Size],
        ostp_to_tsop: torch.Tensor,
    ) -> None:
        self._validate_layout(params, shapes, ostp_to_tsop)
        self.params_tsop = list(params)
        self.shapes = list(shapes)
        self.ostp_to_tsop = ostp_to_tsop


class ParamRegistry:
    """Own the canonical parameter ledger for one optimizer instance."""

    def __init__(self) -> None:
        self.reset()

    @property
    def finalized(self) -> bool:
        return self._finalized

    def reset(self) -> None:
        self._packs = weakref.WeakKeyDictionary()
        self._discovery_order: list[torch.nn.Module] = []
        self._primary: dict[int, int] = {}
        self._primary_owners: dict[int, set[int]] = {}
        self._primary_output_major: dict[int, bool] = {}
        self._finalized = False
        self._order: list[ParamPack] = []
        self._bm_to_idx: dict[int, int] = {}
        self._theta_params: tuple[torch.Tensor, ...] = ()
        self._total_params = 0

    def _segments_all(self, base_model, device: torch.device) -> torch.Tensor:
        if hasattr(base_model, "_segments_for_epoch"):
            return base_model._segments_for_epoch.to(device)
        segments = getattr(base_model, "num_segments", None)
        if isinstance(segments, int) and segments > 0:
            return torch.arange(segments, device=device)
        for _, parameter in base_model.named_parameters():
            if parameter.ndim >= 1 and parameter.shape[-1] > 1:
                return torch.arange(parameter.shape[-1], device=device)
        raise RuntimeError(
            "Cannot determine the total number of segments; expose "
            ".num_segments on the base model."
        )

    @staticmethod
    def _infer_block_size(base_model, segments: torch.Tensor) -> int | None:
        """Return the canonical full-segment block size for a map."""
        count = int(segments.numel())
        if count <= 0:
            return None
        override = getattr(base_model, "global_map_segment_block_size", None)
        if isinstance(override, int) and override > 0:
            return min(override, count)
        return count

    def _ensure_global_map(self, base_model, device: torch.device) -> torch.Tensor | None:
        if not hasattr(base_model, "build_global_map_for_all_segments"):
            return None
        segments = self._segments_all(base_model, device)
        block_size = self._infer_block_size(base_model, segments)
        built = False
        if block_size is not None:
            try:
                base_model.build_global_map_for_all_segments(segments, block_size=block_size)
                built = True
            except TypeError:
                try:
                    base_model.build_global_map_for_all_segments(
                        segments,
                        segment_block_size=block_size,
                    )
                    built = True
                except TypeError:
                    pass
        if not built:
            base_model.build_global_map_for_all_segments(segments)
        return getattr(base_model, "all_global_map", None)

    def _require_mutable(self, operation: str) -> None:
        if self._finalized:
            raise RuntimeError(
                f"Cannot {operation} after ParamRegistry.finalize(); call reset() first."
            )

    def ensure_pack(self, base_model) -> ParamPack:
        existing = self._packs.get(base_model)
        if existing is not None:
            return existing
        self._require_mutable("register a base model")

        params = list(base_model.parameters())
        device = params[0].device if params else torch.device("cpu")
        permutation = self._ensure_global_map(base_model, device)
        if permutation is None:
            total = sum(parameter.numel() for parameter in params)
            permutation = torch.arange(total, device=device, dtype=torch.long)
        else:
            permutation = (
                permutation.to(device=device, dtype=torch.long)
                .reshape(-1)
                .detach()
                .clone()
                .contiguous()
            )

        pack = ParamPack(
            model=base_model,
            params_tsop=params,
            shapes=[parameter.shape for parameter in params],
            ostp_to_tsop=permutation,
        )
        self._packs[base_model] = pack
        self._discovery_order.append(base_model)
        return pack

    def set_primary(self, base_model, provider_id: int, *, output_major: bool) -> None:
        self._require_mutable("elect a primary provider")
        key = id(base_model)
        convention = bool(output_major)
        previous = self._primary_output_major.get(key)
        if previous is not None and previous != convention:
            raise RuntimeError(
                "Providers sharing a base model requested conflicting parameter "
                f"conventions (output_major={previous} and {convention})."
            )

        self._primary.setdefault(key, provider_id)
        self._primary_owners.setdefault(key, set()).add(provider_id)
        self._primary_output_major[key] = convention
        self.ensure_pack(base_model).output_major = convention

    def is_primary(self, base_model, provider_id: int) -> bool:
        return provider_id in self._primary_owners.get(id(base_model), ())

    @staticmethod
    def _validate_theta_params(params: Sequence[torch.Tensor]) -> None:
        ids = [id(parameter) for parameter in params]
        if len(ids) != len(set(ids)):
            raise ValueError("Optimizer parameters must be unique by tensor identity.")
        for index, parameter in enumerate(params):
            if not torch.is_tensor(parameter):
                raise TypeError(f"Optimizer parameter {index} is not a torch.Tensor.")
        if not params:
            return

        device = params[0].device
        dtype = params[0].dtype
        for index, parameter in enumerate(params[1:], start=1):
            if parameter.device != device or parameter.dtype != dtype:
                raise ValueError(
                    "A single canonical optimizer vector requires one device and dtype; "
                    f"parameter 0 is {_parameter_description(params[0])}, while "
                    f"parameter {index} is {_parameter_description(parameter)}."
                )

    @staticmethod
    def _check_pack_overlaps(
        keyed_layouts: Sequence[tuple[tuple[int, ...], ParamPack]],
    ) -> None:
        owner_by_parameter: dict[int, tuple[int, ...]] = {}
        for key, pack in keyed_layouts:
            if len(key) != len(set(key)):
                raise ValueError(
                    f"Base model {type(pack.model).__name__} exposes the same "
                    "parameter tensor more than once."
                )
            for parameter_id in key:
                previous = owner_by_parameter.get(parameter_id)
                if previous is not None and previous != key:
                    raise ValueError(
                        "Base-model parameter ownership overlaps partially or uses "
                        "a different local tensor order. Exact identical parameter "
                        "tuples may alias one span; partial overlaps may not."
                    )
                owner_by_parameter[parameter_id] = key

    def finalize(self, params: Iterable[torch.Tensor] | None = None) -> None:
        """Freeze pack ownership and offsets.

        When ``params`` is supplied, that exact tensor identity/order is the
        canonical global TSOP vector after zero-size tensors are discarded.
        Such tensors carry no optimizer coordinates and therefore participate
        in neither ownership nor layout checks.  Without ``params``, unique
        packs are concatenated in deterministic discovery order for backward
        compatibility, likewise ignoring zero-size tensors.
        """
        if self._finalized:
            return

        raw_explicit_params = None if params is None else tuple(params)
        if raw_explicit_params is not None:
            for index, parameter in enumerate(raw_explicit_params):
                if not torch.is_tensor(parameter):
                    raise TypeError(f"Optimizer parameter {index} is not a torch.Tensor.")
            explicit_params = tuple(
                parameter
                for parameter in raw_explicit_params
                if int(parameter.numel()) > 0
            )
        else:
            explicit_params = None
        if explicit_params is not None:
            self._validate_theta_params(explicit_params)
            optimizer_ids = {id(parameter) for parameter in explicit_params}
        else:
            optimizer_ids = None

        pending: list[
            tuple[
                torch.nn.Module,
                ParamPack,
                list[torch.Tensor],
                list[torch.Size],
                torch.Tensor,
            ]
        ] = []
        owned_ids: set[int] = set()
        for base_model in self._discovery_order:
            pack = self._packs[base_model]
            selected = (
                [parameter for parameter in pack.params_tsop if parameter.numel() > 0]
                if optimizer_ids is None
                else [
                    parameter
                    for parameter in pack.params_tsop
                    if id(parameter) in optimizer_ids
                ]
            )
            layout = pack.restricted_layout(selected)
            pending.append((base_model, pack, *layout))
            owned_ids.update(id(parameter) for parameter in selected)

        if explicit_params is not None:
            missing = [
                (index, parameter)
                for index, parameter in enumerate(explicit_params)
                if id(parameter) not in owned_ids
            ]
            if missing:
                index, parameter = missing[0]
                raise ValueError(
                    "Optimizer parameter ownership is incomplete: parameter "
                    f"{index} ({_parameter_description(parameter)}) is not exposed "
                    "by any registered base model."
                )

        keyed = [
            (tuple(id(parameter) for parameter in selected), pack)
            for _, pack, selected, _, _ in pending
        ]
        self._check_pack_overlaps(keyed)

        if explicit_params is not None:
            tensor_positions = {
                id(parameter): index
                for index, parameter in enumerate(explicit_params)
            }
            for key, pack in keyed:
                if not key:
                    continue
                positions = [tensor_positions[parameter_id] for parameter_id in key]
                expected = list(range(positions[0], positions[0] + len(positions)))
                if positions != expected:
                    raise ValueError(
                        f"Parameters for base model {type(pack.model).__name__} must "
                        "form one contiguous optimizer span in native TSOP tensor order; "
                        f"their optimizer positions are {positions}."
                    )

        # All checks passed; commit the filtered layouts atomically from here on.
        for _, pack, selected, shapes, permutation in pending:
            pack.set_layout(selected, shapes, permutation)

        canonical_by_key: dict[tuple[int, ...], ParamPack] = {}
        for key, pack in keyed:
            canonical_by_key.setdefault(key, pack)

        if explicit_params is None:
            unique_keys = list(canonical_by_key)
            theta_params: list[torch.Tensor] = []
            offsets: dict[tuple[int, ...], int] = {}
            cursor = 0
            for key in unique_keys:
                canonical = canonical_by_key[key]
                offsets[key] = cursor
                theta_params.extend(canonical.params_tsop)
                cursor += canonical.n_params()
        else:
            theta_params = list(explicit_params)
            scalar_offsets: dict[int, int] = {}
            cursor = 0
            for parameter in explicit_params:
                scalar_offsets[id(parameter)] = cursor
                cursor += parameter.numel()

            def explicit_start(key: tuple[int, ...]) -> int:
                return -1 if not key else scalar_offsets[key[0]]

            unique_keys = sorted(canonical_by_key, key=explicit_start)
            offsets = {
                key: (0 if not key else scalar_offsets[key[0]])
                for key in unique_keys
            }

        self._order = [canonical_by_key[key] for key in unique_keys]
        key_to_index = {key: index for index, key in enumerate(unique_keys)}
        self._bm_to_idx = {}
        for base_model, pack, selected, _, _ in pending:
            key = tuple(id(parameter) for parameter in selected)
            pack.offset = offsets[key]
            self._bm_to_idx[id(base_model)] = key_to_index[key]

        self._theta_params = tuple(theta_params)
        self._total_params = int(sum(parameter.numel() for parameter in theta_params))
        self._finalized = True

    def total_params(self) -> int:
        if not self._finalized:
            raise RuntimeError("Call ParamRegistry.finalize() before querying its size.")
        return self._total_params

    def theta_flat(self) -> torch.Tensor:
        if not self._finalized:
            raise RuntimeError("Call ParamRegistry.finalize() before packing parameters.")
        if self._theta_params:
            return torch.cat([parameter.reshape(-1) for parameter in self._theta_params])
        if self._order:
            return self._order[0].flat_tsop()
        return torch.empty(0, dtype=torch.float64)

    def apply_theta_(self, theta: torch.Tensor) -> None:
        if not self._finalized:
            raise RuntimeError("Call ParamRegistry.finalize() before applying parameters.")
        flat = theta.reshape(-1)
        if flat.numel() != self._total_params:
            raise ValueError(
                f"ParamRegistry expected {self._total_params} values, got {flat.numel()}."
            )

        cursor = 0
        with torch.no_grad():
            for parameter in self._theta_params:
                count = parameter.numel()
                parameter.copy_(flat[cursor : cursor + count].view_as(parameter))
                cursor += count

    def slice_for(self, base_model):
        if not self._finalized:
            raise RuntimeError("Call ParamRegistry.finalize() before querying offsets.")
        if id(base_model) not in self._bm_to_idx:
            raise KeyError(f"Unknown base model id {id(base_model)}.")
        pack = self.pack_for(base_model)
        return pack.offset, pack.n_params(), pack.output_major, pack.ostp_to_tsop

    def pack_for(self, base_model) -> ParamPack:
        """Return the finalized, optimizer-owned pack for ``base_model``."""
        if not self._finalized:
            raise RuntimeError("Call ParamRegistry.finalize() before querying packs.")
        try:
            return self._packs[base_model]
        except KeyError as exc:
            raise KeyError(f"Unknown base model id {id(base_model)}.") from exc
