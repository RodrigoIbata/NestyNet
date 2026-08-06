# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Compatibility contracts for the public ``predictive_lm.spla`` facade."""

from __future__ import annotations

import hashlib
import inspect
import json
import pickle

import torch

from nestynet.optimizer.predictive_lm import (
    spla,
    spla_coarse,
    spla_diagnostics,
    spla_overlap,
    spla_policy,
    spla_preconditioners,
    spla_routing,
    spla_types,
)

_FACADE_SIGNATURES = {
    "CoarseSpace": "(Z: 'Tensor', AZ: 'Tensor', theta: 'Optional[Tensor]', source: 'str', metadata: 'Optional[dict[str, object]]' = None) -> None",
    "SPLACandidateSpace": "(Z: 'Tensor', source: 'str', metadata: 'Optional[dict[str, object]]' = None, column_metadata: 'tuple[dict[str, object], ...]' = ()) -> None",
    "_HardSchurPrincipalCache": "(cache_key: 'str', selection_key: 'str', linearization_token: 'str', selection: 'HardSchurSelection', hard_indices: 'Tensor', complement_indices: 'Tensor', undamped_principal: 'Tensor', damping_hard: 'Tensor') -> None",
    "_HardSchurBasePilot": "(x: 'Tensor', iterations: 'int', residual_norm: 'float', initial_residual_norm: 'float', target_norm: 'float', estimated_total_iterations: 'int', converged: 'bool', elapsed_ms: 'float') -> None",
    "_SPLAOneStepProbe": "(label: 'str', x: 'Tensor', residual_norm: 'float', residual_ratio: 'float', model_decrease: 'float', elapsed_ms: 'float', ok: 'bool', reason: 'str') -> None",
    "_SPLAProjectedSalvage": "(x: 'Tensor', residual_norm: 'float', initial_residual_norm: 'float', target_norm: 'float', rank: 'int', raw_rank: 'int', model_decrease: 'float', rel_decrease: 'float', elapsed_ms: 'float', source: 'str') -> None",
    "_WoodburyPrecond": "(Binv, U, L)",
    "_BlockDiagPrecond": "(diag_inv: 'Tensor', blocks)",
    "_UniformBlockDiagPrecond": "(diag_inv: 'Tensor', starts: 'Tensor', L: 'Tensor')",
    "_HardBlockPrecond": "(*, hard_idx: 'Tensor', comp_idx: 'Tensor', hard_chol: 'Tensor', comp_precond)",
    "_BalancingPrecond": "(base_precond, Z: 'Tensor', AZ: 'Tensor', L: 'Tensor')",
    "_is_mixture_spla_cache": "(cache) -> 'bool'",
    "_mixture_responsibilities_from_cache": "(cache, *, eps: 'float' = 1e-30) -> 'Optional[Tensor]'",
    "_rho_gate_mixture_from_cache": "(cache, *, trim: 'float' = 0.0001, q: 'float' = 0.95, eps: 'float' = 1e-30) -> 'float'",
    "_rho_gate_from_cache": "(pr, cache, *, use_h: 'bool' = True, row_tol: 'float' = 0.03, q: 'float' = 0.95, eps: 'float' = 1e-30) -> 'float'",
    "_rho_hat_mixture_from_cache": "(*args, **kwargs) -> 'float'",
    "_rho_hat_from_cache": "(*args, **kwargs) -> 'float'",
}

_IMPLEMENTATION_MODULES = {
    "CoarseSpace": spla_types,
    "SPLACandidateSpace": spla_types,
    "_HardSchurPrincipalCache": spla_types,
    "_HardSchurBasePilot": spla_types,
    "_SPLAOneStepProbe": spla_types,
    "_SPLAProjectedSalvage": spla_types,
    "_WoodburyPrecond": spla_preconditioners,
    "_BlockDiagPrecond": spla_preconditioners,
    "_UniformBlockDiagPrecond": spla_preconditioners,
    "_HardBlockPrecond": spla_preconditioners,
    "_BalancingPrecond": spla_preconditioners,
    "_is_mixture_spla_cache": spla_overlap,
    "_mixture_responsibilities_from_cache": spla_overlap,
    "_rho_gate_mixture_from_cache": spla_overlap,
    "_rho_gate_from_cache": spla_overlap,
    "_rho_hat_mixture_from_cache": spla_overlap,
    "_rho_hat_from_cache": spla_overlap,
}


def _spla_method_manifest() -> list[tuple[str, str, str]]:
    manifest = []
    for name in dir(spla.SPLAMixin):
        descriptor = inspect.getattr_static(spla.SPLAMixin, name)
        function = descriptor.__func__ if isinstance(descriptor, (classmethod, staticmethod)) else descriptor
        if inspect.isfunction(function) and function.__module__.startswith(
            "nestynet.optimizer.predictive_lm"
        ):
            manifest.append((name, type(descriptor).__name__, str(inspect.signature(function))))
    return sorted(manifest)


def test_spla_facade_preserves_support_symbol_signatures_and_modules():
    for name, expected_signature in _FACADE_SIGNATURES.items():
        symbol = getattr(spla, name)
        assert symbol is getattr(_IMPLEMENTATION_MODULES[name], name)
        assert str(inspect.signature(symbol)) == expected_signature
        assert symbol.__module__ == "nestynet.optimizer.predictive_lm.spla"


def test_spla_mixin_method_surface_is_unchanged():
    manifest = _spla_method_manifest()
    payload = json.dumps(manifest, separators=(",", ":")).encode()
    assert len(manifest) == 227
    assert hashlib.sha256(payload).hexdigest() == (
        "28fdbbacdbd4410700fe3f16ea5a708362d9fd9c96f83ee55ba11e920f120bc9"
    )


def test_spla_mixin_methods_keep_historical_introspection_paths():
    for name, _, _ in _spla_method_manifest():
        descriptor = inspect.getattr_static(spla.SPLAMixin, name)
        function = (
            descriptor.__func__
            if isinstance(descriptor, (classmethod, staticmethod))
            else descriptor
        )
        assert function.__module__ == "nestynet.optimizer.predictive_lm.spla"
        assert function.__qualname__ == f"SPLAMixin.{name}"


def test_spla_methods_are_partitioned_across_review_sized_mixins():
    implementation_mixins = (
        (spla_diagnostics._SPLADiagnosticsMixin, 51),
        (spla_routing._SPLARoutingMixin, 34),
        (spla_coarse._SPLACoarseMixin, 40),
        (spla_policy._SPLAPolicyMixin, 50),
    )
    inherited_names = set()
    for mixin, expected_count in implementation_mixins:
        method_names = {
            name
            for name, descriptor in mixin.__dict__.items()
            if inspect.isfunction(
                descriptor.__func__
                if isinstance(descriptor, (classmethod, staticmethod))
                else descriptor
            )
        }
        assert len(method_names) == expected_count
        assert inherited_names.isdisjoint(method_names)
        inherited_names.update(method_names)
        for name in method_names:
            assert name not in spla.SPLAMixin.__dict__
            assert inspect.getattr_static(spla.SPLAMixin, name) is inspect.getattr_static(
                mixin, name
            )

    direct_names = {
        name
        for name, descriptor in spla.SPLAMixin.__dict__.items()
        if inspect.isfunction(
            descriptor.__func__
            if isinstance(descriptor, (classmethod, staticmethod))
            else descriptor
        )
    }
    assert len(inherited_names) == 175
    assert len(direct_names) == 52
    assert inherited_names.isdisjoint(direct_names)
    assert len(inherited_names | direct_names) == 227


def test_inherited_spla_method_pickle_uses_historical_facade_path():
    method = spla.SPLAMixin._spla_status_for_route

    restored = pickle.loads(pickle.dumps(method))

    assert restored is method


def test_coarse_space_pickle_remains_resolvable_through_spla_facade():
    coarse = spla.CoarseSpace(
        Z=torch.eye(2, dtype=torch.float64),
        AZ=2.0 * torch.eye(2, dtype=torch.float64),
        theta=torch.ones(2, dtype=torch.float64),
        source="contract",
    )

    payload = pickle.dumps(coarse)
    restored = pickle.loads(payload)

    assert type(restored) is spla.CoarseSpace
    assert restored.source == coarse.source
    torch.testing.assert_close(restored.Z, coarse.Z)
    torch.testing.assert_close(restored.AZ, coarse.AZ)
    torch.testing.assert_close(restored.theta, coarse.theta)
