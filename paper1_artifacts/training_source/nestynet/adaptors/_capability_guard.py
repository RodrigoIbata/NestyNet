# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Cache-sensitive capability names that residual providers must not delegate.

Evidence-mode residual providers (segment priors, patch stencils) wrap a data
provider and forward unknown attributes to it for convenience.  That is safe
for inert attributes but NOT for the optimiser's batched-kernel capability
probes: the optimiser pairs a probed method with the cache of the provider it
probed, so a kernel reached through delegation runs on a cache with the wrong
layout.  Concretely, the dual adaptor's kernels read ``cache['stage0']`` /
``cache['stage1']``; a segment-prior or patch cache has neither, and the solve
dies with ``KeyError: 'stage0'`` (or is silently absorbed by a fallback, e.g.
``nystrom_fallback_reason = internal_error:KeyError``).

Every name here is probed somewhere in the optimiser together with the
caller's cache (``MatFreeJTJ.matvec`` / ``.matmat``, the SPLA assembly, the
C++ PCG assembly).  Providers with their own linear-algebra surface must let
these probes fail so the optimiser uses that surface or its generic fallback.
"""

from __future__ import annotations

# Membership criterion: any attribute a caller could probe on a provider and
# then pair with that provider's OWN cache.  Three layers:
#
# 1. The explicit set below: capability FLAGS (not callables, so the
#    signature scan cannot find them) plus the optimiser-probed kernel names,
#    kept explicit as documentation of the known probe surface.
# 2. The "spla_" prefix: the whole SPLA capability namespace is cache-paired.
# 3. A structural sweep (memoised, first use): every public callable on the
#    wrapped adaptor classes whose first argument after ``self`` is named
#    ``cache``.  This is what makes the guard a criterion rather than a
#    chased denylist - a new cache-consuming kernel added to the adaptors is
#    guarded automatically.
#
# Names the evidence providers define THEMSELVES (jvp, vjp, residuals,
# build_cache, ...) are unaffected: normal attribute lookup finds them before
# ``__getattr__`` ever runs, so the guard only governs delegation.
CACHE_SENSITIVE_CAPABILITIES = frozenset(
    {
        "normal_matvec",
        "normal_matmat",
        "normal_matvec_accepts_composite_cache",
        "normal_matmat_accepts_composite_cache",
        "jvp_multi",
        "vjp_multi",
        "jvp_multi_accepts_composite_cache",
        "vjp_multi_accepts_composite_cache",
        "selected_normal",
        "segment_block_normal",
        "normal_equations",
        "jacobian",
        "dense_jacobian",
    }
)

_CACHE_SENSITIVE_PREFIXES = ("spla_",)

_structural_cache: frozenset[str] | None = None


def cache_first_adaptor_capabilities() -> frozenset[str]:
    """Public callables of the wrapped adaptor classes taking ``cache`` first.

    Computed lazily (the adaptor modules import this one) and memoised.
    """
    global _structural_cache
    if _structural_cache is None:
        import inspect

        from nestynet.adaptors.adaptors import SegmentedAdaptor
        from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor

        names: set[str] = set()
        for cls in (SegmentedAdaptor, DualSegmentedAdaptor):
            for klass in cls.__mro__:
                if klass is object:
                    continue
                for name, member in vars(klass).items():
                    if name.startswith("_") or not callable(member):
                        continue
                    try:
                        params = list(inspect.signature(member).parameters.values())
                    except (TypeError, ValueError):
                        continue
                    if len(params) >= 2 and params[1].name == "cache":
                        names.add(name)
        _structural_cache = frozenset(names)
    return _structural_cache


def is_cache_sensitive_capability(name: str) -> bool:
    if name in CACHE_SENSITIVE_CAPABILITIES or name.startswith(
        _CACHE_SENSITIVE_PREFIXES
    ):
        return True
    try:
        return name in cache_first_adaptor_capabilities()
    except Exception:
        # Import-order edge: fall back to the explicit layers only.
        return False


def raise_if_cache_sensitive(owner: object, name: str) -> None:
    """Raise AttributeError for capability probes that must not delegate."""
    if is_cache_sensitive_capability(name):
        raise AttributeError(
            f"{type(owner).__name__} does not delegate capability probe {name!r}; "
            "its cache layout differs from the wrapped model's, so a delegated "
            "kernel would read the wrong cache"
        )
