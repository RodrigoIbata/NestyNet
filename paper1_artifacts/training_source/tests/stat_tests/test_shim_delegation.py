# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Guard: the ``nestynet_stat`` compatibility shims must still delegate here.

Since the 2026-07-22 migration the statistical core lives in ``nestynet.stat``.
The sibling ``NestyNet_stat`` repository is the Paper II reproducibility
package; each of its core modules keeps a frozen copy of the Paper II code and
then, at the *end* of the file, re-imports the canonical implementation over
the top::

    try:
        from nestynet.stat.hard_to_vary import HardToVaryReport, hard_to_vary_report
    except ModuleNotFoundError as exc:
        ...

That trailing import is load-bearing and silent when it breaks.  The frozen
copies are byte-identical to the canonical modules apart from that block, so
deleting one produces *no* behavioural difference: the Paper II suite would go
on passing while testing dead duplicates instead of the shipped core.  It has
been measured -- with ``nestynet.stat`` made unimportable, 87 of that suite's
88 tests still pass.

These tests make that failure mode impossible to reach quietly, by asserting
object *identity* rather than equality.  NestyNet does not depend on
NestyNet_stat, so they skip when the sibling is not installed.
"""

from __future__ import annotations

import pytest

import nestynet
import nestynet.stat as core

nestynet_stat = pytest.importorskip(
    "nestynet_stat", reason="sibling Paper II package is not installed"
)

# symbol name -> the nestynet.stat submodule that owns it
OWNERS = {
    "Curvature": "curvature",
    "StationarityReport": "curvature",
    "SisterModel": "sister",
    "interval": "sister",
    "weak_scale_prior": "sister",
    "HardToVaryReport": "hard_to_vary",
    "hard_to_vary_report": "hard_to_vary",
    "MixtureMoments": "diagnostics",
    "WidthRatioInterval": "diagnostics",
    "bootstrap_width_ratio_interval": "diagnostics",
    "mixture_moments": "diagnostics",
    "normalized_log_weights": "diagnostics",
    "evidence_conditioning_metadata": "evidence_prior",
    "evidence_prior_gradient": "evidence_prior",
    "evidence_prior_precision": "evidence_prior",
    "RetainedSymmetricInverse": "stationary_hessian",
    "exact_stationary_hessian": "stationary_hessian",
}

BROKEN_DELEGATION = (
    "nestynet_stat.{where}.{name} is not nestynet.stat.{module}.{name}. "
    "The compatibility shim has stopped delegating, so the Paper II suite is "
    "now exercising NestyNet_stat's frozen duplicate instead of the shipped "
    "core -- silently, because the duplicate behaves identically. Restore the "
    "trailing `from nestynet.stat.{module} import ...` in "
    "NestyNet_stat/nestynet_stat/{module}.py."
)


def test_the_sibling_resolves_this_workspace_copy_of_nestynet():
    """Precondition: identity below is only meaningful against the same package."""
    import nestynet as sibling_view

    assert sibling_view is nestynet
    assert core.__name__ == "nestynet.stat"


def test_every_exported_symbol_is_the_canonical_object():
    """Package-level: ``from nestynet_stat import X`` must yield the core object."""
    missing = sorted(set(OWNERS) - set(dir(nestynet_stat)))
    assert not missing, f"nestynet_stat no longer exports {missing}"

    for name, module in OWNERS.items():
        shimmed = getattr(nestynet_stat, name)
        canonical = getattr(core, name)
        assert shimmed is canonical, BROKEN_DELEGATION.format(
            where="", name=name, module=module
        ).replace("nestynet_stat..", "nestynet_stat.")


def test_every_submodule_symbol_is_the_canonical_object():
    """Module-level: ``from nestynet_stat.curvature import X`` too."""
    import importlib

    for name, module in OWNERS.items():
        shim_module = importlib.import_module(f"nestynet_stat.{module}")
        shimmed = getattr(shim_module, name)
        canonical = getattr(importlib.import_module(f"nestynet.stat.{module}"), name)
        assert shimmed is canonical, BROKEN_DELEGATION.format(
            where=module, name=name, module=module
        )


def test_delegated_objects_report_the_canonical_home():
    """A defence in depth: a re-exported alias still carries its defining module."""
    for name, module in OWNERS.items():
        shimmed = getattr(nestynet_stat, name)
        origin = getattr(shimmed, "__module__", None)
        assert origin == f"nestynet.stat.{module}", (
            f"nestynet_stat.{name} claims to come from {origin!r}, not "
            f"'nestynet.stat.{module}'"
        )


def test_the_core_export_surface_has_not_drifted():
    """If ``nestynet.stat`` grows a symbol, this guard must be extended with it."""
    assert set(core.__all__) == set(OWNERS), (
        "nestynet.stat.__all__ and the delegation guard disagree; add the new "
        "symbol to OWNERS so the shim is checked for it too"
    )
