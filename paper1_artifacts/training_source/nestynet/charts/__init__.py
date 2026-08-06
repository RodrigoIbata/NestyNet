# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Chart discovery: surrogates that discover their own input coordinates.

Import explicitly (``import nestynet.charts``); this subpackage is not
loaded by ``import nestynet`` to keep the core import graph unchanged.

Relation to existing machinery: ``nestynet.coords`` maps (e.g.
``AngleFourierMap``) are FIXED input transforms applied through
``CoordinateMapAdaptor``, and ``tJ_Model`` handles periodic targets with
KNOWN frequencies. Charts are the discoverable counterpart: parameterized
embeddings whose parameters are proposed from the data, refined by
Gauss-Newton through the fit, certified by the key-sharpness
(hard-to-vary) criterion, and whose analytic derivatives are chain-ruled
back to the raw coordinates so downstream consumers are chart-agnostic.

Public API:
  Chart, IdentityChart, CircleChart, ProductChart  -- differentiable charts
  ChartedModel        -- model(chart(x)) with raw-coordinate derivatives
  FitConfig, fit_chart, gn_refine_params           -- comb-split LM fitting
  SharpnessConfig, key_sharpness                   -- (C_max, delta*) certificate
  ChartSearchConfig, discover_charted_model        -- the blind discovery loop
"""

from .chart import ChainChart, Chart, CircleChart, IdentityChart, ProductChart, WarpChart
from .charted_model import ChartedModel
from .fitting import FitConfig, comb_masks, fit_chart, gn_refine_params, rel_rmse
from .search import (
    ChartDiscoveryResult,
    ChartSearchConfig,
    discover_charted_model,
    matched_filter_frequency,
    spectral_proposal,
)
from .sharpness import SharpnessConfig, SharpnessReport, key_sharpness

__all__ = [
    "ChainChart",
    "Chart",
    "CircleChart",
    "IdentityChart",
    "ProductChart",
    "WarpChart",
    "ChartedModel",
    "FitConfig",
    "comb_masks",
    "fit_chart",
    "gn_refine_params",
    "rel_rmse",
    "SharpnessConfig",
    "SharpnessReport",
    "key_sharpness",
    "ChartSearchConfig",
    "ChartDiscoveryResult",
    "discover_charted_model",
    "matched_filter_frequency",
    "spectral_proposal",
]
