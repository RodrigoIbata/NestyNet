# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""nestynet.stat: the statistical layer of NestyNet.

Turns a converged NestyNet fit into a generative *sister model*: coherent
function draws from the fitted Gauss-Newton curvature, pushforward
posteriors for derived scientific quantities, one-curvature-solve intervals
for any scalar, low-rank uncertainty eigenfunctions, and the
tangent-adequacy self-check -- MCMC-grade intervals without a chain.

The fit and the sister together are the representation: Paper I of the
NestyNet series exposes the fitted function, Paper II the geometry of the
family of functions permitted by the measurements.  The Paper II
validation suite (exact spline posteriors, ensemble MCMC and NUTS
references, sealed numerical artifacts) lives in the sibling repository
``NestyNet_stat``, which builds on this package.

Quick start, after any converged fit::

    from nestynet.stat import SisterModel
    sister = SisterModel.from_fit(model, X, Y, S, flavor="posterior")

See ``examples/stat`` for runnable demonstrations.
"""

from .curvature import Curvature, StationarityReport
from .diagnostics import (
    MixtureMoments,
    WidthRatioInterval,
    bootstrap_width_ratio_interval,
    mixture_moments,
    normalized_log_weights,
)
from .evidence_prior import (
    evidence_conditioning_metadata,
    evidence_prior_gradient,
    evidence_prior_precision,
)
from .hard_to_vary import HardToVaryReport, hard_to_vary_report
from .sister import SisterModel, interval, weak_scale_prior
from .stationary_hessian import RetainedSymmetricInverse, exact_stationary_hessian

__all__ = [
    "Curvature",
    "HardToVaryReport",
    "MixtureMoments",
    "RetainedSymmetricInverse",
    "SisterModel",
    "StationarityReport",
    "WidthRatioInterval",
    "bootstrap_width_ratio_interval",
    "evidence_conditioning_metadata",
    "evidence_prior_gradient",
    "evidence_prior_precision",
    "exact_stationary_hessian",
    "hard_to_vary_report",
    "interval",
    "mixture_moments",
    "normalized_log_weights",
    "weak_scale_prior",
]
