# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# optimizer/__init__.py
from . import registry
from .config import LMConfig
from .errors_in_variables import (
    EIVBootstrapResult,
    bootstrap_errors_in_variables,
    fit_errors_in_variables,
)
from .evidence import EvidenceConfig
from .gauge import GaugeController
from .gauss_newton_ops import ResidualsModule, compute_total_loss
from .phys_optimizer import PhysOptimizer
from .predictive_lm import Predictive_LM_Optimizer
from .uncertainty import bootstrap_fit, make_bootstrap_dataloader

__all__ = ['compute_total_loss', 'Predictive_LM_Optimizer', 'LMConfig', 'EvidenceConfig', 'GaugeController', 'ResidualsModule', 'registry', 'PhysOptimizer', 'make_bootstrap_dataloader', 'bootstrap_fit', 'fit_errors_in_variables', 'bootstrap_errors_in_variables', 'EIVBootstrapResult']
