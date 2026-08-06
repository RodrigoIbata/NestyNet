# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# nestynet/__init__.py

# Import order matters for module initialization.
from . import nets  # noqa: I001
from . import optimizer
from . import adaptors
from . import coords
from . import training_utils
from . import utils
from . import losses
from . import tabular
from . import dataloader

# Common compatibility aliases
NestyNet_Model = nets.NestyNet_Model
Predictive_LM_Optimizer = optimizer.Predictive_LM_Optimizer
ResidualsModule = optimizer.ResidualsModule
LMConfig = optimizer.LMConfig
PhysDataset = dataloader.PhysDataset
OrbitDataset = dataloader.OrbitDataset
MixedFeatureEncoder = tabular.MixedFeatureEncoder
TabularSurrogate = tabular.TabularSurrogate

# Optional: Package metadata
__version__ = '0.2.0'
__author__ = 'Rodrigo Ibata'

__all__ = [
    "nets",
    "optimizer",
    "adaptors",
    "coords",
    "training_utils",
    "utils",
    "losses",
    "dataloader",
    "tabular",
    "NestyNet_Model",
    "Predictive_LM_Optimizer",
    "ResidualsModule",
    "LMConfig",
    "PhysDataset",
    "OrbitDataset",
    "MixedFeatureEncoder",
    "TabularSurrogate",
]
