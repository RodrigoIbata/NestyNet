# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# losses/__init__.py
from .losses import LS
from .prox_aux import (
    BoxProx,
    L1Prox,
    NonPositivityProx,
    PositivityProx,
    ProxAuxProvider,
    ProxOperator,
    box_prediction_block,
    l1_observable_block,
    make_prox_aux_module,
    nonpositive_prediction_block,
    positive_prediction_block,
    soft_threshold,
)

__all__ = [
    'LS',
    'ProxOperator',
    'BoxProx',
    'L1Prox',
    'PositivityProx',
    'NonPositivityProx',
    'ProxAuxProvider',
    'make_prox_aux_module',
    'soft_threshold',
    'positive_prediction_block',
    'nonpositive_prediction_block',
    'box_prediction_block',
    'l1_observable_block',
]
