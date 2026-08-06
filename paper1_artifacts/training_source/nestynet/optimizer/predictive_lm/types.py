# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Callable, Protocol, Sequence, Tuple, Union

import torch

from nestynet.optimizer.gauss_newton_ops import JTJOperator, ResidualsModule

if TYPE_CHECKING:
    from nestynet.optimizer.predictive_lm.main import Predictive_LM_Optimizer

Tensor = torch.Tensor

# region Type aliases
NestedOps = Sequence[Union["JTJOperator", Sequence["JTJOperator"]]]
MatVecFn  = Callable[[torch.Tensor], torch.Tensor]
Precond   = Union[torch.Tensor, MatVecFn]
TrackedRT = Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
# endregion

class LMStrategy(str, Enum):
    EXPLICIT = "explicit"
    MATFREE  = "matfree"
    DIRECT   = "direct_solve"

class ResidualsFactory(Protocol):
    def __call__(self, opt: "Predictive_LM_Optimizer") -> "ResidualsModule": ...
