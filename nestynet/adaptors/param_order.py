# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch


def ostp_to_tsop(vec_ostp: torch.Tensor, bm) -> torch.Tensor:
    """Re-order a parameter vector from OSTP to the canonical TSOP that
    Segmented_Base_Model.update_model_parameters() expects."""
    idx = bm.all_global_map
    inv_idx = torch.argsort(idx)
    tsop = vec_ostp[inv_idx]
    return tsop

def tsop_to_ostp(vec_tsop: torch.Tensor, bm) -> torch.Tensor:
    """Re-order a parameter vector from canonical TSOP to OSTP.
    """
    idx = bm.all_global_map
    ostp = vec_tsop[idx]
    return ostp
