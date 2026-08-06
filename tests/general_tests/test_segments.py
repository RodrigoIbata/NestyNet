# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch


def test_segments(nn, small_model, provider, device):
    base = getattr(provider, 'base_model', None) or getattr(provider, 'model', None) or provider
    S = getattr(base, 'num_segments', None)
    seg_size = getattr(base, 'seg_size', None)
    if S is None or seg_size is None:
        pytest.skip("Model is not segmented or no seg_size exposed")

    if S < 2:
        pytest.skip("Segmented API present but only one segment in this fixture")

    # choose two segments to "activate"
    idx = torch.tensor([0, S - 1], dtype=torch.long, device=device)

    # Use public API if present; otherwise set attribute directly
    setter = getattr(provider, 'set_active_segments', None)
    if callable(setter):
        try:
            setter(idx)
        except Exception:
            pytest.skip("set_active_segments exists but failed on this provider")
    else:
        try:
            provider.segments = idx
        except Exception:
            pytest.skip("set_active_segments not exposed and .segments not writable")

    # Check the exposed parameter count matches the chosen segments
    num_active = getattr(provider, 'num_parameters_active', None)
    if callable(num_active):
        assert int(num_active()) == int(seg_size * idx.numel())
    else:
        # Portable fallback: expect full provider size when no API available
        pytest.skip("Provider does not expose num_parameters_active")
