# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Complex-scalar contracts for LM acceptance helpers."""

import pytest
import torch

from nestynet.optimizer.predictive_lm.core import _real_vdot


def test_real_vdot_uses_the_hermitian_parameter_inner_product():
    left = torch.tensor([1.0 + 2.0j, -0.5 + 0.25j], dtype=torch.complex128)
    right = torch.tensor([0.75 - 0.5j, 2.0 + 1.0j], dtype=torch.complex128)

    expected = float(torch.vdot(left, right).real.item())
    assert _real_vdot(left, right) == pytest.approx(expected)
    assert _real_vdot(left, right) != pytest.approx(float(torch.dot(left, right).real.item()))
