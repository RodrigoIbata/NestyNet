# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.optimizer.phys_optimizer import _BlockView, detect_stiff_blocks


# ----------------------------------------------------------------------
# A simple "Model" class that just holds parameters
# ----------------------------------------------------------------------
class ToyModel(torch.nn.Module):
    def __init__(self, p_list):
        super().__init__()
        # registering parameters nicely
        for i, p in enumerate(p_list):
            if not isinstance(p, torch.nn.Parameter):
                p = torch.nn.Parameter(p)
            self.register_parameter(f"p{i}", p)

# ----------------------------------------------------------------------
# Test cases
# ----------------------------------------------------------------------

def test_stiffness_detection_basic():
    """
    Test 1: Single block, well-conditioned (kappa=1).
    Loss L = 0.5 * (x^2 + y^2). Gradient g = (x, y). Hessian H = I.
    """
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    model = ToyModel([x, y])

    # Block strategy: one block containing both
    blocks = {"all": _BlockView([x, y])}

    def closure():
        # returns scalar loss
        return 0.5 * (x**2 + y**2)

    # With kappa=1, detect_stiff_blocks should report NOT stiff and kappa approx 1.
    info = detect_stiff_blocks(model, blocks, closure, cond_thresh=10.0)

    assert "all" in info
    res = info["all"]
    assert res["is_stiff"] is False
    # Ideally kappa is 1.0, but random power iteration might drift slightly
    # if convergence isn't perfect, but for Identity it should be exact after 1 iter.
    assert abs(res["kappa"] - 1.0) < 0.1

def test_stiffness_detection_ill_conditioned():
    """
    Test 2: Single block, ill-conditioned.
    Loss L = 0.5 * (x^2 + K * y^2). Hessian eigenvalues 1 and K.
    The detector computes kappa(J) = sqrt(kappa(H)) = sqrt(K).
    We use K=10000, so kappa(J)=100.
    """
    K = 10000.0
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    model = ToyModel([x, y])
    blocks = {"all": _BlockView([x, y])}

    def closure():
        return 0.5 * (x**2 + K * y**2)

    # Threshold=50. kappa is approx 100. Should be stiff.
    info = detect_stiff_blocks(model, blocks, closure, cond_thresh=50.0)

    res = info["all"]
    assert res["is_stiff"] is True
    # Expected kappa approx 100
    assert res["kappa"] > 80.0

def test_multi_block_mixed_stiffness():
    """
    Test 3: Two independent blocks.
    Block A: Well-conditioned.
    Block B: Ill-conditioned.
    """
    # Block A params
    a1 = torch.tensor([1.0], requires_grad=True)
    a2 = torch.tensor([1.0], requires_grad=True)

    # Block B params (stiff)
    b1 = torch.tensor([1.0], requires_grad=True)
    b2 = torch.tensor([1.0], requires_grad=True)

    # K=40000 => kappa(H)=40000 => kappa(J)=200
    K = 40000.0

    model = ToyModel([a1, a2, b1, b2])
    blocks = {
        "blockA": _BlockView([a1, a2]),
        "blockB": _BlockView([b1, b2])
    }

    def closure():
        lossA = 0.5 * (a1**2 + a2**2)
        lossB = 0.5 * (b1**2 + K * b2**2)
        return lossA + lossB

    # cond_thresh = 100. Block B (200) > 100.
    info = detect_stiff_blocks(model, blocks, closure, cond_thresh=100.0)

    assert info["blockA"]["is_stiff"] is False
    assert info["blockA"]["kappa"] < 10.0

    assert info["blockB"]["is_stiff"] is True
    assert info["blockB"]["kappa"] > 150.0

def test_no_grad_handling():
    """
    Test 4: Parameters with no grad shouldn't crash it.
    """
    x = torch.tensor([1.0], requires_grad=False)
    model = ToyModel([x])
    blocks = {"frozen": _BlockView([x])}

    def closure():
        return x * 2.0

    info = detect_stiff_blocks(model, blocks, closure)
    # Should just return safe defaults
    assert info["frozen"]["is_stiff"] is False
    assert info["frozen"]["kappa"] == 0.0
