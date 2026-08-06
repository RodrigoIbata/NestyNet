# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment

SEG = 1


def _make_base_model(Nout, Nx, W, segments=4):
    initialize_environment(seed=11)
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "G_Model", Nout, Nx, segments, 0.1, dtype, device, seg_width=W
    )
    return model.base_model


def _tsop_flat(bm):
    return torch.cat([
        piece.reshape(-1)
        for group in (bm.a_pieces_fixed, bm.b_pieces_fixed,
                      bm.c_pieces_fixed, bm.K_pieces_fixed)
        for piece in group
    ])


def _reseed(bm, Nx):
    x = torch.randn(64, Nx, dtype=dtype)
    r = torch.randn(64, bm.Nout_size, dtype=dtype)
    return bm.reseed_segment(SEG, x, r, [], iter_now=100)


def test_reseed_writes_channel0_kernel_in_native_layout():
    # W != Nx so a transposed (O, W, Nx) view cannot masquerade as correct
    Nx, W = 3, 2
    bm = _make_base_model(Nout=1, Nx=Nx, W=W)
    K_before = bm.K_pieces_fixed[SEG].clone()

    ret = _reseed(bm, Nx)
    assert ret is not None

    K_seg = bm.K_pieces_fixed[SEG].view(1, Nx, W)
    k0 = K_seg[0, :, 0]

    # channel 0 holds the new unit direction scaled to model_scale
    assert torch.isclose(k0.norm(), torch.tensor(bm.model_scale, dtype=dtype))

    # the surviving channels are untouched
    K_before_seg = K_before.view(1, Nx, W)
    for w in range(1, W):
        assert torch.equal(K_seg[0, :, w], K_before_seg[0, :, w])

    # Gram-Schmidt makes the new direction orthogonal to the kept channels
    # up to the eps=1e-6 projector regularizer (relative residual ~ eps/|k|^2);
    # a transposed-layout regression would give O(1) cosines here
    for w in range(1, W):
        kw = K_seg[0, :, w]
        assert abs(float(k0 @ kw)) <= 1e-4 * float(k0.norm() * kw.norm())


def test_reseed_idx_val_reproduce_model_state():
    # the caller pokes p[idx] = val into its TSOP flat vector; simulating that
    # on the pre-reseed vector must reproduce the model's post-reseed state
    Nx, W = 3, 2
    bm = _make_base_model(Nout=1, Nx=Nx, W=W)
    p_before = _tsop_flat(bm)

    ret = _reseed(bm, Nx)
    assert ret is not None
    idx, val = ret

    p_sim = p_before.clone()
    p_sim[idx] = val
    assert torch.equal(p_sim, _tsop_flat(bm))

    # only segment SEG's slots may differ from the pre-reseed vector
    changed = (p_sim != p_before).nonzero().flatten()
    S, a_size = bm.num_segments, bm.a_size
    seg_slots = torch.cat([
        SEG * a_size + torch.arange(a_size),
        S * a_size + SEG * bm.b_size + torch.arange(bm.b_size),
        S * (a_size + bm.b_size) + SEG * bm.K_size + torch.arange(bm.K_size),
    ])
    assert set(changed.tolist()) <= set(seg_slots.tolist())


def test_reseed_idx_val_reproduce_model_state_multi_output():
    # for Nout > 1 the reseed idx must come from analytic_to_global_map;
    # the position-chunked global_map only matches the build partition
    Nx, W = 3, 2
    bm = _make_base_model(Nout=2, Nx=Nx, W=W)
    p_before = _tsop_flat(bm)

    ret = _reseed(bm, Nx)
    assert ret is not None
    idx, val = ret

    p_sim = p_before.clone()
    p_sim[idx] = val
    assert torch.equal(p_sim, _tsop_flat(bm))

    # the poke must actually deliver the new kernel, not degrade to a no-op
    assert not torch.equal(p_sim, p_before)


def test_reseed_square_width_matches_wide_layout_semantics():
    # W == Nx is the default and where the old transposed view was silent;
    # verify the same channel-0 geometry holds there too
    Nx = W = 3
    bm = _make_base_model(Nout=1, Nx=Nx, W=W)
    ret = _reseed(bm, Nx)
    assert ret is not None

    K_seg = bm.K_pieces_fixed[SEG].view(1, Nx, W)
    k0 = K_seg[0, :, 0]
    assert torch.isclose(k0.norm(), torch.tensor(bm.model_scale, dtype=dtype))
