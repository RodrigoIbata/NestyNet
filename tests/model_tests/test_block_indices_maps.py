# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment


def _make_base_model(Nout, Nx=3, W=2, segments=4):
    initialize_environment(seed=5)
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "G_Model", Nout, Nx, segments, 0.1, dtype, device, seg_width=W
    )
    return model.base_model


def _tsop_slots(bm, seg):
    S = bm.num_segments
    off_b = S * bm.a_size
    off_c = S * (bm.a_size + bm.b_size)
    off_K = S * (bm.a_size + bm.b_size + bm.c_size)
    return (
        set(range(seg * bm.a_size, (seg + 1) * bm.a_size))
        | set(range(off_b + seg * bm.b_size, off_b + (seg + 1) * bm.b_size))
        | set(range(off_c + seg * bm.c_size, off_c + (seg + 1) * bm.c_size))
        | set(range(off_K + seg * bm.K_size, off_K + (seg + 1) * bm.K_size))
    )


def test_default_all_global_map_equals_ostp_index_maps():
    # the constructor builds all_global_map as one block over all segments,
    # so it must equal _ostp_index_maps for the full identity segment list
    for Nout in (1, 2):
        bm = _make_base_model(Nout)
        segs = torch.arange(bm.num_segments)
        amap, dmap = bm._ostp_index_maps(segs, bm.num_segments)
        assert torch.equal(bm.all_global_map, amap)
        assert torch.equal(bm.all_dimension_map, dmap)


@pytest.mark.parametrize("Nout", [1, 2])
@pytest.mark.parametrize("request_segs", [[0, 1, 2, 3], [1], [1, 3], [2, 0]])
def test_map_values_are_requested_segments_tsop_slots(Nout, request_segs):
    bm = _make_base_model(Nout)
    segs = torch.tensor(request_segs)
    _, _, _, _, amap, _ = bm.block_indices_for_segments(0, 0, segments=segs)

    expected = set()
    for s in request_segs:
        expected |= _tsop_slots(bm, s)
    assert set(amap.tolist()) == expected


def test_aligned_full_request_bit_compatible_with_all_global_map():
    # for the identity full-segment request the map must reproduce the
    # constructor-built all_global_map exactly (mainline regression guard)
    for Nout in (1, 2):
        bm = _make_base_model(Nout)
        segs = torch.arange(bm.num_segments)
        _, _, _, _, amap, _ = bm.block_indices_for_segments(0, 0, segments=segs)
        assert torch.equal(amap, bm.all_global_map)


def test_returned_maps_are_mutation_safe_clones():
    bm = _make_base_model(1)
    segs = torch.tensor([1])
    _, _, _, _, amap, _ = bm.block_indices_for_segments(0, 0, segments=segs)
    amap.fill_(-1)
    _, _, _, _, amap2, _ = bm.block_indices_for_segments(0, 0, segments=segs)
    assert int(amap2.min()) >= 0
    assert set(amap2.tolist()) == _tsop_slots(bm, 1)
