# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import pytest
import torch

from nestynet.optimizer.param_packs import ParamPack, ParamRegistry
from nestynet.optimizer.registry import (
    OptimRegistry,
    iter_provider_graph,
    param_pack_for,
    use_active_registry,
)


class _BaseModel(torch.nn.Module):
    def __init__(self, **parameters: torch.nn.Parameter):
        super().__init__()
        for name, parameter in parameters.items():
            setattr(self, name, parameter)


class _Provider:
    def __init__(self, base_model, *, primary=False, output_major=False):
        self.base_model = base_model
        self._primary = primary
        self._output_major = output_major

    def requests_primary(self, base_model):
        return self._primary and base_model is self.base_model

    def output_major(self, base_model):
        return self._output_major and base_model is self.base_model


def _parameter(values, *, dtype=torch.float64):
    return torch.nn.Parameter(torch.as_tensor(values, dtype=dtype))


def test_param_pack_working_permutation_is_an_exact_inverse():
    parameter = _parameter([10.0, 20.0, 30.0, 40.0])
    permutation = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    pack = ParamPack(
        model=torch.nn.Identity(),
        params_tsop=[parameter],
        shapes=[parameter.shape],
        ostp_to_tsop=permutation,
        output_major=True,
    )

    native = pack.flat_tsop().detach().clone()
    working = pack.flat_working().detach().clone()
    assert torch.equal(working, native[permutation])

    pack.apply_working_(working)
    assert torch.equal(pack.flat_tsop(), native)

    with pytest.raises(ValueError, match="expected 4 working-order values"):
        pack.apply_working_(torch.zeros(5, dtype=parameter.dtype))
    with pytest.raises(ValueError, match="must be a permutation"):
        ParamPack(
            model=torch.nn.Identity(),
            params_tsop=[parameter],
            shapes=[parameter.shape],
            ostp_to_tsop=torch.tensor([0, 0, 2, 3]),
        )


def test_explicit_optimizer_order_is_the_canonical_global_tsop_order():
    left = _BaseModel(weight=_parameter([1.0, 2.0]))
    right = _BaseModel(weight=_parameter([8.0, 9.0, 10.0]))
    left_provider = _Provider(left)
    right_provider = _Provider(right)

    registry = OptimRegistry()
    registry.register_provider(left_provider)
    registry.register_provider(right_provider)
    registry.finalize([right.weight, left.weight])

    assert torch.equal(
        registry.param_registry.theta_flat(),
        torch.tensor([8.0, 9.0, 10.0, 1.0, 2.0], dtype=torch.float64),
    )
    assert registry.param_registry.slice_for(right)[:2] == (0, 3)
    assert registry.param_registry.slice_for(left)[:2] == (3, 2)
    assert registry.param_registry.total_params() == 5

    registry.param_registry.apply_theta_(
        torch.tensor([80.0, 90.0, 100.0, 10.0, 20.0], dtype=torch.float64)
    )
    assert torch.equal(right.weight, torch.tensor([80.0, 90.0, 100.0]))
    assert torch.equal(left.weight, torch.tensor([10.0, 20.0]))

    with pytest.raises(ValueError, match="expected 5 values"):
        registry.param_registry.apply_theta_(torch.zeros(6, dtype=torch.float64))


def test_predictive_lm_binds_offsets_to_its_explicit_parameter_order():
    from nestynet.adaptors import AutogradAdaptor
    from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule
    from nestynet.optimizer.registry import provider_offset

    first_model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    second_model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        first_model.weight.fill_(1.0)
        second_model.weight.fill_(2.0)
    first_provider = AutogradAdaptor(first_model)
    second_provider = AutogradAdaptor(second_model)
    data = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.ones(2, 1, dtype=torch.float64),
            torch.zeros(2, 1, dtype=torch.float64),
        ),
        batch_size=2,
    )

    def factory(_optimizer):
        return ResidualsModule(
            [first_provider, second_provider],
            dataloader=data,
            device=torch.device("cpu"),
        )

    optimizer = Predictive_LM_Optimizer(
        [second_model.weight, first_model.weight],
        [factory],
        cfg=LMConfig(
            LM_strategy="explicit",
            verbose=False,
            log_to_console=False,
            log_file=None,
            colinearity_warning_enable=False,
        ),
    )

    assert torch.equal(
        optimizer.provider_offsets.param_registry.theta_flat(),
        torch.tensor([2.0, 1.0], dtype=torch.float64),
    )
    with use_active_registry(optimizer.provider_offsets):
        assert provider_offset[id(second_provider)] == 0
        assert provider_offset[id(first_provider)] == 1


def test_finalize_filters_non_optimizer_tensors_and_restricts_the_map():
    class _MappedModel(_BaseModel):
        num_segments = 1

        def build_global_map_for_all_segments(self, *_args, **_kwargs):
            self.all_global_map = torch.tensor([4, 0, 2, 5, 1, 3], dtype=torch.long)

    first = _parameter([1.0, 2.0])
    frozen = _parameter([3.0, 4.0])
    frozen.requires_grad_(False)
    last = _parameter([5.0, 6.0])
    model = _MappedModel(first=first, frozen=frozen, last=last)

    registry = OptimRegistry()
    registry.register_provider(_Provider(model))
    registry.finalize([first, last])

    offset, length, _, permutation = registry.param_registry.slice_for(model)
    assert (offset, length) == (0, 4)
    assert torch.equal(permutation, torch.tensor([2, 0, 3, 1]))
    assert torch.equal(
        registry.param_registry.theta_flat(),
        torch.tensor([1.0, 2.0, 5.0, 6.0], dtype=torch.float64),
    )
    with use_active_registry(registry):
        pack = param_pack_for(model)
        assert [id(parameter) for parameter in pack.params_tsop] == [id(first), id(last)]
        assert pack is registry.param_registry.pack_for(model)
        pack.apply_tsop_(torch.tensor([10.0, 20.0, 50.0, 60.0]))
        assert torch.equal(
            pack.flat_full_tsop(),
            torch.tensor([10.0, 20.0, 3.0, 4.0, 50.0, 60.0]),
        )

    with pytest.raises(KeyError, match="no active registry"):
        param_pack_for(model)


def test_registered_permutation_is_stable_when_model_map_changes():
    class _MappedModel(_BaseModel):
        num_segments = 1

        def build_global_map_for_all_segments(self, *_args, **_kwargs):
            self.all_global_map = torch.tensor([1, 0], dtype=torch.long)

    weight = _parameter([1.0, 2.0])
    model = _MappedModel(weight=weight)
    registry = OptimRegistry()
    registry.register_provider(_Provider(model))

    model.all_global_map.fill_(0)
    registry.finalize([weight])

    *_, permutation = registry.param_registry.slice_for(model)
    assert torch.equal(permutation, torch.tensor([1, 0]))


def test_exact_tied_parameter_tuples_alias_one_span():
    first = _parameter([1.0])
    second = _parameter([2.0, 3.0])
    model_a = _BaseModel(first=first, second=second)
    model_b = _BaseModel(first=first, second=second)

    registry = OptimRegistry()
    registry.register_provider(_Provider(model_a))
    registry.register_provider(_Provider(model_b))
    registry.finalize([first, second])

    assert registry.param_registry.total_params() == 3
    assert len(registry.param_registry._order) == 1
    assert registry.param_registry.slice_for(model_a)[:2] == (0, 3)
    assert registry.param_registry.slice_for(model_b)[:2] == (0, 3)

    registry.param_registry.apply_theta_(torch.tensor([7.0, 8.0, 9.0]))
    assert torch.equal(first, torch.tensor([7.0]))
    assert torch.equal(second, torch.tensor([8.0, 9.0]))


def test_partial_parameter_overlap_is_rejected():
    first = _parameter([1.0])
    shared = _parameter([2.0])
    last = _parameter([3.0])
    model_a = _BaseModel(first=first, shared=shared)
    model_b = _BaseModel(shared=shared, last=last)

    registry = OptimRegistry()
    registry.register_provider(_Provider(model_a))
    registry.register_provider(_Provider(model_b))

    with pytest.raises(ValueError, match="overlaps partially"):
        registry.finalize([first, shared, last])


def test_explicit_ownership_rejects_missing_noncontiguous_and_reordered_params():
    first = _parameter([1.0])
    second = _parameter([2.0])
    interloper = _parameter([3.0])
    pair = _BaseModel(first=first, second=second)
    other = _BaseModel(interloper=interloper)

    missing_registry = OptimRegistry()
    missing_registry.register_provider(_Provider(pair))
    with pytest.raises(ValueError, match="ownership is incomplete"):
        missing_registry.finalize([first, second, interloper])

    noncontiguous_registry = OptimRegistry()
    noncontiguous_registry.register_provider(_Provider(pair))
    noncontiguous_registry.register_provider(_Provider(other))
    with pytest.raises(ValueError, match="one contiguous optimizer span"):
        noncontiguous_registry.finalize([first, interloper, second])

    reordered_registry = OptimRegistry()
    reordered_registry.register_provider(_Provider(pair))
    with pytest.raises(ValueError, match="one contiguous optimizer span"):
        reordered_registry.finalize([second, first])


@pytest.mark.parametrize("empty_position", [0, 1, 2])
def test_explicit_ownership_ignores_unowned_zero_size_parameters(empty_position):
    first = _parameter([1.0])
    second = _parameter([2.0])
    empty = _parameter([])
    model = _BaseModel(first=first, second=second)
    params = [first, second]
    params.insert(empty_position, empty)

    registry = OptimRegistry()
    registry.register_provider(_Provider(model))
    registry.finalize(params)

    assert registry.param_registry.total_params() == 2
    assert registry.param_registry._theta_params == (first, second)
    assert registry.param_registry.slice_for(model)[:2] == (0, 2)
    assert torch.equal(
        registry.param_registry.theta_flat(),
        torch.tensor([1.0, 2.0], dtype=torch.float64),
    )


def test_zero_size_model_parameters_are_not_optimizer_coordinates():
    first = _parameter([1.0])
    empty = _parameter([])
    second = _parameter([2.0])
    model = _BaseModel(first=first, empty=empty, second=second)

    explicit = OptimRegistry()
    explicit.register_provider(_Provider(model))
    explicit.finalize([first, empty, second])

    implicit = OptimRegistry()
    implicit.register_provider(_Provider(model))
    implicit.finalize()

    for registry in (explicit, implicit):
        pack = registry.param_registry.pack_for(model)
        assert pack.params_tsop == [first, second]
        assert pack.shapes == [first.shape, second.shape]
        assert registry.param_registry._theta_params == (first, second)
        assert registry.param_registry.total_params() == 2


def test_implicit_finalize_uses_discovery_order_and_ignores_primary_reordering():
    first = _BaseModel(weight=_parameter([1.0]))
    second = _BaseModel(weight=_parameter([2.0]))

    registry = OptimRegistry()
    registry.register_provider(_Provider(second))
    registry.register_provider(_Provider(first, primary=True))
    registry.finalize()

    assert torch.equal(
        registry.param_registry.theta_flat(),
        torch.tensor([2.0, 1.0], dtype=torch.float64),
    )
    assert registry.param_registry.slice_for(second)[:2] == (0, 1)
    assert registry.param_registry.slice_for(first)[:2] == (1, 1)


def test_provider_registration_is_deduplicated_immutable_after_finalize_and_resettable():
    model = _BaseModel(weight=_parameter([1.0]))
    provider = _Provider(model)
    registry = OptimRegistry()

    registry.register_provider(provider)
    registry.register_provider(provider)
    assert registry._providers == [provider]
    registry.finalize([model.weight])

    with pytest.raises(RuntimeError, match="after OptimRegistry.finalize"):
        registry.register_provider(provider)

    registry.reset()
    assert registry._providers == []
    assert registry._provider_to_bm == {}
    assert not registry.param_registry.finalized

    replacement = ParamRegistry()
    registry.register_provider(provider)
    registry.param_registry = replacement
    assert registry.param_registry is replacement
    assert registry._providers == []
    assert registry._provider_to_bm == {}


def test_compatible_primary_aliases_are_allowed_but_convention_conflicts_are_not():
    model = _BaseModel(weight=_parameter([1.0]))
    first = _Provider(model, primary=True, output_major=True)
    second = _Provider(model, primary=True, output_major=True)
    conflict = _Provider(model, primary=True, output_major=False)
    registry = OptimRegistry()

    registry.register_provider(first)
    registry.register_provider(second)
    assert registry.param_registry.is_primary(model, id(first))
    assert registry.param_registry.is_primary(model, id(second))

    with pytest.raises(RuntimeError, match="conflicting parameter conventions"):
        registry.register_provider(conflict)


def test_provider_counts_follow_unique_optimizer_owned_spans():
    class _CountedProvider(_Provider):
        def __init__(self, base_model, count):
            super().__init__(base_model)
            self.count = count

        def num_parameters(self):
            return self.count

    first = _parameter([1.0])
    excluded = _parameter([2.0])
    last = _parameter([3.0])
    model = _BaseModel(first=first, excluded=excluded, last=last)

    filtered = OptimRegistry()
    filtered.register_provider(_CountedProvider(model, count=2))
    filtered.finalize([first, last])

    mismatch = OptimRegistry()
    mismatch.register_provider(_CountedProvider(model, count=3))
    with pytest.raises(ValueError, match="use MaskedProviderAdaptor"):
        mismatch.finalize([first, last])

    tied_a = _BaseModel(first=first, last=last)
    tied_b = _BaseModel(first=first, last=last)

    class _MultiProvider:
        def base_models(self):
            return [tied_a, tied_b]

        def num_parameters(self):
            return 2

    aliases = OptimRegistry()
    aliases.register_provider(_MultiProvider())
    aliases.finalize([first, last])


def test_multi_model_provider_rejects_noncontiguous_spans():
    first = _BaseModel(weight=_parameter([1.0]))
    middle = _BaseModel(weight=_parameter([2.0]))
    last = _BaseModel(weight=_parameter([3.0]))

    class _MultiProvider:
        def base_models(self):
            return [first, last]

        def num_parameters(self):
            return 2

    registry = OptimRegistry()
    registry.register_provider(_MultiProvider())
    registry.register_provider(_Provider(middle))

    with pytest.raises(ValueError, match="one provider_offset cannot represent"):
        registry.finalize([first.weight, middle.weight, last.weight])


def test_parameterless_pack_does_not_promote_the_canonical_theta_dtype():
    empty = torch.nn.Identity()
    half = _BaseModel(weight=_parameter([1.0], dtype=torch.float16))
    registry = OptimRegistry()
    registry.register_provider(_Provider(empty))
    registry.register_provider(_Provider(half))
    registry.finalize()

    theta = registry.param_registry.theta_flat()
    assert theta.dtype == torch.float16
    assert theta.device == half.weight.device


def test_iter_provider_graph_is_deterministic_cycle_safe_and_terminal_aware():
    class _Node:
        def __init__(self, name, *, terminal=False):
            self.name = name
            self.base_model = torch.nn.Identity()
            self._registration_terminal = terminal

    root = _Node("root")
    provider = _Node("provider")
    inner = _Node("inner")
    terminal = _Node("terminal", terminal=True)
    stage = _Node("stage")
    hidden = _Node("hidden")

    root.provider = provider
    root.inner = inner
    root.stage0 = provider  # duplicate edge
    root._stages = (terminal, stage)
    inner.model = root  # cycle
    terminal.inner = hidden

    assert [node.name for node in iter_provider_graph(root)] == [
        "root",
        "provider",
        "inner",
        "terminal",
        "stage",
    ]


def test_provider_graph_and_registration_support_self_owned_parameter_providers():
    class _SelfOwnedProvider(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = _parameter([4.0, 5.0])

        def num_parameters(self):
            return self.weight.numel()

    provider = _SelfOwnedProvider()
    assert list(iter_provider_graph(provider)) == [provider]

    registry = OptimRegistry()
    registry.register_provider(provider)
    registry.finalize([provider.weight])

    assert registry.param_registry.slice_for(provider)[:2] == (0, 2)
    assert torch.equal(
        registry.param_registry.theta_flat(),
        torch.tensor([4.0, 5.0], dtype=torch.float64),
    )
