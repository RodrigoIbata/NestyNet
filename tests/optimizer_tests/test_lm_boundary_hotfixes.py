from types import SimpleNamespace

import pytest
import torch

from nestynet.adaptors import AutogradAdaptor
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule
from nestynet.optimizer.predictive_lm.blocks import BlockwiseMixin, _ClusterCollected
from nestynet.training_utils.anneal_ops import AnnealOps


class _AnnealOptimizerStub:
    def __init__(self) -> None:
        self.params = [torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))]
        self._A_ops_global = [object()]
        self.state = {"lam": 3.0}
        self.tiny = 1e-12
        self.call = None

    def _lm_linear_step(self, **kwargs):
        self.call = kwargs
        return torch.tensor([4.0, -2.0], dtype=torch.float64), 7, 1.5, None


def test_anneal_normal_equation_solve_accepts_full_linear_step_result() -> None:
    optimizer = _AnnealOptimizerStub()

    step = AnnealOps(optimizer).normal_eq_solve(
        torch.tensor([1.0, 2.0], dtype=torch.float64),
        lam=0.25,
    )

    assert torch.equal(step, torch.tensor([4.0, -2.0], dtype=torch.float64))
    assert optimizer.call is not None
    assert optimizer.call["lam"] == 0.25
    assert torch.equal(
        optimizer.call["g_total"],
        torch.tensor([-1.0, -2.0], dtype=torch.float64),
    )


class _NoEqualityConstraints:
    @staticmethod
    def has_eq() -> bool:
        return False


class _EmptyOperatorResidual:
    providers = []

    @staticmethod
    def blocks():
        return [
            SimpleNamespace(
                global_map=torch.tensor([0]),
                analytic_map=torch.tensor([0]),
                segments=None,
                dimension_map=None,
                param_mask=None,
                weight=1.0,
                owner=None,
            )
        ]

    @staticmethod
    def accumulate(*_args, **_kwargs):
        gradient = torch.tensor([[1.0]], dtype=torch.float64)
        return gradient, [[]], False, torch.tensor([0])


class _EmptySystemOptimizer(BlockwiseMixin):
    def __init__(self) -> None:
        self.params = [torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))]
        self.total_parameters = 1
        self.residual_modules = [_EmptyOperatorResidual()]
        self.state = {}
        self.constraints = _NoEqualityConstraints()
        self.subsample_batches = None
        self.timing_profile_enable = False
        self.use_geodesic_acceleration = False
        self.segment_cluster_enable = False
        self.force_simultaneous_solution = False
        self.coupled_bucket_strategy = "simultaneous"
        self.LM_strategy = "matfree"
        self.tiny = 1e-12
        self.vtiny = 1e-24
        self.anneal_max_step_norm = None
        self.linear_refinement = False

    @staticmethod
    def _copy_into_params(_params, _flat) -> None:
        pass

    @staticmethod
    def _evidence_damping_multiplier_full(**_kwargs):
        return None

    @staticmethod
    def _maybe_split_block(block):
        return [block]

    @staticmethod
    def _distributed_is_initialized() -> bool:
        return False

    @staticmethod
    def _lm_linear_step(*_args, **_kwargs):
        raise AssertionError("an empty operator system must not invoke the solver")


def test_empty_simultaneous_system_has_no_stale_recovered_step() -> None:
    optimizer = _EmptySystemOptimizer()
    parameters = torch.tensor([2.0], dtype=torch.float64)

    iterations, prediction = optimizer._blockwise_lm_update(
        parameters,
        parameters.clone(),
        lam=1.0,
    )

    assert iterations == 0
    assert prediction is None
    assert torch.equal(parameters, torch.tensor([2.0], dtype=torch.float64))


def test_batched_scaled_direct_solve_uses_overdamped_shortcut() -> None:
    optimizer = _EmptySystemOptimizer()
    optimizer.enable_overdamped_grad_step = True
    optimizer.overdamped_grad_ratio = 1.0

    damping = 10.0
    jtj = torch.diag(torch.tensor([2.0, 8.0], dtype=torch.float64))
    damping_diagonal = torch.tensor([3.0, 5.0], dtype=torch.float64)
    system = jtj + damping * torch.diag(damping_diagonal)
    gradient = torch.tensor([6.0, -4.0], dtype=torch.float64)
    scaling = torch.tensor([0.5, 2.0], dtype=torch.float64)
    collected = _ClusterCollected(
        cid=0,
        P_loc=2,
        A_dense=[system],
        JTJ_dense=[jtj],
        g_vecs=[gradient],
    )
    collected._S_diags = [scaling]

    optimizer._batched_direct_solve(
        [collected],
        lam=damping,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )

    shortcut_scaled = -gradient / (damping * damping_diagonal)
    expected_step = scaling * shortcut_scaled
    expected_prediction = (
        -gradient.dot(shortcut_scaled)
        - 0.5 * shortcut_scaled.dot(jtj @ shortcut_scaled)
    )
    dense_step = scaling * torch.linalg.solve(system, -gradient)

    assert not torch.allclose(expected_step, dense_step, rtol=1e-5, atol=1e-8)
    assert torch.allclose(collected.h_solutions[0], expected_step)
    assert torch.allclose(collected.pred_reductions[0], expected_prediction)


@pytest.mark.parametrize("use_kwargs", [False, True], ids=["config", "kwargs"])
def test_live_lm_config_fields_are_bound_to_optimizer(use_kwargs: bool) -> None:
    model = torch.nn.Linear(1, 1, dtype=torch.float64)
    provider = AutogradAdaptor(model)
    dataset = torch.utils.data.TensorDataset(
        torch.zeros(1, 1, dtype=torch.float64),
        torch.zeros(1, 1, dtype=torch.float64),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=1)

    def factory(_optimizer):
        return ResidualsModule(
            [provider],
            dataloader=loader,
            device=torch.device("cpu"),
        )

    expected = {
        "backtrack_c1": 0.0123,
        "backtrack_quad_clip": (0.2, 0.4),
        "backtrack_shrink": 0.37,
        "ext_rhs_budget_ratio": 0.23,
        "lam_mid_decrease_factor": 1.07,
        "overdamped_ratio": 321.0,
        "segment_cluster_batch_solve": False,
    }
    if use_kwargs:
        optimizer = Predictive_LM_Optimizer(
            model.parameters(),
            [factory],
            cfg=LMConfig(),
            **expected,
        )
    else:
        optimizer = Predictive_LM_Optimizer(
            model.parameters(),
            [factory],
            cfg=LMConfig(**expected),
        )

    assert {name: getattr(optimizer, name) for name in expected} == expected
