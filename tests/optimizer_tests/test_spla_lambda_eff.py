# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Regression: SPLA's lambda view must match the *effective* damping.

With observation-temperature annealing the operator is built with
lam_eff = lam * (1 + T_obs), while state["lam"] holds the base value.
The cached A_lambda products (lambda-independent parts reassembled with the
current lambda) silently reconstructed the wrong operator across lambda
changes when _spla_current_lambda read the base "lam".  Core now writes
state["lambda_eff"] and the accessor prefers it.
"""

import torch

from nestynet.optimizer.predictive_lm.spla import SPLAMixin

torch.set_default_dtype(torch.float64)


class _Stub(SPLAMixin):
    def __init__(self, n: int):
        self.state = {}
        self.tiny = 1e-12
        self.vtiny = 1e-30
        self.total_parameters = n


def test_spla_current_lambda_prefers_effective_damping():
    s = _Stub(4)
    s.state.update({"lam": 0.3, "lambda_eff": 0.45})
    assert s._spla_current_lambda() == 0.45
    s.state.pop("lambda_eff")
    assert s._spla_current_lambda() == 0.3


def test_cached_A_lambda_products_reassemble_with_effective_damping():
    torch.manual_seed(4)
    n = 30
    Q = torch.randn(n, n)
    A0 = Q @ Q.T + 0.5 * torch.eye(n)
    D = torch.rand(n) + 0.5
    V = torch.randn(n, 3)

    def op_a(lam):
        return lambda X: A0 @ X + lam * (D.view(-1, 1) * X if X.dim() == 2 else D * X)

    t_obs = 0.5
    s = _Stub(n)
    s.state["_diag_Dlm"] = D.clone()

    # Store at base lam=0.3, annealed operator lam_eff=0.45 (core contract:
    # both keys are written).
    s.state["lam"] = 0.3
    s.state["lambda_eff"] = 0.3 * (1.0 + t_obs)
    s._spla_A_lambda_matmat_cached(op_a(0.3 * (1.0 + t_obs)), V, source="probe", state_prefix="p")

    # Rejected step: lambda rises within the same linearization; the cache
    # hit must reassemble with the *effective* damping.
    s.state["lam"] = 3.0
    s.state["lambda_eff"] = 3.0 * (1.0 + t_obs)
    out = s._spla_A_lambda_matmat_cached(op_a(3.0 * (1.0 + t_obs)), V, source="probe", state_prefix="p")
    assert bool(s.state["p_full_AZ_cache_hit"])
    exact = A0 @ V + 3.0 * (1.0 + t_obs) * D.view(-1, 1) * V
    rel = float((out - exact).norm() / exact.norm())
    assert rel < 1e-12, rel


def test_core_writes_lambda_eff_under_annealing():
    import nestynet
    from nestynet.default_setup import initialize_environment

    initialize_environment(1)
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=6,
        model_scale=0.3,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    xt = torch.randn(300, 2, dtype=torch.float64)
    yt = (xt[:, 0] * torch.sin(xt[:, 1])).reshape(-1, 1)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xt, yt), batch_size=300)

    def factory(_optim):
        adaptor = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(6))
        return nestynet.optimizer.ResidualsModule(
            providers=[adaptor], dataloader=dl, device=torch.device("cpu")
        )

    cfg = nestynet.optimizer.LMConfig(LM_strategy="direct_solve", max_iter=3, iter_info=10**9)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(model.parameters(), [factory], cfg=cfg)
    opt.state["obs_temperature"] = 0.5
    opt.step()
    lam = float(opt.state["lam"])
    lam_eff = float(opt.state["lambda_eff"])
    assert abs(lam_eff / lam - 1.5) < 1e-12, (lam, lam_eff)
