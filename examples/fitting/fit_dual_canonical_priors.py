# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""fit_dual.py variant using a deterministic dual reference plus segment priors.

The dual model is

    x -> model1(Nx -> Nx + 2) -> model2(Nx + 2 -> Ny) -> y.

The single-model canonical initializer cannot be applied directly to this
composition because model1's target space is not the observed y-space. This
script builds a deterministic dual reference in four steps:

1. model1 is initialized as an affine feature lift, x -> [x, 0, ..., 0].
2. model2 is canonically initialized against the live lifted features and y.
3. the stage-2 residual is back-projected into hidden space to synthesize
   non-linear extra features for model1's additional hidden channels.
4. model2 is canonically re-initialized on the enriched hidden representation,
   and stage-wise priors are anchored on the resulting composite model.

The evidence prior is then centered on the resulting composite dual model.
Patch whitening remains disabled, matching fit_canonical_priors.py.
"""

# region imports
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype
from nestynet.optimizer.evidence import EvidenceConfig
from nestynet.training_utils.canonical_init import canonical_initialize_model

prng_global = initialize_environment(seed=42)
# endregion


# region Set up the choices for this run:
Epochs_LM = 1000                       # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
default_filepath = "data/pb029_I_30_3_data.csv"
batch_size = 2000
ndata_select = batch_size * 1          # training   dataset size
ndata_select_val = batch_size * 1      # validation dataset size

# Model and parameter choices
model_base_name = "G_Model"            # This model supports parameter batching.
block_size_target = None               # Use None to solve all active parameters jointly.
shuffle_parameters = False

Gmodel_scale = 0.1
num_segments = 16

dual_stage0_prior_alpha_scale = 0.1
dual_stage0_prior_enable_after_accepted = 25

# LM options:
use_quadratic_extrapolation = True
# endregion

@torch.no_grad()
def _canonical_init_and_anchor_dual(model1, model2, adapt, lm_optimizer, dataloader, device):
    del model1, model2
    return canonical_initialize_model(
        adapt,
        lm_optimizer,
        dataloader=dataloader,
        device=device,
        config={
            "canonical_init_affine_first": True,
            "canonical_init_ridge": 1.0e-6,
            "canonical_init_bias_mode": "quantile",
            "canonical_dual_stage0_prior_alpha_scale": float(dual_stage0_prior_alpha_scale),
            "canonical_dual_stage0_prior_enable_after_accepted": int(dual_stage0_prior_enable_after_accepted),
        },
    )


def _make_prior_only_evidence_config() -> EvidenceConfig:
    return EvidenceConfig(
        enabled=True,
        patch_include_mean=False,
        patch_include_slope=False,
        patch_include_quad=False,
        lambda_patch=0.0,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=1.0e-6,
        prior_rel_scale=1.0,
        prior_abs_scale=1.0e-3,
        prior_anchor_mode="canonical",
        prior_scale_mode="family_rms",
        dense_logdet_max=2048,
        log_every_accepted=20,
        update_alpha_every_accepted=20,
        prune_enabled=False,
        activation_ranking_enabled=False,
        allow_linear_refinement=True,
    )


def setup(
    cfg=None,
    filepath=None,
    evidence_cfg=None,
    num_segments_override=None,
    *,
    run_canonical_init=True,
    initial_flat_params=None,
    initial_lambda=None,
):
    if filepath is None:
        filepath = default_filepath
    n_segments = int(num_segments if num_segments_override is None else num_segments_override)

    # region Load data:
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    print("Number of x variables: ", Nxvars)
    Nyvars = y_data.shape[1]
    print("Number of y variables: ", Nyvars)
    Nout_size = Nyvars
    print("Number of variables output by non-linear function: ", Nout_size)

    dataset_check = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )

    for _ in range(0, 1):
        net_input, y_ref = dataset_check[0]
    # endregion

    # region Define the model and optimizer
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {dtype}")

    Nout_mid = Nxvars + 2
    model1 = nestynet.nets.NestyNet_Model(
        model_base_name,
        Nout_mid,
        Nxvars,
        n_segments,
        Gmodel_scale,
        dtype,
        device,
        seg_width=1,
    ).to(device).to(dtype)
    model2 = nestynet.nets.NestyNet_Model(
        model_base_name,
        Nyvars,
        Nout_mid,
        n_segments,
        Gmodel_scale,
        dtype,
        device,
    ).to(device).to(dtype)

    dataset_train = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

    dataset_val = nestynet.dataloader.PhysDataset(
        filepath,
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

    print("Size of datasets: training: ", len(dataset_train), " validation: ", len(dataset_val))

    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
        model1,
        segments=torch.arange(n_segments),
        block_size_target=None,
        shuffle_parameters=shuffle_parameters,
    )
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
        model2,
        segments=torch.arange(n_segments),
        block_size_target=block_size_target,
        shuffle_parameters=shuffle_parameters,
    )
    adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
    params = list(adapt.parameters())

    def seg_factory(dataloader):
        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=[adapt],
                dataloader=dataloader,
                device=device,
            )

        return factory

    residual_module_factories = [seg_factory(datagen_train_noshuffle)]
    residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve",
            iter_info=10,
            chisq_tol=1e-10,
            block_damping_enable=True,
            block_damping_alpha_weight=0.25,
            block_damping_gamma_weight=0.5,
            block_damping_prior_quad_weight=0.1,
            block_damping_prior_quad_mode="auto",
            block_damping_overlap_weight=0.0,
            block_damping_alpha_ref=1.0,
            block_damping_min=1.0,
            block_damping_max=100.0,
            block_damping_ema=0.25,
            block_damping_dual_pairwise=True,
            block_damping_center_mode="auto",
        )
    if evidence_cfg is None:
        evidence_cfg = _make_prior_only_evidence_config()
    if bool(getattr(evidence_cfg, "enabled", False)) and not bool(run_canonical_init):
        raise ValueError("Evidence-enabled canonical setup requires run_canonical_init=True.")

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )

    if run_canonical_init:
        _canonical_init_and_anchor_dual(model1, model2, adapt, lm_optimizer, datagen_train_noshuffle, device)
    if initial_flat_params is not None:
        p_vec = torch.as_tensor(initial_flat_params, device=device, dtype=params[0].dtype).flatten().detach().clone()
        expected = sum(p.numel() for p in params)
        if p_vec.numel() != expected:
            raise ValueError(f"initial_flat_params has {p_vec.numel()} values, expected {expected}")
        lm_optimizer._copy_into_params(lm_optimizer.params, p_vec)
        lm_optimizer.soft_reset()
    if initial_lambda is not None:
        lm_optimizer.state["lam"] = float(initial_lambda)

    return lm_optimizer


if __name__ == "__main__":
    lm_optimizer = setup()

    # region Train the model
    training_losses_LM = []
    validation_losses_LM = []

    for epoch in range(Epochs_LM + 1):
        loss, loss_val = lm_optimizer.step()  # chisq
        training_losses_LM.append(loss)
        validation_losses_LM.append(loss_val)

        if lm_optimizer.state["halt"]:
            print(f"Training halted at epoch {epoch + 1}")
            break
    # endregion
