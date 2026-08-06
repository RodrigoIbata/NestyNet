# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
import nestynet_extras
from nestynet.default_setup import dtype, initialize_environment, np_dtype


class ActionFinder(torch.nn.Module):
    """Solve (theta, J) from toy (theta_d, J_d) using a type-2 generating function.

    Input:  tJ_d = (..., 6) = (theta_d[3], J_d[3])
    Output: tJ   = (..., 6) = (theta[3],   J[3])

    The learned model represents the generating function G(theta_d, J).
    The implicit relation is:
        J_d = J + dG/dtheta_d
        theta = theta_d + dG/dJ
    We solve for J via a root-find on F(J)=J + dG/dtheta_d(theta_d, J) - J_d.

    Speed note
    ----------
    The expensive part is evaluating grad_grad(...) (Hessians). The original
    implementation did this on *every* root-iteration for the whole batch.

    Here we do:
      1) A masked Picard / fixed-point phase using only grad(...)
      2) A masked W4 (Okawa) fallback for any remaining unconverged samples

    This keeps robustness while cutting the number of Hessian evaluations by
    ~O(iterations) for most points.
    """

    def __init__(self, model_base_name: str, nphase: int, num_segments: int, gmodel_scale: float,
                 dtype: torch.dtype, device: torch.device, *, tJmodel_scale: float = 0.01, verbose: bool = False):
        super().__init__()
        self.model_attr_name = model_base_name
        self.verbose = verbose
        self.tJmodel_scale = float(tJmodel_scale)

        # NestyNet generating-function model: input is (c,s,J) so Nx = nphase + nphase//2
        nout = 1
        self.tJ_model = nestynet.nets.NestyNet_Model(model_base_name, nout, nphase + nphase // 2, num_segments, gmodel_scale, dtype, device)

        # Keep a direct handle on the base model (used by implicit adaptors)
        self.base_model = getattr(self.tJ_model, model_base_name)

    def forward(self, tJ_in: torch.Tensor) -> torch.Tensor:
        nphase = tJ_in.shape[-1]
        assert nphase == 6, f"Expected (...,6) input, got {tJ_in.shape}"

        shp = tJ_in.shape[:-1]
        x = tJ_in.reshape(-1, 6)

        # LM gets derivatives via analytic/implicit differentiation, so no autograd needed
        with torch.no_grad():
            td_vals = x[:, 0:3]
            Jd_vals = x[:, 3:6]
            J_vals = Jd_vals.clone()

            # Solver settings
            # Keep tol fairly tight because downstream implicit differentiation
            # assumes we're close to the actual root.
            tol = 1e-8
            max_picard = 20
            max_w4 = 100

            scale = self.tJmodel_scale

            # Identity matrix and momentum for W4 phase (only used on the remaining points)
            I = nestynet_extras.root_utils.construct_identity_matrix(J_vals)
            momentum = torch.zeros_like(J_vals)

            active = torch.ones(J_vals.shape[0], dtype=torch.bool, device=J_vals.device)

            # ----------------------------------------------------------
            # 1) Masked Picard / fixed-point iterations (grad-only)
            #    J <- J_d - dG/dtheta_d(theta_d, J)
            # ----------------------------------------------------------
            for _ in range(max_picard):
                if not active.any():
                    break

                idx = active.nonzero(as_tuple=True)[0]
                tdJ_vals = torch.cat([td_vals[idx], J_vals[idx]], dim=-1)

                # base_model.grad returns shape (B, 1, 6) for scalar G
                grad_GF = self.base_model.grad(tdJ_vals)[:, 0, :] * scale
                func_root = Jd_vals[idx] - grad_GF[:, 0:3] - J_vals[idx]

                m = func_root.abs().amax(dim=-1) > tol
                if m.any():
                    # Picard update with alpha=1 is exactly the fixed-point map
                    J_vals[idx[m]] = J_vals[idx[m]] + func_root[m]

                active[idx] = m

            # ----------------------------------------------------------
            # 2) Masked W4 (Okawa et al. 2023) fallback on remaining points
            #    Uses Hessian block d^2G/dtheta_d dJ, but only for active points.
            # ----------------------------------------------------------
            for _ in range(max_w4):
                if not active.any():
                    break

                idx = active.nonzero(as_tuple=True)[0]
                tdJ_vals = torch.cat([td_vals[idx], J_vals[idx]], dim=-1)

                grad_GF = self.base_model.grad(tdJ_vals)[:, 0, :] * scale
                func_root = Jd_vals[idx] - grad_GF[:, 0:3] - J_vals[idx]

                m = func_root.abs().amax(dim=-1) > tol
                if not m.any():
                    active[idx] = False
                    break

                idxm = idx[m]
                tdJm = tdJ_vals[m]
                fm = func_root[m]

                H = self.base_model.grad_grad(tdJm)[:, 0, :, :] * scale  # (nm, 6, 6)
                dfunc_dJ = -H[:, 0:3, 3:6] - I[idxm]                     # (nm, 3, 3)

                J_new, p_new, _, _, _ = nestynet_extras.root_utils.W4_iteration(
                    J_vals[idxm], momentum[idxm], fm, dfunc_dJ, I[idxm]
                )

                J_vals[idxm] = J_new
                momentum[idxm] = p_new

                active[idx] = m

            if self.verbose and active.any():
                idx = active.nonzero(as_tuple=True)[0]
                tdJ_vals = torch.cat([td_vals[idx], J_vals[idx]], dim=-1)
                grad_GF = self.base_model.grad(tdJ_vals)[:, 0, :] * scale
                func_root = Jd_vals[idx] - grad_GF[:, 0:3] - J_vals[idx]
                mx = func_root.abs().amax().item() if func_root.numel() else 0.0
                print(f"[ActionFinder] warning: root solve not converged for {idx.numel()}/{J_vals.shape[0]} samples; max|F|={mx:.3e}")

            # Once converged, recompute dG/dJ for theta
            tdJ_vals = torch.cat([td_vals, J_vals], dim=-1)
            grad_GF = self.base_model.grad(tdJ_vals)[:, 0, :] * scale
            t_vals = td_vals + grad_GF[:, 3:6]

        out = torch.cat([t_vals, J_vals], dim=-1).reshape(shp + (6,))
        return out

    # Convenience wrappers used by the optimizer/adaptors
    def setup_parameter_blocks(self):
        return self.tJ_model.setup_parameter_blocks()

    def set_all_parameters_to_fit(self):
        return self.tJ_model.set_all_parameters_to_fit()


def main():
    prng_global = initialize_environment(seed=42)

    # ------------------------------------------------------------------
    # Problem / data settings
    # ------------------------------------------------------------------
    NPhase = 6
    NStars_per_stream = 10

    pos_scale = 20.0
    vel_scale = 200.0
    J_scale = pos_scale * vel_scale
    T_scale = vel_scale / pos_scale

    astro_constants = nestynet_extras.astro_utils.AstroConstants()
    astro_constants.scale_units(pos_scale, vel_scale)

    genname_root = 'generate_orbits0'
    fitsdata_name = os.path.join(os.path.dirname(__file__), 'data', f'{genname_root}.fits')

    # Dataset sizing / batching
    batch_size = 1000
    ndata_select = batch_size * 1
    ndata_select_val = batch_size

    # ------------------------------------------------------------------
    # Model / optimizer settings
    # ------------------------------------------------------------------
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_base_name = 'tJ_Model'
    num_segments = 10
    Gmodel_scale = 0.1
    Epochs_LM = 1000

    model = ActionFinder(model_base_name, NPhase, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)
    total_params = sum(p.numel() for p in model.parameters())
    total_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params} Trainable parameters: {total_params_trainable}")

    # ------------------------------------------------------------------
    # Dataloaders
    # ------------------------------------------------------------------
    if not os.path.exists(fitsdata_name):
        raise FileNotFoundError(
            f"Could not find orbit FITS file: {fitsdata_name}\n"
            "(expected under examples/Hamiltonian/data/)"
        )

    dataset_train = nestynet.dataloader.OrbitDataset(
        fitsdata_name,
        mode='train',
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        get_data_function=nestynet_extras.orbit_utils.get_orbit_data_as_pandas,
        astro_constants=astro_constants,
        prng_global=prng_global,
        NStars_per_stream=NStars_per_stream,
        NPhase=NPhase,
        np_dtype=np_dtype,
        GDF_NStars_per_stream=NStars_per_stream,
        GDF_astro_constants=astro_constants,
        pos_scale=pos_scale,
        vel_scale=vel_scale,
        J_scale=J_scale,
        T_scale=T_scale,
    )

    dataset_val = nestynet.dataloader.OrbitDataset(
        fitsdata_name,
        mode='validation',
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        get_data_function=nestynet_extras.orbit_utils.get_orbit_data_as_pandas,
        astro_constants=astro_constants,
        prng_global=prng_global,
        NStars_per_stream=NStars_per_stream,
        NPhase=NPhase,
        np_dtype=np_dtype,
        GDF_NStars_per_stream=NStars_per_stream,
        GDF_astro_constants=astro_constants,
        pos_scale=pos_scale,
        vel_scale=vel_scale,
        J_scale=J_scale,
        T_scale=T_scale,
    )

    datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
    datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

    print(f"device: {device}, dtype: {dtype}")
    print(f"Size of datasets: training={len(dataset_train)}, validation={len(dataset_val)}")

    # ------------------------------------------------------------------
    # Providers
    # ------------------------------------------------------------------
    def train_factory(opt):
        adaptor = nestynet.adaptors.ActionAnglesAdaptor(
            model,
            dataloader=datagen_train,
            device=device,
            fit_Js_only=True,
        )
        return nestynet.optimizer.ResidualsModule([adaptor], dataloader=datagen_train, device=device)

    def val_factory(opt):
        adaptor = nestynet.adaptors.ActionAnglesAdaptor(
            model,
            dataloader=datagen_val,
            device=device,
            fit_Js_only=True,
        )
        return nestynet.optimizer.ResidualsModule([adaptor], dataloader=datagen_val, device=device)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy='direct_solve',
        max_iter=Epochs_LM,
        chisq_tol=1e-10,
        iter_info=10,
        verbose_action_angles=False,
    )

    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        params=model.parameters(),
        residual_module_factories=[train_factory],
        residual_module_factories_val=[val_factory],
        cfg=cfg,
    )

    # Light reporter: mean abs residual in J-space
    def reporter(opt, ctx):
        model_ = ctx.get('model')
        if model_ is None:
            return
        rm_list = ctx.get('residual_modules') or ()
        for rm in rm_list:
            if rm.dataloader is None:
                continue
            try:
                batch = next(iter(rm.dataloader))
            except StopIteration:
                continue
            data = rm.get_data_batch(batch, ctx['device'])
            x, y = data[0], data[1]
            r = rm.fun_residuals(None, model_, (x, y))
            madJ = r.abs().mean().item()
            print(f"Iter {ctx['it']}, f_sq={ctx['f_sq']:.6g}, lam={ctx['lam']:.3e}, <|dJ|>={madJ:.6e}")

    opt.add_reporter(reporter)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    training_losses = []
    validation_losses = []
    best_val_loss = float('inf')

    for epoch in range(Epochs_LM):
        loss, loss_val = opt.step()
        training_losses.append(loss)
        validation_losses.append(loss_val)
        if opt.state.get('halt'):
            print(f"Training halted at epoch {epoch+1}")
            break
        if loss_val is not None and loss_val < best_val_loss:
            best_val_loss = loss_val
        elif loss_val is not None and loss_val > best_val_loss:
            print(f"Validation chisq increased at epoch {epoch+1} "
                  f"({loss_val:.6e} > {best_val_loss:.6e}); stopping.")
            break

    # ------------------------------------------------------------------
    # Quick evaluation on one (flattened) batch
    # ------------------------------------------------------------------
    with torch.no_grad():
        batch = next(iter(datagen_val))
        x, y = batch
        x = x.view(-1, x.size(-1)).to(device=device, dtype=dtype)
        y = y.view(-1, y.size(-1)).to(device=device, dtype=dtype)
        pred = model(x)
        dJ = pred[:, 3:6] - y[:, 3:6]
        rmse = dJ.pow(2).mean().sqrt().item()
        maxabs = dJ.abs().max().item()
        print(f"Validation batch: J RMSE={rmse:.6e}, max|dJ|={maxabs:.6e}")


if __name__ == '__main__':
    main()
