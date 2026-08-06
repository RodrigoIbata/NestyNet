# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import inspect

import torch

from .builder import build, get_model_class  # use the factory


class NestyNet_Model(torch.nn.Module):
    """
    This is the main class for the NestyNet model. It initializes the model based on the specified base model name.
    NestyNet models are intended to be models with methods for analytic derivatives and Jacobians, allowing for much
    faster training and inference.
    Currently, NestyNet supports models with 3 types of named parameters: a, b, and K. It would be trivial to add more.

    NestyNet also supports Segmented_Base_Model, which provides a framework to divide the models into independent segments.
    The full model can then be built up piece by piece, making the full model progressively more complex if necessary.

    G_Model, tJ_Model, P_Model, and T_Model are all subclasses of Segmented_Base_Model.
    G_Model is    a_i * Softplus( K_{ij} * x_j + b_i ) outputting [batch, Nout_size]

    tJ_Model is identical to G_Model, but with half of its inputs split into cosine and sine components. This allows
    for convenient modeling of periodic functions (including action-angle coordinates).

    P_Model is a Gaussian Mixture Model (GMM) outputting [batch, 1]
    T_Model is a t-distribution Mixture Model (tMM) outputting [batch, 1]

    The analytic methods for the G_Model and tJ_Model that do not require a cache of pre-computed variables are:
        grad(), grad_grad(), analytic_jacobian(), grad_analytic_jacobian()
    then build_cache() makes the required cache of pre-computed variables to run:
        analytic_jvp_from_cache(), analytic_vjp_from_cache(), analytic_Hessian_from_cache()
        grad_analytic_jvp_from_cache(), grad_analytic_vjp_from_cache(), grad_analytic_Hessian_from_cache()
    """
    def __init__(self,
                 model_base_name: str,
                 Nout_size:     int,
                 Nx_size:       int,
                 num_segments:  int,
                 model_scale:   float,
                 dtype,
                 device,
                 *,
                 seg_width: int | None = None,
                 verbose: bool = False,
                 return_grads: bool = False,
                 time_basis_dim: int = 2,
                 t_center: float = 0.0,
                 t_scale: float = 1.0,
                 diag_softplus_eps: float = 1e-9,
                 init_slope_scale: float = 0.0,
                 **model_kwargs
                 ):
        super().__init__()

        # Get the target model class
        model_cls = get_model_class(model_base_name)  # You'll need to expose this from builder

        # Collect all optional kwargs
        optional_kwargs = {
            'seg_width': seg_width,
            'verbose': verbose,
            'return_grads': return_grads,
            'time_basis_dim': time_basis_dim,
            't_center': t_center,
            't_scale': t_scale,
            'diag_softplus_eps': diag_softplus_eps,
            'init_slope_scale': init_slope_scale
        }
        optional_kwargs.update(model_kwargs)

        # Filter to only include kwargs that the model accepts
        sig = inspect.signature(model_cls.__init__)
        unexpected_model_kwargs = sorted(
            k for k in model_kwargs
            if k not in sig.parameters
        )
        if unexpected_model_kwargs:
            names = ", ".join(unexpected_model_kwargs)
            raise TypeError(
                f"{model_base_name} does not accept model keyword argument(s): {names}"
            )
        accepted_kwargs = {k: v for k, v in optional_kwargs.items() if k in sig.parameters}


        # ------------------------------------------------------------------
        # Build the concrete model via the registry, forwarding *all* args
        # ------------------------------------------------------------------
        self.base_model = build(
            model_base_name,
            Nout_size,
            Nx_size,
            num_segments,
            model_scale,
            dtype,
            device,
            **accepted_kwargs
        )
        # make it accessible as an attribute with its class name
        setattr(self, model_base_name, self.base_model)
        self.model_attr_name = model_base_name

        # ------------------------------------------------------------------
        # Parameters and flags
        # ------------------------------------------------------------------
        self.Nout_size     = Nout_size
        self.Nx_size       = Nx_size
        self.seg_width     = Nx_size if seg_width is None else seg_width
        self.num_segments  = num_segments
        self.model_scale   = model_scale
        self.dtype         = dtype
        self.device        = device

        self.verbose       = verbose
        self.return_grads  = return_grads
        self.total_params  = None

        # Training/fit helpers
        self.init                  = True
        self.can_implement_blocks  = False
        self.a_fit_indices = self.b_fit_indices = self.c_fit_indices = self.K_fit_indices = None

    def set_all_parameters_to_fit(self):
        if self.can_implement_blocks and not self.init:
            model_attr = getattr(self, self.model_attr_name)
            model_attr.set_fitting_parameters(self.a_fit_indices, self.b_fit_indices, self.c_fit_indices, self.K_fit_indices)
            print("All parameters set to fit.")

    def setup_parameter_blocks(self):
        """Check for required methods and set parameter blocks if applicable."""
        model_attr = getattr(self, self.model_attr_name)
        can_implement_blocks = (
            hasattr(model_attr, 'update_model_parameters') and callable(getattr(model_attr, 'update_model_parameters')) and
            hasattr(model_attr, 'set_fitting_parameters')  and callable(getattr(model_attr, 'set_fitting_parameters'))
        )
        if can_implement_blocks:
            print("Can implement parameter block batching.")
            print(f"Number of segments: {self.num_segments}")
            a_fit_indices = torch.arange(sum(tensor.numel() for tensor in getattr(model_attr, 'a_pieces_fixed')), dtype=torch.long)
            b_fit_indices = torch.arange(sum(tensor.numel() for tensor in getattr(model_attr, 'b_pieces_fixed')), dtype=torch.long)
            c_fit_indices = torch.arange(sum(tensor.numel() for tensor in getattr(model_attr, 'c_pieces_fixed')), dtype=torch.long)
            K_fit_indices = torch.arange(sum(tensor.numel() for tensor in getattr(model_attr, 'K_pieces_fixed')), dtype=torch.long)
            model_attr.set_fitting_parameters(a_fit_indices, b_fit_indices, c_fit_indices, K_fit_indices)
            self.a_fit_indices = a_fit_indices
            self.b_fit_indices = b_fit_indices
            self.c_fit_indices = c_fit_indices
            self.K_fit_indices = K_fit_indices
        else:
            print("Model does not have the required methods for implementing parameter blocks. Ignoring any parameter block options.")

        # Calculate and print the number of model parameters
        self.total_params = sum(p.numel() for p in self.parameters())

        self.init = False
        self.can_implement_blocks = can_implement_blocks

        return self.can_implement_blocks

    def forward(self, inputs_x, *args, **kwargs):
        model = getattr(self, self.model_attr_name)
        y_vals = model(inputs_x, *args, **kwargs)
        return y_vals

    def get_gradients(self,inputs_x):
        model = getattr(self, self.model_attr_name)
        y_vals      = model(inputs_x)
        dydx_vals   = model.grad(inputs_x)
        d2ydx2_vals = model.grad_grad(inputs_x)
        return y_vals,dydx_vals,d2ydx2_vals
