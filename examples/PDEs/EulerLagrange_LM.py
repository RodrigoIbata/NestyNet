# NestyNet with Levenberg-Marquardt optimization

# region imports
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np, torch
import torch_extensions
import pandas as pd

import nestynet
import utils
import astropy.io.fits as fits 
import matplotlib.pyplot as plt

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)
# endregion

# region Set up the choices for this run:

Epochs_LM = 5000                       # Number of epochs to run LM for
Time_max_LM = None

# Data choices:
filepath = 'simulation.csv'
batch_size=5000
ndata_select=batch_size*1              # training   dataset size
ndata_select_test=batch_size*1         # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of parameters to process in a block (use None to set this dynamically to the number of parameters in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
num_segments = 20                      # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadractic_extrapolation = True    # use a quadractic fit to extrapolate along the parameter path? (recommended)
shuffle_parameters = True              # shuffle the parameters                             (only relevant when adopting parameter batching)

double_precision = True                # use double precision for all computations
repeatable_runs = True                 # make runs repeatable (if True, set seed below)
# endregion

# region The neural network that represents y(x)
class BrachistochroneNet(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(1, 20, dtype=dtype),
            torch.nn.Softplus(),
            # torch.nn.Tanh(),
            # torch.nn.Linear(64, 64, dtype=dtype),
            # torch.nn.Tanh(),
            torch.nn.Linear(20, 1, dtype=dtype)
        )
    def forward(self, x):
        # x shape (...,)
        # We can parametrize so that y(0)=0, y(1)=1 automatically, for example:
        # Let NN(x) = mlp(x). Then impose:
        #    y(x) = 0 + x*(1 - 0) + x*(1-x)*NN(x)
        # That ensures y(0) = 0, y(1)=1 exactly.
        x = x.unsqueeze(-1)  # shape (...,1)
        base = x  # linear ramp from 0 to 1
        correction = x*(1.0 - x)*self.mlp(x)
        output = base + correction
        return output
# endregion

# region The ResidualModule that enforces Euler–Lagrange
class BrachistochroneResidualModule(nestynet.optimizer.ResidualModule):
    def __init__(self, datagen, can_implement_blocks, model_base_name, use_cross_entropy, device,
                x_min=0.0, x_max=1.0, n_collocation=1000, g=9.81):
        super().__init__(self.custom_fun_residuals, self.custom_fun_jacobian, datagen, can_implement_blocks, model_base_name, use_cross_entropy, device=device)
        # We'll store any Brachistochrone-specific parameters here
        self.n_collocation = n_collocation
        self.x_min = x_min
        self.x_max = x_max
        self.g = g

        self.x_coll = None  # cache for collocation points

        # Overwrite the residual/jacobian with brachistochrone versions
        self.fun_residuals = lambda p, model, data: self.custom_fun_residuals(p, model, None)
        self.fun_jacobian = lambda p, model, data, segments=None, dimension_map=None, global_map=None: self.custom_fun_jacobian(p, model, None)

    def update_collocation_points(self):
        x = torch.rand(self.n_collocation, dtype=torch.float64, device=self.device)
        x = x*(self.x_max - self.x_min) + self.x_min
        # Cache the collocation points with gradients enabled:
        self.x_coll = x.detach().clone().requires_grad_(True)

    def PDE_residual(self, params, buffers, x, model, eps=1e-20):
        def model_scalar(x_val):
            inp = x_val.unsqueeze(0).unsqueeze(-1)
            out = torch.func.functional_call(model, (params, buffers), (inp,))
            return out[0, 0].squeeze()
        def residual_single(x_single):
            inp = x_single.unsqueeze(0).unsqueeze(-1)
            y_val = torch.func.functional_call(model, (params, buffers), (inp,))[0, 0].squeeze()
            dy_dx = torch.func.grad(model_scalar)(x_single)
            def L_dyprime_fn(dy):
                return torch.sqrt((1 + dy**2) / (2 * self.g * (y_val + eps)))
            def dL_dyprime_x(x_val):
                inp_local = x_val.unsqueeze(0).unsqueeze(-1)
                y_local = torch.func.functional_call(model, (params, buffers), (inp_local,))[0, 0].squeeze()
                dy_dx_local = torch.func.grad(model_scalar)(x_val)
                def L_dyprime_inner(dy):
                    return torch.sqrt((1 + dy**2) / (2 * self.g * (y_local + eps)))
                return torch.func.grad(L_dyprime_inner)(dy_dx_local)
            d_dx_dL_dyprime = torch.func.grad(dL_dyprime_x)(x_single)
            def L_y_fn(y):
                return torch.sqrt((1 + dy_dx**2) / (2 * self.g * (y + eps)))
            dL_dy = torch.func.grad(L_y_fn)(y_val)
            return d_dx_dL_dyprime - dL_dy
        R = torch.vmap(residual_single)(x.squeeze(-1))
        return R.unsqueeze(-1)

    def custom_fun_residuals(self, p, model, data_batch, eps=1e-20):
        assert data_batch is None, "This residual module does not expect empirical data"
        assert self.x_coll is not None, "Collocation points must be set before computing residuals"
        params = {k: v.detach() for k, v in model.named_parameters()}
        buffers = {k: v.detach() for k, v in model.named_buffers()}
        R = self.PDE_residual(params, buffers, self.x_coll, model, eps)
        return R

    def custom_fun_jacobian(self, p, model, data_batch, eps=1e-20):
        assert data_batch is None, "This Jacobian module does not expect empirical data"
        assert self.x_coll is not None, "Collocation points must be set before computing Jacobian"
        params = {k: v.detach().requires_grad_() for k, v in model.named_parameters()}
        buffers = {k: v.detach() for k, v in model.named_buffers()}
        def f(ps):
            return self.PDE_residual(ps, buffers, self.x_coll, model, eps)[...,0]
        jac = torch.func.jacrev(f)(params)
        jac_list = [jac[k].reshape(self.x_coll.shape[0], -1) for k, _ in model.named_parameters()]
        J = torch.cat(jac_list, dim=1)
        if J.dim() == 2:
            J = J.unsqueeze(1)
        jacobian = -J # negative because the LM solver expects MINUS the derivative of the residual = (data - model)
        residuals = self.custom_fun_residuals(p, model, data_batch)
        g = torch.einsum('byj,by->yj', jacobian, residuals)
        H = torch.einsum('byi,byj->yij', jacobian, jacobian)
        return g, H
# endregion

# region Define the model and optimizer
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print("Device: ", device)
print("Data type: ", dtype)


# Build the model y(x)
model = BrachistochroneNet(dtype=dtype).to(device).to(dtype)
can_implement_blocks = False


# Define optimizer parameters
lr = 1.0e-3
wd = 0.0


# Factory function that NestyNet’s optimizer can call
def pde_module_factory(dataloader):
    def factory(optimizer):
        return BrachistochroneResidualModule(
            dataloader,
            can_implement_blocks=optimizer.can_implement_blocks,
            model_base_name='Brachistochrone',
            use_cross_entropy=optimizer.use_cross_entropy,
            device=optimizer.device
        )
    return factory

# Update the residual module factories
residual_module_factories = [
    pde_module_factory(None), # no dataloader for PDE residuals
    ]

params = list(model.parameters())
lm_optimizer = nestynet.optimizer.Predictive_LM_Adam_Optimizer(params, model, model_base_name=model_base_name, max_iter=Epochs_LM, chisq_tol=1.0e-8,
                                        iter_info=1, block_size_target=block_size_target, shuffle_parameters=shuffle_parameters, can_implement_blocks=can_implement_blocks, 
                                        use_quadractic_extrapolation=use_quadractic_extrapolation,
                                        lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd, Time_max=Time_max_LM, 
                                        residual_module_factories=residual_module_factories)
# endregion

# region Training
training_losses_LM = []
validation_losses_LM = []

for epoch in range(Epochs_LM):
    # Update collocation points once per epoch so they are used consistently
    for module in lm_optimizer.residual_modules:
        module.update_collocation_points()
        
    loss, loss_test = lm_optimizer.step() # chisq
    training_losses_LM.append(loss)
    validation_losses_LM.append(loss_test)

    if lm_optimizer.state['halt']:
        print(f"Training halted at epoch {epoch+1}")
        break
# endregion
