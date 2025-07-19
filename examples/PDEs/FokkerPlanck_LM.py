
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


def load_simulation_data(filename='simulation.csv'):
    # Read the CSV file
    df = pd.read_csv(filename)
    
    # Extract unique times and path IDs
    unique_times = np.sort(df['time'].unique())
    unique_paths = np.sort(df['path_id'].unique())
    
    # Reshape the data back into the original format
    X = df.pivot(index='path_id', columns='time', values='value').to_numpy()
    
    return unique_times, X

# region The neural network
class DensityNet(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(2, 24, dtype=dtype),
            torch.nn.Tanh(),
            torch.nn.Linear(24, 24, dtype=dtype),
            torch.nn.Tanh(),
            torch.nn.Linear(24, 1, dtype=dtype)
        )
    def forward(self, x, t):
        inp = torch.stack([x, t], dim=-1)
        return self.mlp(inp).squeeze(-1)  # shape (...,)
    
# Parametrize drift/diff
# We'll treat a and b as learnable scalar parameters
class DriftDiffParams(torch.nn.Module):
    def __init__(self, dtype, a_init=0.1, b_init=0.1):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(a_init, dtype=dtype))
        self.b = torch.nn.Parameter(torch.tensor(b_init, dtype=dtype))
    def forward(self, x):
        # dX = a*x dt + sqrt(b) dW
        return self.a * x, self.b  # drift, diffusion


class CombinedFPModel(torch.nn.Module):
    def __init__(self, p_net, drift_diff):
        super().__init__()
        self.p_net = p_net
        self.drift_diff = drift_diff
        
    def forward(self, x_t):
        # x_t should be a tensor with shape (..., 2) containing x and t
        x = x_t[..., 0]
        t = x_t[..., 1]
        p = self.p_net(x, t)
        return p.unsqueeze(-1) # add an extra dimension
# endregion

# region The ResidualModule that enforces Fokker–Planck
class FokkerPlanckResidualModule(nestynet.optimizer.ResidualModule):
    def __init__(self, datagen, can_implement_blocks, model_base_name, use_cross_entropy, device):
        super().__init__(self.custom_fun_residuals, self.custom_fun_jacobian, datagen, can_implement_blocks, model_base_name, use_cross_entropy, device=device)

        # PDE hyperparameters
        self.n_collocation = 1000  # Number of collocation points
        self.x_min, self.x_max = -3.5, 3.5
        self.T = 0.5
        
        self.x_coll = None  # cache for collocation points
        self.t_coll = None  # cache for collocation points

        # Overwrite the residual/jacobian with versions below
        self.fun_residuals = lambda p, model, data: self.custom_fun_residuals(p, model, None)
        self.fun_jacobian = lambda p, model, data, segments=None, dimension_map=None, global_map=None: self.custom_fun_jacobian(p, model, None)

    def update_collocation_points(self):
        x = torch.rand(self.n_collocation, dtype=torch.float64, device=self.device) * (self.x_max - self.x_min) + self.x_min
        t = torch.rand(self.n_collocation, dtype=torch.float64, device=self.device) * self.T
        # Cache the collocation points with gradients enabled:
        self.x_coll = x.detach().clone().requires_grad_(True)
        self.t_coll = t.detach().clone().requires_grad_(True)

    def PDE_residual(self, params, buffers, x, t, model, eps=1e-20):
        def residual_single(x_single, t_single):
            def model_p_t(t_val):
                x_t_inner = torch.stack([x_single, t_val], dim=-1).unsqueeze(0)
                out_inner = torch.func.functional_call(model, (params, buffers), (x_t_inner,))
                return out_inner[0, 0]
            dp_dt = torch.func.grad(model_p_t)(t_single)
            
            def drift_mult_fn(x_val):
                x_t_inner = torch.stack([x_val, t_single], dim=-1).unsqueeze(0)
                out_inner = torch.func.functional_call(model, (params, buffers), (x_t_inner,))
                p_local = out_inner[0, 0]
                drift_local, _ = model.drift_diff(x_val.unsqueeze(0))
                return drift_local.squeeze() * p_local
            d_drift_dx = torch.func.grad(drift_mult_fn)(x_single)
            
            def diffusion_mult_fn(x_val):
                x_t_inner = torch.stack([x_val, t_single], dim=-1).unsqueeze(0)
                out_inner = torch.func.functional_call(model, (params, buffers), (x_t_inner,))
                p_local = out_inner[0, 0]
                _, diff_local = model.drift_diff(x_val.unsqueeze(0))
                return diff_local.squeeze() * p_local
            d2_diff_dx2 = torch.func.grad(lambda xx: torch.func.grad(diffusion_mult_fn)(xx))(x_single)

            # Fokker–Planck residual: R = dp/dt + d/dx(drift*p) - 0.5*d^2/dx^2(diff*p)
            return dp_dt + d_drift_dx - 0.5 * d2_diff_dx2

        R = torch.vmap(residual_single)(x.squeeze(-1), t.squeeze(-1))
        return R.unsqueeze(-1)

    def custom_fun_residuals(self, p, model, data_batch, eps=1e-20):
        assert data_batch is None, "This residual module does not expect empirical data"
        assert self.x_coll is not None, "Collocation points must be set before computing residuals"
        # Extract parameters and buffers for a functional call.
        params = {k: v.detach() for k, v in model.named_parameters()}
        buffers = {k: v.detach() for k, v in model.named_buffers()}
        # Call the helper to compute the PDE residual in a fully functional style.
        R = self.PDE_residual(params, buffers, self.x_coll, self.t_coll, model, eps)
        return R

    def custom_fun_jacobian(self, p, model, data_batch, eps=1e-20):
        assert data_batch is None, "This Jacobian module does not expect empirical data"
        assert self.x_coll is not None, "Collocation points must be set before computing Jacobian"
        params = {k: v.detach().requires_grad_() for k, v in model.named_parameters()}
        buffers = {k: v.detach() for k, v in model.named_buffers()}
        def f(ps): return self.PDE_residual(ps, buffers, self.x_coll, self.t_coll, model, eps)[...,0]
        jac = torch.func.jacrev(f)(params)
        jac_list = [jac[k].reshape(self.x_coll.shape[0], -1) for k, _ in model.named_parameters()]
        J = torch.cat(jac_list, dim=1)
        if J.dim() == 2:
            J = J.unsqueeze(1)
        jacobian = -J # Negative because the LM solver expects MINUS the derivative of the residual = (data - model)
        residuals = self.custom_fun_residuals(p, model, data_batch)
        g = torch.einsum('byj,by->yj', jacobian, residuals)
        H = torch.einsum('byi,byj->yij', jacobian, jacobian)
        return g, H
# endregion

# region The ResidualModule that enforces empirical distribution
class EmpiricalResidualModule(nestynet.optimizer.ResidualModule):
    def __init__(self, dataloader, device):
        super().__init__(self.custom_fun_residuals, self.custom_fun_jacobian, dataloader, can_implement_blocks=False,
                         model_base_name='EmpiricalFP', use_cross_entropy=False, device=device)

        self.weight = 0.01 # ********NOTE********* weight for the empirical loss

        # Overwrite the residual/jacobian with versions below
        self.fun_residuals = lambda p, model, data: self.custom_fun_residuals(p, model, data)
        self.fun_jacobian = lambda p, model, data, segments=None, dimension_map=None, global_map=None: self.custom_fun_jacobian(p, model, data)

    def custom_fun_residuals(self, p, model, data):
        inputs, targets = data
        outputs = model(inputs)
        return targets - outputs

    def custom_fun_jacobian(self, p, model, data, **kwargs):
        x, y = data
        params = dict(model.named_parameters())
        def model_output(ps, x_i):
            return torch.func.functional_call(model, ps, (x_i,)).squeeze()
        jac_fn = torch.func.jacrev(model_output)
        jacobian_dict = torch.vmap(jac_fn, in_dims=(None, 0))(params, x)
        jacobian_flat = [j.reshape(x.shape[0], -1) for j in jacobian_dict.values()]
        J = torch.cat(jacobian_flat, dim=1)
        if J.dim() == 2:
            J = J.unsqueeze(1)
        residuals = self.custom_fun_residuals(p, model, data)
        g = torch.einsum('byj,by->yj', J, residuals)
        H = torch.einsum('byi,byj->yij', J, J)
        return g, H
# endregion

# region Now for the dataset, we need both collocation points and empirical distribution points
class FPDataset(torch.utils.data.Dataset):
    def __init__(self, times_np, X_np, dtype, n_bins=70, x_min=-3.5, x_max=3.5):
        super().__init__()
        self.times_np = times_np
        self.X_np = X_np
        
        # Select time snapshots (e.g., beginning, middle, end)
        self.t_indices = [0, len(times_np)//2, len(times_np)-1]
        self.times_data = times_np[self.t_indices]
        
        # Create x-grid for empirical distributions
        self.x_grid = np.linspace(x_min, x_max, n_bins+1)
        self.x_centers = 0.5*(self.x_grid[:-1] + self.x_grid[1:])
        
        # Compute empirical distributions
        self.p_emp = []
        for idx in self.t_indices:
            hist, _ = np.histogram(X_np[:,idx], bins=self.x_grid, density=True)
            self.p_emp.append(hist)
        self.p_emp = np.array(self.p_emp)
        
        # Convert to torch tensors
        self.times_data = torch.tensor(self.times_data, dtype=dtype)
        self.x_centers = torch.tensor(self.x_centers, dtype=dtype)
        self.p_emp = torch.tensor(self.p_emp, dtype=dtype)
        
    def __len__(self):
        return len(self.t_indices) * len(self.x_centers)
    
    def __getitem__(self, idx):
        t_idx = idx // len(self.x_centers)
        x_idx = idx % len(self.x_centers)
        
        # Stack x and t as the input features
        inputs = torch.stack([self.x_centers[x_idx], self.times_data[t_idx]])
        # The target is the empirical probability
        targets = self.p_emp[t_idx, x_idx]
        
        return inputs, targets
# endregion

a_true = 0.5
b_true = 0.1

times_np, X_np = load_simulation_data('simulation.csv')

# get the number of paths and the final time T from the stored data
N_paths = X_np.shape[0]
T = times_np[-1]
dt = T / (times_np.shape[0] - 1)


# region Define the model and optimizer
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print("Device: ", device)
print("Data type: ", dtype)

p_net = DensityNet(dtype=dtype).to(device).to(dtype)
drift_diff = DriftDiffParams(dtype=dtype, a_init=0.0, b_init=0.5).to(device).to(dtype)  # Some initial guesses
model = CombinedFPModel(p_net, drift_diff).to(device).to(dtype)
can_implement_blocks = False


# Define optimizer parameters
lr = 1.0e-3
wd = 0.0


# Create dataset and dataloader
dataset = FPDataset(times_np, X_np, dtype=dtype)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)


def pde_module_factory(dataloader):
    def factory(optimizer):
        return FokkerPlanckResidualModule(
            dataloader,  
            can_implement_blocks=optimizer.can_implement_blocks,
            model_base_name='FokkerPlanckPDE',
            use_cross_entropy=optimizer.use_cross_entropy,
            device=optimizer.device)
    return factory

def empirical_module_factory(dataloader):
    def factory(optimizer):
        return EmpiricalResidualModule(dataloader, optimizer.device)
    return factory


# Update the residual module factories
residual_module_factories = [
    pde_module_factory(None), # no dataloader for PDE residuals
    empirical_module_factory(dataloader),
]

params = list(model.parameters())
lm_optimizer = nestynet.optimizer.Predictive_LM_Adam_Optimizer(params, model, model_base_name=model_base_name, max_iter=Epochs_LM, iter_info=10,
                                        shuffle_parameters=shuffle_parameters, can_implement_blocks=can_implement_blocks, 
                                        residual_module_factories=residual_module_factories)


training_losses_LM = []
validation_losses_LM = []

for epoch in range(Epochs_LM):
    
    for module in lm_optimizer.residual_modules:
        if callable(getattr(module, 'update_collocation_points', None)):
            module.update_collocation_points()
    
    loss, loss_test = lm_optimizer.step() # chisq
    training_losses_LM.append(loss)
    validation_losses_LM.append(loss_test)

    if lm_optimizer.state['halt']:
        print(f"Training halted at epoch {epoch+1}")
        break

