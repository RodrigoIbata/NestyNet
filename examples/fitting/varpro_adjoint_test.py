# NestyNet with Levenberg-Marquardt optimization (function fit example)

# region imports
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np, torch, copy, math
import matplotlib.pyplot as plt
import pandas as pd
import timeit

import nestynet

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)
#endregion

# region Set up the choices for this run:

Epochs_LM = 1000                       # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
filepath = 'data/pb029_I_30_3_data.csv'
batch_size=2000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1         # validation dataset size

# Model and parameter choices
model_base_name = 'G_WNs_Model_varpro'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
num_segments = 30                      # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadractic_extrapolation = True    # use a quadractic fit to extrapolate along the parameter path? (recommended)
shuffle_parameters = True              # shuffle the parameters                             (only relevant when adopting parameter batching)

double_precision = True                # use double precision for all computations
repeatable_runs = True                 # make runs repeatable (if True, set seed below)
#endregion

# region Load data and check visually to make sure all is OK:

x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
print("Number of x variables: ", Nxvars)
Nyvars = y_data.shape[1]
print("Number of y variables: ", Nyvars)
Nout_size = Nyvars 
print("Number of variables output by non-linear function: ", Nout_size)

dataset_check  = nestynet.dataloader.PhysDataset(filepath, mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)

for i in range(0,1):
    net_input, y_ref = dataset_check[0]

net_input.shape, y_ref.shape
#endregion

# region Define the model and optimizer
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print("Device: ", device)
print("Data type: ", dtype)

model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device, seg_width=None).to(device)
model.to(dtype)
model.setup_parameter_blocks()
model.set_all_parameters_to_fit()

can_implement_blocks = model.setup_parameter_blocks()


dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))


params = list(model.parameters())

seg_adapt = nestynet.adaptors.SegmentedAdaptor(model)      # analytic

def seg_factory(dataloader):
    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dataloader,
            device=device,
        )
    return factory

residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]


cfg = nestynet.optimizer.LMConfig(verbose=False, LM_strategy='direct_solve', iter_info=1, linear_polish=False,
                                #   lam_decrease_factor=2.0, lam_increase_factor=1.01,
                                  )
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, 
        residual_module_factories, 
        residual_module_factories_val=residual_module_factories_val, 
        cfg=cfg)

# region Run the Levenberg-Marquardt optimizer



def adjoint_test_varpro(adaptor, cache, tol=1e-8):
    
    # Get the number of output dimensions
    O_model = adaptor.model.base_model.Nout_size

    # Loop over each output dimension for the test
    for o in range(O_model):
        print(f"\n--- Running Adjoint Test for Output Dimension o={o} ---")
        
        # Create random vectors v and w for this specific output
        # The size of v depends on the number of non-linear params for this output
        # P_o = adaptor.model._get_num_params_for_output_block(cache) # Use your helper

        W_block = adaptor.model.base_model.seg_width # Or cache['W']
        Nx_model = adaptor.model.base_model.Nx_size
        S_block = cache['S'] # Number of segments in the current block from base cache
        P_seg_gwn = W_block * (2 + Nx_model) # Params per segment for G_WNs (b,c,K)
        P_o = P_seg_gwn * S_block



        v = torch.randn(P_o, device=device, dtype=dtype)
        
        B = cache['x'].shape[0]
        w = torch.randn(B, device=device, dtype=dtype)
        
        # Call JVP and VJP with an INTEGER out_dim
        Jv = adaptor.jvp(cache, v, out_dim=o)   # Jv shape should be (B,)
        JTw = adaptor.vjp(cache, w, out_dim=o)  # JTw shape should be (P_o,)

        # Perform the dot product check
        print(f"Output dimension {o}:")
        print(f"Jv shape: {Jv.shape}, JTw shape: {JTw.shape}, v shape: {v.shape}, w shape: {w.shape}")
        lhs = torch.dot(Jv.flatten(), w)
        rhs = torch.dot(JTw.flatten(), v)

        print(f"LHS (Jv, w)  : {lhs.item()}")
        print(f"RHS (v, JTw) : {rhs.item()}")

        err = (torch.dot(Jv.flatten(), w) - torch.dot(JTw.flatten(), v)).abs()
        print(f"o={o}: |<Jv,w>−<v,Jᵀw>| = {err.item():.3e}")
        assert err < tol        

    print("\nAdjoint test passed for all output dimensions.")

# ------------------------------------------------------------------
# call the test on one mini-batch
# ------------------------------------------------------------------
x_batch, y_batch = next(iter(datagen_train_noshuffle))
x_batch, y_batch = x_batch.to(device), y_batch.to(device)

cache = seg_adapt.build_cache((x_batch, y_batch), lambda_reg=1e-4)
adjoint_test_varpro(seg_adapt, cache)


print("\n" + "="*50)
print("--- RUNNING ISOLATION TEST ON G_WNs BASIS FUNCTIONS ---")

g_model = seg_adapt.base_model
W, S, Nx = cache['W'], cache['S'], g_model.Nx_size
B, O = cache['x'].shape[0], g_model.Nout_size
Pseg = W * (2 + Nx)
P_o = S * Pseg

# --- Create random vectors ---
v_g = torch.randn(P_o, device=device, dtype=dtype)

# The output of G_jvp for o=0 is shape [B, W*S].
# So w_g needs to match this.
w_g = torch.randn(B * W * S, device=device, dtype=dtype)

# --- JVP for G (o=0) ---
Jv_g = g_model.analytic_G_jvp_from_cache(cache, v_g, out_dim_to_process=0)

# --- VJP for G (o=0) ---
# v_is_per_basis=False means w_g will be collapsed internally.
# But w_g is now the right shape for the non-collapsed path.
JTw_g = g_model.analytic_G_vjp_from_cache(cache, w_g.view(B, -1), out_dim_to_process=0, v_is_per_basis=False)

# --- The Test ---
lhs_g = torch.dot(Jv_g.flatten(), w_g.flatten())
rhs_g = torch.dot(v_g.flatten(), JTw_g.flatten())

print(f"G-Model LHS: {lhs_g.item():.6f}")
print(f"G-Model RHS: {rhs_g.item():.6f}")
g_err = abs(lhs_g - rhs_g)
print(f"G-Model Adjoint Error: {g_err.item():.6e}")

if g_err > 1e-4:
    print("!!!!!! VERDICT: THE BUG IS (OR WAS) IN THE G_MODEL DERIVATIVES !!!!!!")
else:
    print("--- VERDICT: G_MODEL DERIVATIVES ARE CORRECT ---")
print("="*50 + "\n")




training_losses_LM = []
validation_losses_LM = []

for epoch in range(Epochs_LM):

    loss,loss_val=lm_optimizer.step()
    if lm_optimizer.state['halt']: break



