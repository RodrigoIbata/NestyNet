# NestyNet with Levenberg-Marquardt optimization (function fit example)

# region imports
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import nestynet

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)
#endregion


# region Set up the choices for this run:
Epochs_LM = 200                       # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
filepath = 'data/pb029_I_30_3_data.csv'
batch_size=2000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1          # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
num_segments = 10                      # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadractic_extrapolation = True    # use a quadractic fit to extrapolate along the parameter path? (recommended)
#endregion

# region Load data:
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
print(f"Device: {device}, data type: {dtype}")

leaf0_net = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, 3, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)
leaf1_net = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, 2, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)

dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))


leaf0 = nestynet.adaptors.SegmentedAdaptor(leaf0_net, segments=torch.arange(num_segments, device=device))
leaf1 = nestynet.adaptors.SegmentedAdaptor(leaf1_net, segments=torch.arange(num_segments, device=device))

# ---------- composite expression ----------
leaf0_cols = [0, 1, 2]      # x0,x1  → leaf0
leaf1_cols = [1, 2]         # x1,x2  → leaf1
expr = [torch.multiply, leaf0_cols, leaf1_cols]
# expr = [leaf0_cols]

# comp  = nestynet.adaptors.CompositeSegmentedAdaptor(expr, [leaf0]).to(device)
comp  = nestynet.adaptors.CompositeSegmentedAdaptor(expr, [leaf0, leaf1]).to(device)
params = list(comp.parameters())         # flat parameter list for optimiser

# ---------- wrap into ResidualsModule + LM optimiser -----------------
def seg_factory(dataloader):
    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            # providers=[leaf0],
            providers=[comp],
                dataloader=dataloader,
            device=device,
        )
    return factory
    
residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

cfg = nestynet.optimizer.LMConfig(verbose=False, LM_strategy='matfree')
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, 
        residual_module_factories, 
        residual_module_factories_val=residual_module_factories_val, 
        cfg=cfg)


# endregion


# region Train the model
training_losses_LM = []
validation_losses_LM = []

for epoch in range(Epochs_LM):
    loss, loss_val = lm_optimizer.step() # chisq
    training_losses_LM.append(loss)
    validation_losses_LM.append(loss_val)

    if lm_optimizer.state['halt']:
        print(f"Training halted at epoch {epoch+1}")
        break
#endregion
