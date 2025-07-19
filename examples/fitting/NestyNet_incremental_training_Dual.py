# NestyNet with Levenberg-Marquardt optimization (function fit example)

# region imports
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np, torch

import nestynet

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)
#endregion

# region Set up the choices for this run:

Epochs_LM = 10000                       # Number of epochs to run LM for
Time_max_LM = None

# Data choices:
filepath = 'data/pb029_I_30_3_data.csv'
batch_size=2000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1         # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically

Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
num_segments = 16                      # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters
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

Nout_mid = Nxvars + 2
model1 = nestynet.nets.NestyNet_Model(model_base_name, Nout_mid,  Nxvars,   num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)
model2 = nestynet.nets.NestyNet_Model(model_base_name, Nyvars,    Nout_mid, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)


dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))

seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(model1, segments=torch.arange(num_segments))
seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(model2, segments=torch.arange(num_segments))


adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
params = list(adapt.parameters())

def seg_factory(dataloader):
    adaptor = [adapt]
    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=adaptor,
            dataloader=dataloader,
            device=device,
        )
    return factory


residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve',)
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, 
        residual_module_factories, 
        residual_module_factories_val=residual_module_factories_val, 
        cfg=cfg)
# endregion

# region Training

# Training Configuration Dictionary
training_config = {
    'checkpoint_path': 'data/model_checkpoint.pth', # File to save/load state
    'load_checkpoint': False,                # Set to True to resume, False to start fresh
    'Epochs_LM': Epochs_LM,                  # TOTAL max epochs for the entire run

    # --- Incremental Training Settings ---
    'incremental_training': True,            # Set to False for standard training
    'num_segments': num_segments,            # total segments
    'segments_to_activate_per_phase': 5,     # Number of NEW segments per main phase
    'epochs_subphase_A': 0,                # Epochs training ONLY new segments
    'epochs_subphase_B': 500,                # Epochs training ALL active segments
}

# Instantiate and run Trainer:
trainer = nestynet.training_utils.IncrementalTrainer(adapt, lm_optimizer, training_config, device)
training_losses, validation_losses = trainer.train()

#endregion
