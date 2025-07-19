# NestyNet with Levenberg-Marquardt optimization (cross-entropy loss example)

# region imports
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np, torch
import pandas as pd

import nestynet
import astropy.io.fits as fits 
import matplotlib.pyplot as plt

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)
#endregion

# region Set up the choices for this run:

Epochs_LM = 5000                       # Number of epochs to run LM for
Time_max_LM = 600                      # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
filepath = 'data/CrossEntropy.csv'
batch_size=5000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1         # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically

Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
num_segments = 5                       # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters
#endregion

# region A trivial little dataset:

# Generate two Gaussian clusters
centers = [(0, 0), (2, 2)]
X = []
y = []

n_samples_per_class=50000

for class_idx, (mx, my) in enumerate(centers):
    x = np.random.normal(mx, 0.5, n_samples_per_class)
    y_coord = np.random.normal(my, 0.5, n_samples_per_class)
    X.extend(list(zip(x, y_coord)))
    y.extend([class_idx] * n_samples_per_class)

# Convert to DataFrame and save
df = pd.DataFrame(X, columns=['x0', 'x1'])
df['y'] = y
df = df.sample(frac=1, random_state=42)
df.to_csv(filepath, index=False)
#endregion

# region Load data and check visually to make sure all is OK:

x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
print("Number of x variables: ", Nxvars)
Nyvars = int(y_data.values.max()) + 1
print("Number of y variables: ", Nyvars)
Nout_size = Nyvars
print("Number of variables output by non-linear function: ", Nout_size)
#endregion

# region Define the model and optimizer
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print("Device: ", device)
print("Data type: ", dtype)

model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device)
model.to(dtype)

can_implement_blocks = model.setup_parameter_blocks()


dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))

# Define optimizer parameters
lr = 1.0e-3
wd = 0.0

params = list(model.parameters())


def _probs_and_onehot(f, y):
    """helper - returns (p, y_one_hot) on same dtype/device as f"""
    p = torch.softmax(f, dim=-1)                      # [B,K]
    K = f.size(-1)
    y_oh = torch.nn.functional.one_hot(y.squeeze(-1).long(), K).to(f.dtype)
    return p, y_oh

def phi_cross_entropy(f, y, eps=1e-12):
    """
    per-sample residual vector
         r = (p - y) / sqrt(p*(1-p))
    so that ½‖r‖² ≈ CE and
         g = J_fᵀ(p - y),  H ≈ J_fᵀ diag(p(1-p)) J_f
    """
    p, y_oh = _probs_and_onehot(f, y)
    w = torch.clamp(p * (1.0 - p), min=eps)           # [B,K]
    return (p - y_oh) / torch.sqrt(w)

def dphi_df_cross_entropy(f, y, eps=1e-12):
    """
    element-wise ∂φ/∂f  (must be diagonal in LossAdaptor)
      S = sqrt(p*(1-p))
    """
    p, _ = _probs_and_onehot(f, y)
    w = torch.clamp(p * (1.0 - p), min=eps)
    return -torch.sqrt(w)

cross_entropy_adaptor = nestynet.adaptors.LossAdaptor(
        base = nestynet.adaptors.SegmentedAdaptor(model),
        phi  = phi_cross_entropy,
        dphi_df = dphi_df_cross_entropy)

def seg_factory(dataloader):
    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[cross_entropy_adaptor],
            dataloader=dataloader,
            device=device,
        )
    return factory


residual_module_factories     = [seg_factory(datagen_train_noshuffle)]


cfg = nestynet.optimizer.LMConfig(verbose=False)
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, 
        residual_module_factories, 
        cfg=cfg)
# endregion

# region Run Levenberg-Marquardt optimization

training_losses_LM = []
validation_losses_LM = []
param_history = []
save_frequency = 100

for epoch in range(Epochs_LM):
    loss, loss_val = lm_optimizer.step() # chisq
    training_losses_LM.append(loss)
    validation_losses_LM.append(loss_val)

    if lm_optimizer.state['halt']:
        print(f"Training halted at epoch {epoch+1}")
        break

# region Plot the learning curve
plt.figure(figsize=(10, 5))
plt.plot(range(1, epoch + 2), training_losses_LM, label='Training Loss')
plt.plot(range(1, epoch + 2), validation_losses_LM, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.yscale('log')
plt.title('Learning Curve')
plt.legend()
plt.show()
# endregion
