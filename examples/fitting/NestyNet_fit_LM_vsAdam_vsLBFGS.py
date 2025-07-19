# NestyNet with Levenberg-Marquardt optimization (function fit example)

# region imports
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np, torch
import matplotlib.pyplot as plt
import pandas as pd
import timeit

import nestynet

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)
#endregion

# region Set up the choices for this run:

run_SGD = False
run_LBFGS = False
run_LM = True

Epochs_SGD = 5000                      # Number of epochs to run SGD/Adam for (if requested)
Epochs_LBFGS = 5000                    # Number of epochs to run LBFGS for (if requested)
Epochs_LM = 5000                       # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
filepath = 'data/pb029_I_30_3_data.csv'
batch_size=2000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1         # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
num_segments = 30                      # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

load_params_from_csv = False           # Load parameters from a CSV file? If True, the file 'data/parameter_history_in.csv' must exist
save_params = False                    # Save parameters to a CSV file? If True, the file 'data/parameter_history.csv' will be created
plot_figs = False                      # Plot the learning curves?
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

sgd_optimizer  = torch.optim.Adam(params, lr=lr, weight_decay=wd)

lbfgs_optimizer = torch.optim.LBFGS(params, lr=lr, max_iter=20, history_size=10, line_search_fn="strong_wolfe")


def seg_factory(dataloader):
    def factory(_optim):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(num_segments), block_size_target=block_size_target)
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dataloader,
            device=device,
        )
    return factory


residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]


cfg = nestynet.optimizer.LMConfig(verbose=False)
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, 
        residual_module_factories, 
        residual_module_factories_val=residual_module_factories_val, 
        cfg=cfg)


# lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, model, datagen_train_noshuffle, datagen_val_noshuffle, 
#                                         model_base_name=model_base_name, max_iter=Epochs_LM, chisq_tol=1.0e-8,
#                                         block_size_target=block_size_target, shuffle_parameters=shuffle_parameters, can_implement_blocks=can_implement_blocks, 
#                                         use_quadractic_extrapolation=use_quadractic_extrapolation,
#                                         Time_max=Time_max_LM)
# endregion

# region If requested, first run a standard optimizer

if run_SGD:
    iter_info=100
    training_losses_SGD = []
    validation_losses_SGD = []

    patience = 100  # Number of epochs to wait for improvement
    min_delta = 1e-15  # Minimum change to qualify as an improvement
    best_loss = float('inf')
    epochs_no_improve = 0

    criterion = torch.nn.MSELoss(reduction='sum') # loss function consistent with chisq

    model.train()

    start_time = timeit.default_timer()

    for epoch in range(Epochs_SGD):
        running_loss = 0.0
        for batch_data in datagen_train:
            sgd_optimizer.zero_grad()
            
            # Get the inputs and labels from the batch
            x, y = lm_optimizer.residual_modules[0].get_data_batch(batch_data, device)
            
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            sgd_optimizer.step()
            
            running_loss += loss.item()
        
        epoch_loss = running_loss / len(dataset_train) # average loss over the epoch
        training_losses_SGD.append(epoch_loss*len(dataset_train))
        
        # Evaluate on validation set
        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for batch_data in datagen_val:
                x_val, y_val = lm_optimizer.residual_modules_val[0].get_data_batch(batch_data, device)
                outputs_val = model(x_val)
                loss_val = criterion(outputs_val, y_val)
                validation_loss += loss_val.item()
        validation_loss /= len(dataset_val)
        validation_losses_SGD.append(validation_loss*len(dataset_train))

        if (epoch+1) % iter_info == 0:
            time_now = timeit.default_timer()
            elapsed_time = (time_now - start_time)/3600.0
            # Print the loss in a way comparable to the loss from the Levenberg-Marquardt optimizer below
            print(f"Epoch [{epoch + 1}/{Epochs_SGD}], Training Loss: {epoch_loss * len(dataset_train):.4f}, Validation Loss: {validation_loss * len(dataset_train):.4f}, elapsed time: {elapsed_time:.4f}")
        
        model.train()

        # Check for early stopping
        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping after {epoch+1} epochs with best loss: {best_loss*len(dataset_train)}")
            break

    # Plot the learning curve
    if plot_figs:
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, epoch + 2), training_losses_SGD, label='Training Loss')
        plt.plot(range(1, epoch + 2), validation_losses_SGD, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.yscale('log')
        plt.title('Learning Curve')
        plt.legend()
        plt.show()
#endregion

# region If requested, run LBFGS

if run_LBFGS:
    iter_info = 100
    training_losses_LBFGS = []
    validation_losses_LBFGS = []

    patience = 100  # Number of epochs to wait for improvement
    min_delta = 1e-15  # Minimum change to qualify as an improvement
    best_loss = float('inf')
    epochs_no_improve = 0

    # Define the loss function
    criterion = torch.nn.MSELoss(reduction='sum')

    start_time = timeit.default_timer()

    # Training loop
    for epoch in range(Epochs_LBFGS):
        model.train()
        running_loss = 0.0

        for batch_data in datagen_train:
            x, y = lm_optimizer.residual_modules[0].get_data_batch(batch_data, device)

            def closure():
                lbfgs_optimizer.zero_grad()
                outputs = model(x)
                loss = criterion(outputs, y)
                loss.backward()
                return loss

            loss = lbfgs_optimizer.step(closure)
            running_loss += loss.item()

        epoch_loss = running_loss / len(dataset_train)  # average loss over the epoch
        training_losses_LBFGS.append(epoch_loss * len(dataset_train))

        # Evaluate on validation set
        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for batch_data in datagen_val:
                x_val, y_val = lm_optimizer.residual_modules_val[0].get_data_batch(batch_data, device)
                outputs_val = model(x_val)
                loss_val = criterion(outputs_val, y_val)
                validation_loss += loss_val.item()
        validation_loss /= len(dataset_val)
        validation_losses_LBFGS.append(validation_loss * len(dataset_train))

        if (epoch + 1) % iter_info == 0:
            time_now = timeit.default_timer()
            elapsed_time = (time_now - start_time)/3600.0
            # Print the loss in a way comparable to the loss from the Levenberg-Marquardt optimizer below
            print(f"Epoch [{epoch + 1}/{Epochs_LBFGS}], Training Loss: {epoch_loss * len(dataset_train):.4f}, Validation Loss: {validation_loss * len(dataset_train):.4f}, elapsed time: {elapsed_time:.4f}")

        model.train()

        # Check for early stopping
        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping after {epoch + 1} epochs with best loss: {best_loss * len(dataset_train)}")
            break

    # Plot the learning curve
    if plot_figs:
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, epoch + 2), training_losses_LBFGS, label='Training Loss')
        plt.plot(range(1, epoch + 2), validation_losses_LBFGS, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.yscale('log')
        plt.title('Learning Curve')
        plt.legend()
        plt.show()
#endregion

# region Run the combined Levenberg-Marquardt and Adam optimizers

if run_LM:

    if load_params_from_csv:
        df = pd.read_csv('data/parameter_history_in.csv')
        last_row = df.iloc[5000]  # Get the last row of the DataFrame
        # Extract parameter values from the last row
        param_keys = [col for col in df.columns if col.startswith('p_')]
        last_params = last_row[param_keys].values  # This is a numpy array of parameter values
        lm_optimizer.update_param_groups(last_params)

    training_losses_LM = []
    validation_losses_LM = []
    param_history = []
    save_frequency = 100

    for epoch in range(Epochs_LM):
        loss, loss_val = lm_optimizer.step() # chisq
        training_losses_LM.append(loss)
        validation_losses_LM.append(loss_val)

        if save_params:
            # Get current parameters
            params = []
            for group in lm_optimizer.param_groups:
                for p in group['params']:
                    params.extend(p.detach().cpu().numpy().flatten())
            
            # Store this epoch's data
            epoch_data = {
                'epoch': epoch,
                'train_loss': loss,
                'val_loss': loss_val,
                **{f'p_{i}': val for i, val in enumerate(params)}
            }
            param_history.append(epoch_data)
            
            # Save every save_frequency epochs
            if (epoch + 1) % save_frequency == 0:
                df = pd.DataFrame(param_history)
                # Write headers if it's the first save
                if epoch < save_frequency:
                    df.to_csv('data/parameter_history.csv', index=False, mode='w')
                else:
                    df.to_csv('data/parameter_history.csv', index=False, mode='a', header=False)
                param_history = []  # Clear history after saving

        if lm_optimizer.state['halt']:
            print(f"Training halted at epoch {epoch+1}")
            break

    if save_params:
        # Save any remaining epochs at the end
        if param_history:
            df = pd.DataFrame(param_history)
            df.to_csv('data/parameter_history.csv', index=False, mode='a', header=False)

    # region Plot the learning curve
    if plot_figs:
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
#endregion
