# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:
    from .target_transforms import build_target_transform_metadata, transform_targets_np
except ImportError:
    from target_transforms import build_target_transform_metadata, transform_targets_np

DEFAULT_NDATA_TRAIN = 15000
DEFAULT_NDATA_VAL = 5000
DEFAULT_BATCH_SIZE = 5000
DEFAULT_EPOCHS = 10000
DEFAULT_VALIDATION_INTERVAL = 100
DEFAULT_VAL_PATIENCE = 1000
DEFAULT_SEED = 1234


class MLP(nn.Module):
    """
    2-layer MLP with tanh activation for Feynman equation regression.
    Architecture: [n_inputs] -> [hidden_size] -> [hidden_size] -> [1]
    """
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.tanh(self.layer1(x))
        x = torch.tanh(self.layer2(x))
        x = self.layer3(x)
        return x.squeeze(-1)


class NestyNetModelWrapper(nn.Module):
    """
    Wrapper for NestyNet DualSegmented model to provide simple forward interface.
    """
    def __init__(self, adapt):
        super().__init__()
        self.adapt = adapt

    def forward(self, x):
        """Forward pass through NestyNet model."""
        # The adapt object handles the forward pass
        output = self.adapt(x)
        # Squeeze to 1D if needed (NestyNet returns (batch, 1) shape)
        if output.dim() == 2 and output.shape[1] == 1:
            return output.squeeze(1)
        return output


def load_data(data_path):
    """
    Load Feynman dataset from CSV file.

    Args:
        data_path: Path to CSV file with columns [y, x0, x1, ...]

    Returns:
        X_data: numpy array of shape (n_samples, n_features)
        y_data: numpy array of shape (n_samples,)
        var_names: list of variable names
    """
    df = pd.read_csv(data_path)
    var_names = [col for col in df.columns if col.startswith('x')]

    X_data = df[var_names].values
    y_data = df['y'].values

    return X_data, y_data, var_names


def split_train_val(
    X_data,
    y_data,
    train_split=0.8,
    ndata_train=DEFAULT_NDATA_TRAIN,
    ndata_val=DEFAULT_NDATA_VAL,
):
    """
    Split Feynman data using the same leading contiguous convention as Stage A.

    Large AI Feynman CSVs use 15000 train + 5000 validation points to match
    the NestyNet derivative-reference fits. Smaller files fall back to a
    non-empty train/validation split.
    """
    n_samples = len(X_data)
    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples, got {n_samples}")

    requested_train = int(ndata_train)
    requested_val = int(ndata_val)
    if requested_train <= 0 or requested_val <= 0:
        raise ValueError(
            "ndata_train and ndata_val must be positive, "
            f"got {requested_train}, {requested_val}"
        )

    if n_samples >= requested_train + requested_val:
        ndata_train = requested_train
        ndata_val = requested_val
    else:
        ndata_train = int(n_samples * train_split)
        ndata_train = max(1, min(ndata_train, n_samples - 1))
        ndata_val = n_samples - ndata_train

    X_train = X_data[:ndata_train]
    y_train = y_data[:ndata_train]
    X_test = X_data[ndata_train:ndata_train + ndata_val]
    y_test = y_data[ndata_train:ndata_train + ndata_val]

    return X_train, X_test, y_train, y_test, ndata_train, ndata_val


def validate_checkpoint_split(
    checkpoint,
    *,
    ndata_train,
    ndata_val,
    label="Checkpoint",
):
    """Require a checkpoint to use the declared contiguous data membership."""
    expected = {
        "split_policy": "contiguous",
        "ndata_train": int(ndata_train),
        "ndata_val": int(ndata_val),
    }
    mismatches = []
    for key, expected_value in expected.items():
        actual_value = checkpoint.get(key)
        if actual_value != expected_value:
            mismatches.append(f"{key}={actual_value!r} (expected {expected_value!r})")
    if mismatches:
        raise ValueError(
            f"{label} uses an incompatible data split: "
            + ", ".join(mismatches)
        )


def _clone_state_dict(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_mlp(
    data_path,
    hidden_dim=64,
    learning_rate=1e-3,
    num_epochs=DEFAULT_EPOCHS,
    train_split=0.8,
    seed=DEFAULT_SEED,
    save_path=None,
    verbose=True,
    target_transform="identity",
    batch_size=DEFAULT_BATCH_SIZE,
    validation_interval=DEFAULT_VALIDATION_INTERVAL,
    val_patience=DEFAULT_VAL_PATIENCE,
    ndata_train=DEFAULT_NDATA_TRAIN,
    ndata_val=DEFAULT_NDATA_VAL,
):
    """
    Train a baseline MLP using Adam optimizer.

    Args:
        data_path: Path to CSV data file
        hidden_dim: Hidden layer size (default: 64)
        learning_rate: Learning rate for Adam (default: 1e-3)
        num_epochs: Number of training epochs (default: 10000)
        train_split: Fraction of data for training (default: 0.8)
        ndata_train: Leading training rows for standard AI Feynman CSVs
        ndata_val: Following validation rows for standard AI Feynman CSVs
        seed: Random seed for reproducibility (default: 1234)
        save_path: Path to save trained model (default: None)
        verbose: Print training progress (default: True)
        target_transform: Target coordinate for optimization
        batch_size: Training and validation batch size (default: 5000)
        validation_interval: Steps between validation checks (default: 100)
        val_patience: Steps without validation improvement before stopping
            (default: 1000; 0 disables)

    Returns:
        model: Trained MLP model
        train_history: Dictionary with training metrics
        X_train, X_test, y_train, y_test: Train/test splits
        var_names: List of variable names
    """
    if int(num_epochs) <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}")
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if int(validation_interval) <= 0:
        raise ValueError(
            f"validation_interval must be positive, got {validation_interval}"
        )
    if int(val_patience) < 0:
        raise ValueError(f"val_patience must be non-negative, got {val_patience}")

    # Set random seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load data
    X_data, y_data, var_names = load_data(data_path)
    _, input_dim = X_data.shape

    X_train, X_test, y_train, y_test, ndata_train, ndata_val = split_train_val(
        X_data,
        y_data,
        train_split=train_split,
        ndata_train=ndata_train,
        ndata_val=ndata_val,
    )

    if verbose:
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_test)}")

    target_transform_metadata = build_target_transform_metadata(y_train, target_transform)
    y_train_fit = transform_targets_np(y_train, target_transform_metadata)
    y_test_fit = transform_targets_np(y_test, target_transform_metadata)
    if verbose and target_transform_metadata.get("name") != "identity":
        print(
            "Target transform: "
            f"{target_transform_metadata['name']} "
            f"(y0={float(target_transform_metadata['y0']):.6g}, "
            f"scale={float(target_transform_metadata['scale']):.6g})"
        )

    # Convert to PyTorch tensors (use float64 for numerical stability)
    X_train_tensor = torch.tensor(X_train, dtype=torch.float64)
    y_train_tensor = torch.tensor(y_train_fit, dtype=torch.float64)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float64)
    y_test_tensor = torch.tensor(y_test_fit, dtype=torch.float64)

    # Match the LM reference's 5000-row batch partition over the contiguous
    # 15000-row training split.
    train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
    )
    test_dataset = torch.utils.data.TensorDataset(X_test_tensor, y_test_tensor)
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
    )

    # Initialize model
    model = MLP(input_dim, hidden_dim).double()  # Use double precision

    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    # Training history
    train_history = {
        'train_loss': [],
        'test_loss': [],
        'epochs': [],
        'loss_coordinate': target_transform_metadata.get("name", "identity"),
        'batch_size': int(batch_size),
        'validation_interval': int(validation_interval),
        'val_patience': int(val_patience),
    }

    # Training loop
    best_test_loss = float('inf')
    best_train_loss = float('inf')
    best_epoch = -1
    best_model_state_dict = None
    steps_without_val_improvement = 0
    last_validation_epoch = None
    halt_reason = "epoch_budget"

    for epoch in range(num_epochs):
        # Training - iterate over mini-batches
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            y_pred = model(batch_X)
            loss = criterion(y_pred, batch_y)
            loss.backward()
            optimizer.step()

        val_fresh = bool(
            epoch % int(validation_interval) == 0 or epoch == int(num_epochs) - 1
        )
        if val_fresh:
            # Pair the validation loss with a fresh post-update training loss,
            # matching the checkpointed model rather than the pre-Adam-step
            # loss returned by the training forward pass above.
            model.eval()
            train_loss_accum = 0.0
            test_loss_accum = 0.0
            with torch.no_grad():
                for batch_X, batch_y in train_loader:
                    train_loss_accum += (
                        criterion(model(batch_X), batch_y).item() * len(batch_X)
                    )
                for batch_X, batch_y in test_loader:
                    test_loss_accum += (
                        criterion(model(batch_X), batch_y).item() * len(batch_X)
                    )
            train_loss = train_loss_accum / len(X_train)
            test_loss = test_loss_accum / len(X_test)

            train_history['train_loss'].append(train_loss)
            train_history['test_loss'].append(test_loss)
            train_history['epochs'].append(epoch)
            validation_step_delta = (
                0 if last_validation_epoch is None else int(epoch) - last_validation_epoch
            )

            if verbose and epoch % 500 == 0:
                print(f"Epoch {epoch:5d} | Train Loss: {train_loss:.6e} | "
                      f"Test Loss: {test_loss:.6e}")

            if test_loss < best_test_loss:
                best_test_loss = test_loss
                best_train_loss = train_loss
                best_epoch = epoch
                best_model_state_dict = _clone_state_dict(model)
                steps_without_val_improvement = 0
            else:
                steps_without_val_improvement += validation_step_delta
            last_validation_epoch = int(epoch)

            if (
                int(val_patience) > 0
                and steps_without_val_improvement >= int(val_patience)
            ):
                halt_reason = "validation_patience"
                if verbose:
                    print(f"Early stopping at epoch {epoch} (validation patience)")
                break

            model.train()

    # Final evaluation
    model.eval()
    with torch.no_grad():
        y_pred_train_final = model(X_train_tensor)
        y_pred_test_final = model(X_test_tensor)
        final_train_loss = criterion(y_pred_train_final, y_train_tensor).item()
        final_test_loss = criterion(y_pred_test_final, y_test_tensor).item()

    final_epoch = epoch if num_epochs > 0 else 0
    final_model_state_dict = _clone_state_dict(model)
    if best_model_state_dict is None:
        best_model_state_dict = final_model_state_dict
        best_train_loss = final_train_loss
        best_test_loss = final_test_loss
        best_epoch = final_epoch

    train_history['final_train_loss'] = final_train_loss
    train_history['final_test_loss'] = final_test_loss
    train_history['best_train_loss'] = best_train_loss
    train_history['best_test_loss'] = best_test_loss
    train_history['best_epoch'] = best_epoch
    train_history['final_epoch'] = final_epoch
    train_history['halt_reason'] = halt_reason
    train_history['steps_without_val_improvement'] = steps_without_val_improvement

    if verbose:
        print(f"\nFinal Train Loss: {final_train_loss:.6e}")
        print(f"Final Test Loss: {final_test_loss:.6e}")
        print(f"Best Test Loss:  {best_test_loss:.6e} (epoch {best_epoch})")

    # Save model if path provided
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            # Backward-compatible default: load the validation-best Adam model.
            'model_state_dict': best_model_state_dict,
            'final_model_state_dict': final_model_state_dict,
            'best_model_state_dict': best_model_state_dict,
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'var_names': var_names,
            'train_loss': final_train_loss,
            'test_loss': final_test_loss,
            'best_train_loss': best_train_loss,
            'best_test_loss': best_test_loss,
            'best_epoch': best_epoch,
            'final_epoch': final_epoch,
            'epochs_requested': int(num_epochs),
            'ndata_train': ndata_train,
            'ndata_val': ndata_val,
            'batch_size': int(batch_size),
            'batch_size_effective_train': min(int(batch_size), int(ndata_train)),
            'batch_size_effective_val': min(int(batch_size), int(ndata_val)),
            'validation_interval': int(validation_interval),
            'val_patience': int(val_patience),
            'steps_without_val_improvement': int(steps_without_val_improvement),
            'halt_reason': halt_reason,
            'seed': int(seed),
            'learning_rate': float(learning_rate),
            'split_policy': 'contiguous',
            'shuffle_train': False,
            'data_path': str(data_path),
            'target_transform': target_transform_metadata,
            'loss_coordinate': target_transform_metadata.get("name", "identity"),
            'train_history': train_history,
            'optimizer_type': 'Adam'
        }
        torch.save(checkpoint, save_path)
        if verbose:
            print(f"Model saved to {save_path}")

    return model, train_history, X_train, X_test, y_train, y_test, var_names


def load_trained_model(model_path):
    """
    Load a trained model from checkpoint (handles both MLP and NestyNet models).

    Args:
        model_path: Path to saved model checkpoint

    Returns:
        model: Loaded model
        checkpoint: Dictionary with training info
    """
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    optimizer_type = checkpoint.get('optimizer_type', 'Adam')

    if optimizer_type == 'NestyNet_LM_DualSegmented':
        # Load NestyNet DualSegmented model
        import nestynet
        from nestynet.default_setup import dtype

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Recreate models
        model_base_name = 'G_Model'
        num_segments = checkpoint['num_segments']
        Gmodel_scale = 0.1
        Nxvars = checkpoint['Nxvars']
        Nyvars = checkpoint['Nyvars']
        Nout_mid = checkpoint['Nout_mid']

        model1 = nestynet.nets.NestyNet_Model(
            model_base_name, Nout_mid, Nxvars, num_segments, Gmodel_scale, dtype, device
        ).to(device).to(dtype)

        model2 = nestynet.nets.NestyNet_Model(
            model_base_name, Nyvars, Nout_mid, num_segments, Gmodel_scale, dtype, device
        ).to(device).to(dtype)

        # Load state dicts
        model1.load_state_dict(checkpoint['model1_state_dict'])
        model2.load_state_dict(checkpoint['model2_state_dict'])

        # Create adaptors
        seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
            model1, segments=torch.arange(num_segments)
        )
        seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
            model2, segments=torch.arange(num_segments)
        )
        adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)

        # Wrap for easy forward pass
        model = NestyNetModelWrapper(adapt)
        model.eval()

    else:
        # Load regular MLP
        model = MLP(checkpoint['input_dim'], checkpoint['hidden_dim']).double()
        state_dict = checkpoint.get('model_state_dict')
        if state_dict is None:
            state_dict = checkpoint.get('best_model_state_dict')
        if state_dict is None:
            state_dict = checkpoint.get('final_model_state_dict')
        if state_dict is None:
            raise KeyError(
                "Checkpoint does not contain model_state_dict, "
                "best_model_state_dict, or final_model_state_dict"
            )
        model.load_state_dict(state_dict)
        model.eval()

    return model, checkpoint


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train baseline MLP on Feynman equation')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to CSV data file')
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='Hidden layer size (default: 64)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS,
                        help='Number of epochs (default: 10000)')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                        help='Random seed (default: 1234)')
    parser.add_argument('--batch_size', type=int, default=DEFAULT_BATCH_SIZE,
                        help='Training/validation batch size (default: 5000)')
    parser.add_argument('--ndata_train', type=int, default=DEFAULT_NDATA_TRAIN,
                        help='Leading training rows (default: 15000)')
    parser.add_argument('--ndata_val', type=int, default=DEFAULT_NDATA_VAL,
                        help='Following validation rows (default: 5000)')
    parser.add_argument('--validation_interval', type=int,
                        default=DEFAULT_VALIDATION_INTERVAL,
                        help='Steps between validation checks (default: 100)')
    parser.add_argument('--val_patience', type=int, default=DEFAULT_VAL_PATIENCE,
                        help='Steps without validation improvement (default: 1000)')
    parser.add_argument('--save', type=str, default=None,
                        help='Path to save model (default: None)')
    parser.add_argument(
        '--target_transform',
        type=str,
        default='identity',
        choices=('identity', 'centered_asinh'),
        help='Target coordinate for optimization (default: identity)',
    )

    args = parser.parse_args()

    # Train model
    model, history, X_train, X_test, y_train, y_test, var_names = train_mlp(
        data_path=args.data,
        hidden_dim=args.hidden_dim,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        seed=args.seed,
        save_path=args.save,
        target_transform=args.target_transform,
        batch_size=args.batch_size,
        validation_interval=args.validation_interval,
        val_patience=args.val_patience,
        ndata_train=args.ndata_train,
        ndata_val=args.ndata_val,
    )
