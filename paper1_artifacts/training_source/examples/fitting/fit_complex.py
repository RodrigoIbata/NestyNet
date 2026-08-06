# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with Levenberg-Marquardt optimization (complex function fit example)

import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np
import torch

import nestynet
from nestynet.default_setup import initialize_environment

prng_global = initialize_environment(seed=42)

# --- Run configuration --------------------------------------------------------
Epochs_LM = 1000
Time_max_LM = None

# Data choices
# Generate an example dataset with (for instance):
#   python data/generate_data.py --expr "exp(I*x0)" --output data/complex_exp.csv --samples 10000 --min 0 --max 6.283185307179586 --complex split
#   python data/generate_data.py --expr "exp(I*x0) + 0.25*I*sin(2*x0)" --output data/complex_mix.csv --samples 10000 --min 0 --max 6.283185307179586 --complex split

default_filepath = 'data/complex_mix.csv'

batch_size = 2000
ndata_select = batch_size * 1
ndata_select_val = batch_size * 1

# Model choices
model_base_name = 'Complex_G_Model'
block_size_target = None

dtype = torch.complex64
np_dtype = np.complex64

Gmodel_scale = 0.1
num_segments = 16

use_quadratic_extrapolation = True


def _make_complex_y_operator(y_columns):
    """If y-columns contain paired *_re/*_im, return (Nout_size, y_operator).

    Expected patterns (any mix is fine):
      y_re, y_im
      y0_re, y0_im, y1_re, y1_im, ...
    """
    y_cols = list(y_columns)
    pairs = {}
    for j, name in enumerate(y_cols):
        if not name.startswith('y'):  # get_csv_data_as_pandas uses y_prefix='y'
            continue
        if name.endswith('_re'):
            base = name[:-3]
            pairs.setdefault(base, {})['re'] = j
        elif name.endswith('_im'):
            base = name[:-3]
            pairs.setdefault(base, {})['im'] = j

    bases = [b for b, d in pairs.items() if 're' in d and 'im' in d]
    if not bases:
        return None, None

    def _base_key(b):
        if b == 'y':
            return (-1, 0)
        m = re.match(r'^y(\d+)$', b)
        return (0, int(m.group(1))) if m else (1, b)

    bases = sorted(bases, key=_base_key)
    idx_pairs = [(pairs[b]['re'], pairs[b]['im']) for b in bases]

    def y_operator(y_arr):
        yr = np.asarray(y_arr).real
        out = [yr[:, i_re] + 1j * yr[:, i_im] for (i_re, i_im) in idx_pairs]
        out = np.stack(out, axis=1)
        return out

    return len(bases), y_operator


def setup(cfg=None, filepath=None):
    if filepath is None:
        filepath = default_filepath

    # Load data headers (for Nxvars / y-columns)
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    print('Number of x variables:', Nxvars)
    print('y columns:', list(y_data.columns))

    Nout_size, y_operator = _make_complex_y_operator(y_data.columns)
    if Nout_size is None:
        raise RuntimeError(
            "This example expects complex targets stored as y*_re/y*_im columns. "
            "Generate a dataset with `--complex split` in data/generate_data.py."
        )
    print('Complex outputs:', Nout_size)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}, dtype: {dtype}")

    model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)

    # Datasets / loaders
    dataset_train = nestynet.dataloader.PhysDataset(
        filepath, mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars,
        np_dtype=np_dtype, y_operator=y_operator
    )
    datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

    dataset_val = nestynet.dataloader.PhysDataset(
        filepath, mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars,
        np_dtype=np_dtype, y_operator=y_operator
    )
    datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

    print('Size of datasets: training:', len(dataset_train), 'validation:', len(dataset_val))

    params = list(model.parameters())

    def seg_factory(dataloader):
        def factory(_optim):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(num_segments), block_size_target=block_size_target)
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
            )
        return factory

    residual_module_factories = [seg_factory(datagen_train_noshuffle)]
    residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy='direct_solve', spla_enable=False, log_file='optimizer.log'
        )

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg
    )

    return lm_optimizer


if __name__ == '__main__':
    lm_optimizer = setup()
    training_losses_LM, validation_losses_LM = [], []

    for epoch in range(Epochs_LM + 1):
        loss, loss_val = lm_optimizer.step()
        training_losses_LM.append(loss)
        validation_losses_LM.append(loss_val)
        # print(f"epoch={epoch:4d}  chisq={loss:.6e}  chisq_val={(loss_val if loss_val is not None else float('nan')):.6e}")
        if lm_optimizer.state.get('halt', False):
            print(f"Training halted at epoch {epoch + 1}")
            break
