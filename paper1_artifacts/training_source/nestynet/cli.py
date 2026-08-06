# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import argparse

import torch
from torch.utils.data import DataLoader

import nestynet
from nestynet.default_setup import dtype, global_seed, initialize_environment, np_dtype


def _bool(s): return False if s in ("0","false","False","no","No") else True

def main():
    p=argparse.ArgumentParser(prog="nestynet-fit")
    p.add_argument("data")
    p.add_argument("--y-prefix",default="y")
    p.add_argument("--model",default="G_Model")
    p.add_argument("--segments",type=int,default=32)
    p.add_argument("--scale",type=float,default=0.1)
    p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--epochs",type=int,default=1000)
    p.add_argument("--strategy",default="direct_solve",choices=["direct_solve","explicit","matfree"])
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--device",default=None)
    p.add_argument("--train-size",type=int,default=None)
    p.add_argument("--val-size",type=int,default=None)
    p.add_argument("--num-workers",type=int,default=0)
    p.add_argument("--block-size",type=int,default=None)
    p.add_argument("--varpro",action="store_true")
    p.add_argument("--varpro-bias",action="store_true")
    p.add_argument("--varpro-lambda",type=float,default=0.0)
    p.add_argument("--save",default=None)
    a=p.parse_args()

    seed = global_seed if a.seed is None else int(a.seed)
    initialize_environment(seed)
    x_df,y_df,Nx=nestynet.dataloader.get_csv_data_as_pandas(a.data,y_prefix=a.y_prefix)
    Ny=y_df.shape[1]
    dev=torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=nestynet.nets.NestyNet_Model(a.model,Ny,Nx,a.segments,a.scale,dtype,dev).to(dev).to(dtype)

    N=len(x_df)
    va = int(a.val_size) if a.val_size is not None else max(1, int(0.2 * N))
    tr = int(a.train_size) if a.train_size is not None else (N - va)
    if va < 1:
        raise ValueError(f"--val-size must be >= 1, got {va}.")
    if tr < 1:
        raise ValueError(
            f"--train-size must be >= 1 after split, got {tr}. "
            f"(N={N}, val_size={va})"
        )
    if tr + va > N:
        raise ValueError(
            f"Requested train/val split exceeds dataset size: train={tr}, val={va}, N={N}."
        )

    split_kwargs = dict(split_policy="random", split_seed=seed)
    dataset_kwargs = dict(
        use_cache=True,
        ndata_select=tr,
        ndata_select_val=va,
        Nxvars=Nx,
        np_dtype=np_dtype,
        data_function_kwargs={"y_prefix": a.y_prefix},
        **split_kwargs,
    )
    ds_tr = nestynet.dataloader.PhysDataset(a.data, mode="train", **dataset_kwargs)
    ds_va = nestynet.dataloader.PhysDataset(a.data, mode="validation", **dataset_kwargs)
    pin=(dev.type=="cuda")
    # Validate that dataset is large enough for the requested batch size
    if len(ds_tr) < a.batch:
        raise ValueError(f"Training dataset has {len(ds_tr)} samples but batch size is {a.batch}. "
                        f"Use --batch {len(ds_tr)} or smaller, or provide more training data with --train-size.")
    if len(ds_va) == 0:
        raise ValueError(
            "Validation dataset is empty. Adjust --train-size/--val-size so at least one sample is left for validation."
        )
    dl_tr=DataLoader(ds_tr,batch_size=a.batch,shuffle=True,drop_last=True,pin_memory=pin,num_workers=a.num_workers)
    dl_va=DataLoader(ds_va,batch_size=min(a.batch,len(ds_va)),shuffle=False,drop_last=False,pin_memory=pin,num_workers=a.num_workers)

    def make_factory(dl):
        def factory(_):
            seg=nestynet.adaptors.SegmentedAdaptor(model,block_size_target=a.block_size)
            prov=nestynet.adaptors.VarProAdaptor(seg,bias=a.varpro_bias,lambda_reg=a.varpro_lambda) if a.varpro else seg
            return nestynet.optimizer.ResidualsModule(providers=[prov],dataloader=dl,device=dev)
        return factory

    cfg=nestynet.optimizer.LMConfig(LM_strategy=a.strategy,max_iter=a.epochs)
    opt=nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [make_factory(dl_tr)],
        residual_module_factories_val=[make_factory(dl_va)],
        cfg=cfg,
    )

    best=None
    for _ in range(a.epochs):
        tr,va=opt.step()
        if opt.state.get("halt"): break
        if va is not None and (best is None or va<best): best=va

    if a.save: torch.save(model.state_dict(),a.save)

if __name__=="__main__": main()
