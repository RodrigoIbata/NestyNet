import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--filepath', type=str, default=None,
                       help='Path to input CSV file')
    parser.add_argument('--load_expressions', type=str, default=None,
                       help='Path to load initial expressions from pickle file')
    return parser.parse_args()

def main():
    import numpy as np
    import torch
    import pickle
    import socket
    import sys, os
    import pathlib

    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

    import nestynet
    import timeit

    NUM_SEG_MIN = {False: 32,   #  single-layer
                   True : 16}   #  dual-layer

    # Helper: build ONE leaf, single-layer **or** dual-layer
    def build_leaf(token, num_segments, *, dual_layer):
        """
        Parameters
        ----------
        token        : list[int] | tuple[int] | 1-D LongTensor   -  column indices
        num_segments : int
        dual_layer   : bool      -  if True, build a DualSegmentedAdaptor

        Returns
        -------
        leaf         : SegmentedAdaptor | DualSegmentedAdaptor
        n_params     : int             -  # trainable parameters inside the leaf
        """
        Nx_in = len(token)                         # input dimensionality

        # -- convenience factory for a single SegmentedAdaptor -------------------
        def _gseg(nout, nin):
            g_net = getattr(nestynet.nets, model_base_name)(
                Nout_size    = nout,
                Nx_size      = nin,
                num_segments = num_segments,
                model_scale  = Gmodel_scale,
                dtype        = dtype,
                device       = device,
            ).to(device)

            # ── back-compat shim: give the raw model a *self* handle ───────────
            #    (do **not** register as a sub-module, hence object.__setattr__)
            if not hasattr(g_net, "model_attr_name"):
                g_net.model_attr_name = g_net.__class__.__name__   # "G_Model"
                object.__setattr__(g_net, g_net.model_attr_name, g_net)

            return nestynet.adaptors.SegmentedAdaptor(
                g_net,
                segments          = torch.arange(num_segments, device=device),
                block_size_target = block_size_target,
            ).to(device)

        # ── 1. single-layer (also used when Nx_in == 1) ─────────────────────────
        if (not dual_layer) or (Nx_in == 1):
            leaf     = _gseg(Nout_size, Nx_in)

            # ---- make CompositeSegmentedAdaptor happy ----------------------
            object.__setattr__(leaf, "base_model", leaf.base_model)

            # public aliases for the linear–algebra helpers
            for _name in ("jacobian", "grad", "grad_grad",
                        "jvp", "vjp", "diag", "dense"):
                if not hasattr(leaf, _name) and hasattr(leaf, f"_{_name}"):
                    object.__setattr__(leaf, _name, getattr(leaf, f"_{_name}"))

            n_params = leaf.num_parameters()
            return leaf, n_params

        # ── 2. dual-layer ───────────────────────────────────────────────────────
        Nmid     = Nx_in + 2                     # heuristic
        seg1     = _gseg(Nmid     , Nx_in)       # first stage
        seg2     = _gseg(Nout_size, Nmid )       # second stage   ( ← variable! )
        leaf     = nestynet.adaptors.DualSegmentedAdaptor(seg1, seg2)

        # ---- make CompositeSegmentedAdaptor happy --------------------------
        # expose the second stage’s raw model so that the composite can query Nout_size
        # object.__setattr__(leaf, "base_model", seg2.base_model)

        # public aliases for the linear–algebra helpers
        for _name in ("jacobian", "grad", "grad_grad",
                    "jvp", "vjp", "diag", "dense"):
            if not hasattr(leaf, _name) and hasattr(leaf, f"_{_name}"):
                object.__setattr__(leaf, _name, getattr(leaf, f"_{_name}"))

        n_params = seg1.num_parameters() + seg2.num_parameters()

        return leaf, n_params


    # Composite builder (dual-layer aware)
    def build_composite(expression, num_segments, *, dual_layer):
        leaves, done, n_params_total = [], [], 0

        for token in expression:                # prefix order
            if callable(token):
                done.append(True)
                continue

            leaf, n_params = build_leaf(token, num_segments, dual_layer=dual_layer)
            leaves.append(leaf)
            done.append(len(token) == 1)           # “already minimal”?
            n_params_total += n_params

        # composite adaptor -------------------------------------------------
        comp = nestynet.adaptors.CompositeSegmentedAdaptor(
            expression = expression,
            leaves     = leaves,
            notation   = 'prefix'
        ).to(device).to(dtype)

        return comp, leaves, done, n_params_total

    start_time = timeit.default_timer()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Running on {socket.gethostname()} with device {device}")

    args = parse_args()
    filepath = args.filepath


    # Options for this run
    Epochs_LM = 50000                      # Number of epochs to run LM for
    Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

    batch_size=2000
    ndata_select=batch_size*1              # training   dataset size
    ndata_select_val=batch_size*1          # validation dataset size

    # Model and parameter choices
    model_base_name = 'G_Model'
    block_size_target = None               # number of parameters to process in a block (use None to set this dynamically to the number of parameters in the model)

    Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
    num_segments_max = 48                  # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters
    num_segments_min = 16                  # 
    model_size_target = 1000               # The target number of parameters in the model

    double_precision = True                # use double precision for all computations
    repeatable_runs = True                 # make runs repeatable (if True, set seed below)

    LM_strategy = 'direct_solve'           # Levenberg-Marquardt strategy to use (matfree/explicit/direct_solve)

    ntrial = 1                             # number of trials to attempt confirmation of a detected separation (for each of dual_layer=False/True)
    acceptance_criterion = 10.0            # loss deterioration factor acceptance criterion for new expressions
    loss_acceptable = 1.0e-5               # worst acceptable validation loss (absolute value)
    loss_target = 1.0e-7                   # target loss (absolute value)
    chisq_tol = 1.0e-8                     # tolerance for chi-squared convergence
    nval_patience = 1000                   # number of val losses to allow to be worse than best val loss before stopping
    precision_derivs_d2y = 0.001           # precision in 2nd derivatives for additive separability of untransformed y values
    Nout_size = 1                          # Number of variables output by non-linear function


    if double_precision:
        dtype = torch.float64 # data type to use
        np_dtype = np.float64 # same for numpy
    else:
        dtype = torch.float32 # data type to use
        np_dtype = np.float32 # same for numpy

    if repeatable_runs:
        iseed = 1234
        prng_global = np.random.default_rng(iseed) # make random choices reapeatable
        torch.manual_seed(iseed)


    # Define optimizer parameters
    lr = 1.0e-3
    wd = 0.0


    filepath = args.filepath
    base_filename = pathlib.Path(args.filepath).stem

    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('models_sep', exist_ok=True)
    model_output = f"models/{base_filename}.mod"
    model_sep_output = f"models_sep/{base_filename}.mod"


    _, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    y_med = np.median(y_data)
    print(f"Median of y values: {y_med}")
    y_mad = np.median(np.abs(y_data - y_med))
    print(f"Median absolute deviation of y values: {y_mad}")
    print(f"Number of x variables: {Nxvars}")

    loss_acceptable      = loss_acceptable      * y_mad**2
    loss_target          = loss_target          * y_mad**2
    chisq_tol            = chisq_tol            * y_mad**2
    # precision_derivs_d2y = precision_derivs_d2y * y_mad

    print(f"\nCriteria: loss acceptable: {loss_acceptable:e}, loss target: {loss_target:e}, chisq_tol: {chisq_tol:e}, precision derivs d2y: {precision_derivs_d2y:e}\n")

    # Load initial expressions if provided
    if args.load_expressions:
        with open(args.load_expressions, 'rb') as f:
            initial_expression = pickle.load(f)
    else:
        initial_expression = [[i for i in range(Nxvars)]]
        # initial_expression = [torch.multiply, torch.multiply, [0], [1], [2]]    # we can force a specific expression here by hand
        # initial_expression = [torch.multiply, [0], [1, 2, 3, 4]]    # we can force a specific expression here by hand


    rest_add = None # Store variables that appear as "rest" in the separability check (these can be sometimes be erroneously repeated in the final model)
    rest_mult = None
    separability_success = False
    y_ops = [ None, np.reciprocal, np.sqrt, np.square, np.sin, np.arcsin, np.cos, np.arccos, np.tan, np.arctan, np.exp, np.log]
    y_ops_inv = [ torch.nn.Identity(), torch.reciprocal, torch.square, torch.sqrt, torch.arcsin, torch.sin, torch.arccos, torch.cos, torch.arctan, torch.tan, torch.log, torch.exp]
    candidate_sep_ops = [True] * len(y_ops) 

    for i_op, (y_op, y_op_inv) in enumerate(zip(y_ops, y_ops_inv)):
        y_op_str = y_op.__name__ if hasattr(y_op, '__name__') else str(y_op)
        y_op_inv_str = y_op_inv.__name__ if hasattr(y_op_inv, '__name__') else str(y_op_inv)

        if y_op is not None:
            if candidate_sep_ops[i_op]:
                print(f"Initial fit suggests separability candidates for y_op {y_op_str}.")
            else:
                print(f"Initial fit suggests no separability candidates for y_op {y_op_str}, skipping this operation.")
                continue

        dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype, y_operator=y_op)
        if dataset_train.y_op_error:
            print(f"Skipping {y_op_str} due to error in y_operator")
            continue
        datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)
        dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype, y_operator=y_op)
        if dataset_val.y_op_error:
            print(f"Skipping {y_op_str} due to error in y_operator")
            continue
        datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)
        print()
        print()
        print(f"Size of datasets: training: {len(dataset_train)}, val: {len(dataset_val)}")


        i = 0
        separable = True
        while separable:

            # ---------------------------------------------------------------
            # build (or reuse) the current composite
            # ---------------------------------------------------------------
            if i == 0:
                model, leaves, done, _ = build_composite(
                    initial_expression, num_segments_min, dual_layer=False)

                print(f"Initial model (prefix): {initial_expression}")

            # ===============================================================
            # two-stage trial loop  (single-layer first, then dual-layer)
            # ===============================================================
            trial_success = False
            for dual_layer in (False, True):

                    # ---- decide num_segments for this dual_layer flavour -------
                    _ , _ , _ , model_size_est = build_composite(
                        model.expressions, NUM_SEG_MIN[dual_layer], dual_layer=dual_layer)
                    num_segments = max(
                        min(model_size_target // model_size_est, num_segments_max),
                        NUM_SEG_MIN[dual_layer],
                    )

                    print(f"Setting number of segments: {num_segments}, dual_layer: {dual_layer}")

                    for trial in range(ntrial):

                        # -------------------------------- build candidate model
                        trial_model, trial_leaves, trial_done, _ = build_composite(
                            model.expressions, num_segments, dual_layer=dual_layer)

                        n_leaves = sum(1 for t in trial_model.expressions if not callable(t))
                        print(f"\niter:{i+1}, number of leaves: {n_leaves}, "
                              f"y-transformation: {y_op_str}(y), "
                              f"trial {trial+1}/{ntrial}, dual_layer: {dual_layer}")

                        expression_human = nestynet.separability.conv_expression(
                            trial_model.expressions)
                        print(f"Current model: {y_op_inv_str} ({expression_human})")

                        params = list(trial_model.parameters())

                        def seg_factory(dataloader):
                            def factory(_):
                                return nestynet.optimizer.ResidualsModule(
                                    providers  = [trial_model],
                                    dataloader = dataloader,
                                    device     = device,
                                )
                            return factory

                        residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
                        residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

                        cfg = nestynet.optimizer.LMConfig(verbose=False, LM_strategy=LM_strategy)
                        lm_opt = nestynet.optimizer.Predictive_LM_Optimizer(
                            params,
                            residual_module_factories,
                            residual_module_factories_val=residual_module_factories_val,
                            cfg=cfg,
                        )

                        # ------------------------------ training loop
                        best_val_loss = float('inf')
                        best_val_p    = None
                        nval_worse    = 0

                        for epoch in range(Epochs_LM):
                            loss, loss_val = lm_opt.step()

                            if loss_val is not None and loss_val < best_val_loss:
                                best_val_loss = loss_val
                                best_val_p    = torch.cat([p.view(-1) for p in lm_opt.params]).detach()
                                nval_worse    = 0
                            elif loss_val is not None and loss_val > best_val_loss:
                                nval_worse += 1

                            if (lm_opt.state['halt']
                                or loss < loss_target
                                or nval_worse >= nval_patience):
                                break

                        # -------------- accept / reject this trial
                        if best_val_loss < loss_acceptable:
                            print(f"Adopting best val-loss {best_val_loss:.4e} "
                                  f"(trial {trial+1}/{ntrial}, dual_layer={dual_layer})")
                            lm_opt.update_param_groups(best_val_p)
                            model, leaves, done = trial_model, trial_leaves, trial_done
                            trial_success = True
                            break
                        else:
                            print(f"Trial {trial+1}/{ntrial} with dual_layer={dual_layer} failed.")

                    if trial_success:
                        break  # stop iterating over dual_layer (False/True)

            # ---------------- finished two-stage attempt -------------------

            if not trial_success:
                print(f"Failed to fit model after {ntrial} trials. Ending the run.")
                separable = False
                continue

            if i == 0:
                best_initial_loss = best_val_loss
                print(f"Saving initial model which converged with loss {best_initial_loss:.6f}")
                save_dict = {
                    'y_op': y_op,
                    'y_op_inv': y_op_inv,
                    'Nxvars': Nxvars,
                    'num_segments': num_segments,
                    'dual_layer': dual_layer,
                    'model_state_dict': model.state_dict(),
                    'number_of_leaves': len(model.leaf),
                    'expressions': model.expressions,
                    }
                torch.save(save_dict, model_output)

            # Trap case = [[0]]
            if len(model.expressions) == 1 and len(model.expressions[0]) == 1 and model.expressions[0][0] == 0:
                print(f"Model is in minimal form. Ending the run.")
                separability_success = True
                break

            if i == 0 and y_op == None:
                if not len(model.expressions)==1:
                    assert False, "Initial model should have only one expression"
                j=0
                l=0
                expr_j = model.expressions[j]
                precision = precision_derivs_d2y * 100.0 # lax precision for initial separability check to see what operations we need to check
                print(f"Initial separability check with precision {precision}")
                candidate_sep_ops = nestynet.separability.check_separability_ops(expr_j, l, model, datagen_train_noshuffle, precision_sum=precision, precision_mult=precision, device=device)

                if candidate_sep_ops[i_op]:
                    print(f"Initial fit suggests separability candidates for y_op {y_op_str}.")
                else:
                    print(f"Initial fit suggests no separability candidates for y_op {y_op_str}, skipping this operation.")
                    separable = False
                    break


            # ------------------------------------------------------------------
            #  Now handle expressions
            # ------------------------------------------------------------------
            j = 0                     # index in model.expressions
            leaf_idx = 0              # counts *non-callable* tokens seen so far
            changed   = False

            while j < len(model.expressions):

                tok = model.expressions[j]

                # -------------------------------------------------------------- skip if already “done”
                if done[j]:
                    if not callable(tok):
                        leaf_idx += 1
                    j += 1
                    continue

                # -------------------------------------------------------------- operator token
                if callable(tok):
                    done[j] = True
                    j += 1
                    continue

                # -------------------------------------------------------------- single variable -> irreducible
                if len(tok) == 1:
                    done[j] = True
                    leaf_idx += 1
                    j += 1
                    continue

                # -------------------------------------------------------------- compute precision & ask for splits
                precision = (precision_derivs_d2y if y_op is None
                            else abs(y_op(y_med + precision_derivs_d2y) - y_op(y_med)))
                print(f"Checking separability of {y_op_str}(y) with precision {precision}")

                cand_list, resta, restm = nestynet.separability.check_separability(
                    tok, leaf_idx, model, datagen_train_noshuffle,
                    precision_sum  = precision,
                    precision_mult = precision,
                    device         = device,
                )

                # -------------------------------------------------------------- iterate over candidate splits
                accepted = False
                for candidate_sep in cand_list:

                    for trial in range(2 * ntrial):
                        if (y_op is not None) and (trial >= ntrial):
                            break

                        trial_model_size_target = (trial % ntrial + 1) * model_size_target

                        # -------- exact parameter count (handles dual_layer) -------------
                        _, _, _, model_size = build_composite(
                            model.expressions[:j] + candidate_sep + model.expressions[j+1:],
                            num_segments_min,               # dummy - we only need the size
                            dual_layer=dual_layer,
                        )
                        num_segments = max(
                            min(trial_model_size_target // model_size, num_segments_max),
                            num_segments_min,
                        )
                        print(f"Setting number of segments: {num_segments}")

                        # -------- build fresh composite for the candidate ----------------
                        candidate_expr = (model.expressions[:j] +
                                        candidate_sep +
                                        model.expressions[j+1:])
                        temp_model, _, _, _ = build_composite(candidate_expr, num_segments, dual_layer=dual_layer)
                        temp_params      = list(temp_model.parameters())

                        # -------- optimiser & training loop -----------------------------
                        def seg_factory(dl):
                            def factory(_):
                                return nestynet.optimizer.ResidualsModule(
                                    providers  = [temp_model],
                                    dataloader = dl,
                                    device     = device,
                                )
                            return factory

                        cfg  = nestynet.optimizer.LMConfig(verbose=False, LM_strategy=LM_strategy)
                        temp_opt = nestynet.optimizer.Predictive_LM_Optimizer(
                            temp_params,
                            [seg_factory(datagen_train_noshuffle)],
                            residual_module_factories_val=[seg_factory(datagen_val_noshuffle)],
                            cfg=cfg,
                        )

                        best_val_loss = 1.0e10
                        nval_worse    = 0
                        for epoch in range(Epochs_LM):
                            loss, loss_val = temp_opt.step()
                            if loss_val < min(acceptance_criterion * best_initial_loss,
                                            loss_acceptable):
                                accepted = True
                                break
                            if loss_val is not None and loss_val < best_val_loss:
                                best_val_loss = loss_val
                                nval_worse    = 0
                            elif loss_val > best_val_loss:
                                nval_worse += 1
                            if temp_opt.state['halt'] or nval_worse >= nval_patience:
                                break

                        if accepted:
                            separability_success = True
                            rest_add  = resta if rest_add  is None else (rest_add  + resta if resta else rest_add)
                            rest_mult = restm if rest_mult is None else (rest_mult + restm if restm else rest_mult)

                            print(f"Accepted separation, val-loss {loss_val:.4e}")
                            torch.save(
                                dict(
                                    y_op        = y_op,
                                    y_op_inv    = y_op_inv,
                                    Nxvars      = Nxvars,
                                    num_segments= num_segments,
                                    model_state_dict = temp_model.state_dict(),
                                    expressions = candidate_expr,
                                ),
                                model_sep_output,
                            )

                            # ---- adopt the candidate as the current model ---------------
                            model = temp_model
                            #  'done' is reset: only operators and single-vars are True
                            done  = [ (callable(t) or (not callable(t) and len(t)==1))
                                    for t in candidate_expr ]
                            changed   = True
                            # reset loop indices: restart scan after accepted split
                            j = 0
                            leaf_idx = 0
                            break   # exit trial loop

                    if accepted:
                        break       # stop scanning other candidate_seps

                # -------------------------------------------------------------- if nothing accepted
                if not accepted:
                    done[j] = True
                    leaf_idx += 1
                    j += 1


            if not changed or all(done):
                separable = False

            i += 1

        if separability_success: break # We have found a separability, and go no further


    print()
    if not separability_success:
        y_op = None
        y_op_inv = None
        y_op_inv_str = y_op_inv.__name__ if hasattr(y_op_inv, '__name__') else str(y_op_inv)
        print("No separability found.")

    expression_human = nestynet.separability.conv_expression(model.expressions)
    rest_add = sorted(set(rest_add)) if rest_add is not None else None
    rest_mult = sorted(set(rest_mult)) if rest_mult is not None else None
    print(f"Final model: {y_op_inv_str} ({expression_human}), rest: {rest_add}, {rest_mult}")

    # Create output paths
    pkl_output = f"results/{base_filename}.pkl"
    human_output = f"results/{base_filename}.human"

    # Save pickle file
    with open(pkl_output, 'wb') as f:
        pickle.dump({'y_op_inv': y_op_inv, 'expressions': model.expressions, 'rest_add': rest_add, 'rest_mult': rest_mult}, f)

    # Save human-readable expression
    with open(human_output, 'w') as f:
        f.write(f"{y_op_inv_str} ({expression_human}), rest: {rest_add}, {rest_mult}")

    time_now = timeit.default_timer()
    elapsed_time = (time_now - start_time)/3600.0
    print(f"\nElapsed time: {elapsed_time} hours")
        

if __name__ == '__main__':
    main()

