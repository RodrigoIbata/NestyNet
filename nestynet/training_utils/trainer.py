# training_utils/trainer.py
import torch
import os
import time
from typing import List, Set, Optional, Dict, Any
from nestynet.adaptors import SegmentedAdaptor

class IncrementalTrainer:
    """
    Manages the training process, supporting both standard and incremental training
    with Levenberg-Marquardt, including checkpointing.
    """
    def __init__(self,
                 model: torch.nn.Module,
                 lm_optimizer, # Assuming this is your custom LM optimizer object
                 config: Dict[str, Any],
                 device: torch.device):
        """
        Initializes the Trainer.

        Args:
            model: The PyTorch model to train (must have a 'base_model' attribute
                   with a 'set_active_segments' method).
            lm_optimizer: The Levenberg-Marquardt optimizer instance.
            config: A dictionary containing training configuration:
                - 'checkpoint_path' (str): Path to save/load checkpoints.
                - 'load_checkpoint' (bool): Whether to load from checkpoint.
                - 'Epochs_LM' (int): Total maximum epochs for the entire training.
                - 'incremental_training' (bool): Enable incremental mode.
                - 'num_segments' (int): Total number of segments in the model.
                # --- Incremental Training Specific Config (if incremental_training is True) ---
                - 'segments_to_activate_per_phase' (int): New segments per phase.
                - 'epochs_subphase_A' (int): Epochs for training new segments only.
                - 'epochs_subphase_B' (int): Epochs for training all active segments.
            device: The torch device (e.g., 'cuda' or 'cpu').
        """
        self.model = model
        self.lm_optimizer = lm_optimizer
        self.config = config
        self.device = device

        # --------------------------------------------------------------
        # Locate the underlying Segmented_Base_Model once and keep it.
        # --------------------------------------------------------------
        self._bm = self._find_base_model(model)
        if self._bm is None:
            raise RuntimeError("Could not locate a Segmented_Base_Model in the supplied model/adaptor.")

        print("Found base model :", type(self._bm))

        self._seg_adaptors = self._collect_segmented_adaptors()
        print(f"Found {len(self._seg_adaptors)} SegmentedAdaptor instances wrapping the base model.")

        # --- Essential Config Validation ---
        required_keys = ['checkpoint_path', 'load_checkpoint', 'Epochs_LM', 'incremental_training', 'num_segments']
        if self.config['incremental_training']:
            required_keys.extend(['segments_to_activate_per_phase', 'epochs_subphase_A', 'epochs_subphase_B'])
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Missing required config key: '{key}'")

        # --- Internal State ---
        self.checkpoint_path = self.config['checkpoint_path']
        self.max_epochs = self.config['Epochs_LM']
        self.total_epochs_run = 0
        self.current_phase = 0
        self.current_subphase = 'A' # Default starting subphase
        self.all_active_indices = set() # Stores ALL indices activated so far cumulatively
        self.training_losses = []
        self.validation_losses = []
        self.halt_requested = False

        # --- Incremental Setup (if applicable) ---
        if self.config['incremental_training']:
            self.segments_per_phase = self.config['segments_to_activate_per_phase']
            self.epochs_sub_a = self.config['epochs_subphase_A']
            self.epochs_sub_b = self.config['epochs_subphase_B']
            self.num_segments = self.config['num_segments']
            self.num_phases = (self.num_segments + self.segments_per_phase - 1) // self.segments_per_phase
        else:
             self.num_segments = self.config['num_segments'] # Still need this for non-incremental

        # --- Load Checkpoint ---
        self._load_checkpoint()

    def _find_base_model(self, root):
        """
        Walk `root` (which can be a model *or* an adaptor) until an object
        with a `.base_model` attribute is found.

        The result is cached in `self._cached_bm` so the walk happens only
        once.  Returns *None* when nothing is found.
        """
        if hasattr(self, "_cached_bm"):            # reuse – None ⇒ “not found”
            return self._cached_bm

        seen = set()
        stack = [root]
        while stack:
            obj = stack.pop()
            if id(obj) in seen:
                continue
            seen.add(id(obj))

            # hit
            if hasattr(obj, "base_model"):
                self._cached_bm = obj.base_model
                return self._cached_bm

            # typical container fields used by adaptors
            for name in ("provider", "pot", "model", "module", "_model",
                        "up", "down", "stage0", "stage1"):
                if hasattr(obj, name):
                    stack.append(getattr(obj, name))

            # sequential pipelines
            if hasattr(obj, "_stages"):
                stack.extend(obj._stages)

        # nothing
        self._cached_bm = None
        return None
        
    def _collect_as_old(self, obj, bag):
        """
        Depth-first walk through any adaptor; append every SegmentedAdaptor
        that wraps *our* base-model to `bag`.
        """
        if isinstance(obj, SegmentedAdaptor) and obj.base_model is self._bm:
            bag.append(obj)
            return

        # recurse into common composite adaptors
        if hasattr(obj, "_stages"):
            for st in obj._stages:
                self._collect_as(st, bag)
        if hasattr(obj, "up"):
            self._collect_as(obj.up, bag)
        if hasattr(obj, "down"):
            self._collect_as(obj.down, bag)    

    def _collect_as(self, obj, bag, seen=None):
        """
        Depth-first walk through *all* composite adaptors.
        Append every SegmentedAdaptor we encounter to `bag`.
        """
        if seen is None:
            seen = set()
        if id(obj) in seen:
            return
        seen.add(id(obj))

        # ---- leaf --------------------------------------------------------
        from nestynet.adaptors import SegmentedAdaptor      # local import
        if isinstance(obj, SegmentedAdaptor):
            bag.append(obj)          # keep every SA, no identity check
            # do not return – another SA may be nested inside this one

        # ---- recurse into common container fields -----------------------
        # (1) sequential pipelines
        if hasattr(obj, "_stages"):
            for st in obj._stages:
                self._collect_as(st, bag, seen)

        # (2) dual adaptors
        for name in ("up", "down"):
            if hasattr(obj, name):
                self._collect_as(getattr(obj, name), bag, seen)

        # (3) one-child wrappers (LeapfrogStepAdaptor, AutogradAdaptor, …)
        for name in ("pot", "provider", "model", "module", "_model"):
            if hasattr(obj, name):
                self._collect_as(getattr(obj, name), bag, seen)

    def _collect_segmented_adaptors(self):
        """
        Return *all* SegmentedAdaptor instances that expose the same base model
        as `self._bm`.  We search

            • the object passed by the user (self.model)
            • every provider inside the optimiser’s residual‑modules
        """
        from nestynet.adaptors import SegmentedAdaptor
        bag, seen = [], set()

        def dfs(obj):
            if id(obj) in seen:
                return
            seen.add(id(obj))

            if isinstance(obj, SegmentedAdaptor) and obj.base_model is self._bm:
                bag.append(obj)

            # descend into children (same field list as before)
            for name in ("provider", "pot", "model", "module", "_model",
                        "up", "down", "stage0", "stage1"):
                if hasattr(obj, name):
                    dfs(getattr(obj, name))

            if hasattr(obj, "_stages"):
                for st in obj._stages:
                    dfs(st)

        # (A) the object supplied by the user
        dfs(self.model)

        # (B) every provider the optimiser sees
        for rm in getattr(self.lm_optimizer, "residual_modules", []):
            for pr in getattr(rm, "providers", []):
                dfs(pr)

        return bag

    def _load_checkpoint(self):
        """Loads training state from a checkpoint file if configured and available."""
        if self.config['load_checkpoint'] and os.path.exists(self.checkpoint_path):
            print(f"Loading checkpoint from {self.checkpoint_path}...")
            try:
                checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.lm_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.total_epochs_run = checkpoint['epoch']
                self.training_losses = checkpoint.get('training_losses', []) # Load past losses
                self.validation_losses = checkpoint.get('validation_losses', [])

                # Load incremental state if present
                if 'phase' in checkpoint and checkpoint['phase'] != -1: # -1 indicates non-incremental save
                     self.current_phase = checkpoint.get('phase', 0)
                     self.current_subphase = checkpoint.get('subphase', 'A')
                     self.all_active_indices = checkpoint.get('active_indices', set())
                     # No need to set active segments here, the train loop handles it
                     print(f"Resuming incremental training from global epoch {self.total_epochs_run + 1}, "
                           f"phase {self.current_phase + 1}, subphase {self.current_subphase}")
                     print(f"Resuming with active indices: {sorted(list(self.all_active_indices))}")
                elif 'active_indices' in checkpoint: # Non-incremental or older checkpoint format
                     self.all_active_indices = checkpoint.get('active_indices', set())
                     print(f"Resuming standard training from global epoch {self.total_epochs_run + 1}")
                     print(f"Resuming with active indices: {sorted(list(self.all_active_indices))}")
                else:
                     print(f"Resuming standard training from global epoch {self.total_epochs_run + 1} (no active index info found)")
                     # Assume all segments were active if info missing in non-incremental mode
                     if not self.config['incremental_training']:
                         self.all_active_indices = set(range(self.num_segments))

            except Exception as e:
                print(f"Error loading checkpoint: {e}. Starting fresh.")
                self.total_epochs_run = 0
                self.current_phase = 0
                self.current_subphase = 'A'
                self.all_active_indices = set()
                self.training_losses = []
                self.validation_losses = []
                if self._bm is not None and hasattr(self._bm, 'set_active_segments'):
                    self.model.base_model.set_active_segments([]) # Ensure inactive start
        else:
            print("No checkpoint found or load_checkpoint=False. Starting fresh.")
            # Ensure model starts with no active segments if incremental
            if self.config['incremental_training'] and hasattr(self.model, 'base_model') and hasattr(self.model.base_model, 'set_active_segments'):
                 self.model.base_model.set_active_segments([])
            elif not self.config['incremental_training']: # If not incremental, all are active from start
                 self.all_active_indices = set(range(self.num_segments))


    def _save_checkpoint(self, phase: int = -1, subphase: str = ''):
        """Saves the current training state."""
        state = {
            'epoch': self.total_epochs_run,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.lm_optimizer.state_dict(),
            'active_indices': self.all_active_indices, # Always save all activated indices
            'training_losses': self.training_losses, # Save losses
            'validation_losses': self.validation_losses,
        }
        if self.config['incremental_training']:
            state['phase'] = phase
            state['subphase'] = subphase # Save 'A' or 'B'
        else:
            state['phase'] = -1 # Indicate non-incremental save

        temp_path = self.checkpoint_path + ".tmp"
        torch.save(state, temp_path)
        # Atomic rename: prevents corruption if saving is interrupted
        os.replace(temp_path, self.checkpoint_path)
        # print(f"Checkpoint saved to {self.checkpoint_path}") # Optional: reduce verbosity


    def _run_epoch(self) -> bool:
        """Runs a single training epoch using the LM optimizer."""
        loss, loss_test = self.lm_optimizer.step()
        self.training_losses.append(loss)
        self.validation_losses.append(loss_test)
        self.total_epochs_run += 1
        self.halt_requested = self.lm_optimizer.state['halt']
        return self.halt_requested

    def _set_active_segments(self, indices: Optional[List[int]]):
        """
        Activate the chosen segment subset on
        • the underlying Segmented_Base_Model (`self._bm`)
        • every SegmentedAdaptor that exposes that model to LM.
        """
        # ----- normalise & validate indices --------------------------------
        if indices is None:                   # `None` -> "all segments"
            indices = list(range(self.num_segments))

        idx_t = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        # -------------------------------------------------------------------

        # (A) tell the raw model (unchanged from original code)
        self._bm.set_active_segments(idx_t)

        # (B) propagate to each adaptor the optimiser will query
        # build (or rebuild) the list only when it is needed
        if not self._seg_adaptors:                      # list empty ➜ try again
            self._seg_adaptors = self._collect_segmented_adaptors()

        for ad in self._seg_adaptors:
            # 1. limit the blocks Iterator yields
            ad.segments = idx_t               # matters for .blocks()

            # 2. build the a/b/c/K index lists that will become nn.Parameter
            a_idx, b_idx, c_idx, K_idx, *_ = self._bm.block_indices_for_segments(
                0, len(idx_t), segments=idx_t)

            # 3. call the hook once so the Parameter objects are in place
            dummy_p = torch.empty(ad.num_parameters(), dtype=self._bm.dtype,
                                device=self.device)
            ad.pre_block_hook(dummy_p,
                            a_idx=a_idx, b_idx=b_idx,
                            c_idx=c_idx, K_idx=K_idx)

        print(f"[_set_active_segments]  Activating segments: {sorted(indices)}")

    def train(self):
        """Starts the training process based on the configuration."""
        start_time = time.time()

        if self.config['incremental_training']:
            self._train_incremental()
        else:
            self._train_standard()

        end_time = time.time()
        print(f"\nTraining finished in {end_time - start_time:.2f} seconds.")
        print(f"Total epochs run: {self.total_epochs_run}")
        if self.halt_requested:
             print("Training halted early by optimizer.")

        # Return losses for potential plotting outside the class
        return self.training_losses, self.validation_losses

    def _train_standard(self):
        """Runs the standard training loop (all segments active)."""
        print("Starting standard training (all segments active)...")
        # Ensure all segments are active from the start or resumed state
        initial_active = list(self.all_active_indices) if self.all_active_indices else list(range(self.num_segments))
        self._set_active_segments(initial_active)
        start_epoch = self.total_epochs_run # Use loaded epoch count

        for epoch in range(start_epoch, self.max_epochs):
            halt = self._run_epoch()

            if self.total_epochs_run % 100 == 0:
                if self.validation_losses[-1] is None:
                    print(f"Epoch {self.total_epochs_run}/{self.max_epochs}, Train Loss: {self.training_losses[-1]:.4e}")
                else:
                    print(f"Epoch {self.total_epochs_run}/{self.max_epochs}, Train Loss: {self.training_losses[-1]:.4e}, Val Loss: {self.validation_losses[-1]:.4e}")
                self._save_checkpoint() # Save progress

            if halt:
                print(f"Training halted by optimizer at epoch {self.total_epochs_run}")
                break

        # Final save
        if not halt:
             print(f"Completed {self.max_epochs} epochs.")
        self._save_checkpoint()


    def _train_incremental(self):
        """Runs the incremental training loop with phases and sub-phases."""
        print("Starting incremental training (Subphase A: New Only, Subphase B: All Active)...")

        # Loop through main phases, starting from the loaded/resumed phase
        for phase_idx in range(self.current_phase, self.num_phases):
            self.current_phase = phase_idx # Update tracker

            # Determine new indices for this phase
            phase_start_seg = phase_idx * self.segments_per_phase
            phase_end_seg = min(phase_start_seg + self.segments_per_phase, self.num_segments)
            new_indices = list(range(phase_start_seg, phase_end_seg))

            # Add new indices to the cumulative set *before* starting the phase
            # This ensures correct state if resuming in subphase B
            newly_added = set(new_indices) - self.all_active_indices # Find genuinely new ones
            self.all_active_indices.update(new_indices)

            print(f"\n--- Entering Main Phase {phase_idx + 1}/{self.num_phases} (Potential New Segments: {new_indices}) ---")
            if newly_added:
                 print(f"    Adding new segments: {sorted(list(newly_added))}")
            print(f"    Cumulative Active Segments Now: {sorted(list(self.all_active_indices))}")

            # === Sub-Phase A: Train ONLY new_indices ===
            if self.current_subphase == 'A':
                self.lm_optimizer._reset_lambda()
                self._set_active_segments(new_indices)          # grads only for new

                print(f"\n  -- Sub-Phase A: Training ONLY Segments {new_indices} --")
                if not new_indices: # Should not happen with current logic, but good check
                     print("     No segments for this phase, skipping Sub-Phase A.")
                else:
                    self._set_active_segments(new_indices) # Activate ONLY new ones
                    subphase_epochs_to_run = self.epochs_sub_a
                    print(f"     Training for {subphase_epochs_to_run} epochs...")
                    subphase_start_time = time.time()

                    subphase_start_epoch = self.total_epochs_run
                    for epoch_in_subphase in range(subphase_epochs_to_run):
                        if self.total_epochs_run >= self.max_epochs: break
                        halt = self._run_epoch()

                        if self.total_epochs_run % 100 == 0 or epoch_in_subphase == subphase_epochs_to_run -1:
                            if self.validation_losses[-1] is None:
                                print(f"  Global Epoch {self.total_epochs_run}, Phase {phase_idx + 1}.A, SubEpoch {epoch_in_subphase + 1}/{subphase_epochs_to_run}"
                                      f", Train Loss: {self.training_losses[-1]:.4e}")
                            else:
                                print(f"  Global Epoch {self.total_epochs_run}, Phase {phase_idx + 1}.A, SubEpoch {epoch_in_subphase + 1}/{subphase_epochs_to_run}"
                                    f", Train Loss: {self.training_losses[-1]:.4e}, Val Loss: {self.validation_losses[-1]:.4e}")
                            self._save_checkpoint(phase=self.current_phase, subphase='A') # Keep saving subphase 'A' during A

                        if halt: break

                    subphase_duration = time.time() - subphase_start_time
                    print(f"  -- Sub-Phase A finished ({self.total_epochs_run - subphase_start_epoch} epochs run) in {subphase_duration:.2f}s --")

                # Update subphase state *after* completing or skipping A
                self.current_subphase = 'B'
                # Save checkpoint marking readiness for B (or skipping B in phase 0)
                self._save_checkpoint(phase=self.current_phase, subphase='B')

                # Check global conditions
                if self.halt_requested or self.total_epochs_run >= self.max_epochs:
                    print("Halting or total epochs reached after Sub-Phase A.")
                    break # Exit phase loop

            # Check if we should skip Sub-Phase B for the first phase
            if phase_idx == 0 and self.current_subphase == 'B' and self.epochs_sub_a > 0:
                print("\n  -- Skipping Sub-Phase B for the first phase (redundant for first phase). --")
                # Set state ready for the *next* phase's Sub-Phase A
                self.current_subphase = 'A'
                # Save checkpoint reflecting that phase 0 is done and we should start phase 1 with subphase A
                self._save_checkpoint(phase=self.current_phase, subphase='A')
                continue # Move to the next iteration of the main phase loop (phase_idx = 1)


            # === Sub-Phase B: Train ALL active_indices_ever ===
            # This block is now naturally skipped if phase_idx == 0 due to the 'continue' above.
            # It will only execute if phase_idx > 0 AND self.current_subphase is 'B'.
            if self.current_subphase == 'B': # Check again in case we resumed directly into B (on phase > 0)
                self.lm_optimizer._reset_lambda()
                self._set_active_segments(list(self.all_active_indices))

                print(f"\n  -- Sub-Phase B: Training ALL Active Segments {sorted(list(self.all_active_indices))} --")
                self._set_active_segments(list(self.all_active_indices)) # Activate ALL cumulative

                # Determine number of epochs to run for this subphase
                is_final_phase = (phase_idx == self.num_phases - 1)
                if is_final_phase:
                    # Run until global epoch limit
                    subphase_epochs_to_run = max(0, self.max_epochs - self.total_epochs_run)
                    print(f"     Final phase: Training up to global epoch limit ({subphase_epochs_to_run} more epochs)...")
                else:
                    # Regular phase, run standard number of epochs
                    subphase_epochs_to_run = self.epochs_sub_b
                    # Avoid running more epochs than the global limit allows
                    subphase_epochs_to_run = min(subphase_epochs_to_run, max(0, self.max_epochs - self.total_epochs_run))
                    print(f"     Training for {subphase_epochs_to_run} epochs...")

                subphase_start_time = time.time()
                subphase_start_epoch = self.total_epochs_run

                for epoch_in_subphase in range(subphase_epochs_to_run):
                    # Check global limit again inside loop in case subphase_epochs_to_run was large
                    if self.total_epochs_run >= self.max_epochs: break
                    halt = self._run_epoch()

                    if self.total_epochs_run % 100 == 0 or epoch_in_subphase == subphase_epochs_to_run -1:
                        if self.validation_losses[-1] is None:
                            print(f"  Global Epoch {self.total_epochs_run}, Phase {phase_idx + 1}.B, SubEpoch {epoch_in_subphase + 1}/{subphase_epochs_to_run}"
                                  f", Train Loss: {self.training_losses[-1]:.4e}")
                        else:
                            print(f"  Global Epoch {self.total_epochs_run}, Phase {phase_idx + 1}.B, SubEpoch {epoch_in_subphase + 1}/{subphase_epochs_to_run}"
                                  f", Train Loss: {self.training_losses[-1]:.4e}, Val Loss: {self.validation_losses[-1]:.4e}")
                        self._save_checkpoint(phase=self.current_phase, subphase='B') # Keep saving subphase 'B' during B

                    if halt: break

                subphase_duration = time.time() - subphase_start_time
                print(f"  -- Sub-Phase B finished ({self.total_epochs_run - subphase_start_epoch} epochs run) in {subphase_duration:.2f}s --")

                # Update subphase state *after* completing B, ready for the *next* phase's A
                self.current_subphase = 'A'
                # Save checkpoint reflecting that phase B is done, ready for next phase's A
                self._save_checkpoint(phase=self.current_phase, subphase='A')


                # Check global conditions
                if self.halt_requested or self.total_epochs_run >= self.max_epochs:
                    print("Halting or total epochs reached after Sub-Phase B.")
                    break # Exit phase loop

            # Final check before next main phase iteration
            if self.halt_requested or self.total_epochs_run >= self.max_epochs:
                 break # Exit outer phase loop

        # Final save after the loop finishes or breaks
        # Save the state exactly as it ended. If it finished normally, phase will be num_phases-1, subphase 'A'.
        # If it broke early, it saves the state at the point of breaking.
        print("\nSaving final checkpoint...")
        self._save_checkpoint(phase=self.current_phase, subphase=self.current_subphase)