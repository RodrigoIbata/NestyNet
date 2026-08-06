Incremental Training
====================

One of NestyNet's key features is incremental training: progressively adding segments to increase model capacity.

Overview
--------

Instead of training all segments at once, you can:

1. Start with a small number of segments
2. Train until convergence
3. Add more segments
4. Continue training

This approach often leads to better solutions and faster convergence.

Basic Usage
-----------

Simple Example
~~~~~~~~~~~~~~

::

   import torch
   import nestynet
   from nestynet.default_setup import initialize_environment, dtype

   initialize_environment(42)
   device = torch.device('cpu')

   # Create model with 30 segments total
   model = nestynet.nets.NestyNet_Model('G_Model', 2, 3, 30, 0.1, dtype, device)

   # Start with only 10 segments
   model.set_active_segments(torch.arange(10))

   # Set up training (X, Y, S: inputs, targets, per-point sigmas)
   dataloader = torch.utils.data.DataLoader(
       torch.utils.data.TensorDataset(X, Y, S),
       batch_size=X.shape[0], shuffle=False
   )
   adaptor = nestynet.adaptors.SegmentedAdaptor(model)
   residuals = nestynet.optimizer.ResidualsModule(
       [adaptor], dataloader=dataloader, device=device
   )
   cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve')
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(), [lambda _: residuals], cfg=cfg
   )

   # Train first 10 segments
   print("Training with 10 segments...")
   for epoch in range(100):
       loss = opt.step()
       if opt.state.get('halt'):
           break

   # Add more segments
   model.set_active_segments(torch.arange(20))
   print("Training with 20 segments...")

   # Continue training
   for epoch in range(100):
       loss = opt.step()
       if opt.state.get('halt'):
           break

Progressive Addition Strategy
------------------------------

Geometric Growth
~~~~~~~~~~~~~~~~

Double the number of segments at each stage::

   segments_schedule = [5, 10, 20, 40]

   for num_segments in segments_schedule:
       model.set_active_segments(torch.arange(num_segments))

       for epoch in range(max_epochs):
           loss = opt.step()
           if opt.state.get('halt'):
               break

       print(f"Completed training with {num_segments} segments")

Linear Growth
~~~~~~~~~~~~~

Add a fixed number of segments at each stage::

   step = 10
   max_segments = 50

   for num_segments in range(step, max_segments + 1, step):
       model.set_active_segments(torch.arange(num_segments))

       for epoch in range(max_epochs):
           loss = opt.step()
           if opt.state.get('halt'):
               break

Adaptive Growth
~~~~~~~~~~~~~~~

Add segments based on convergence quality::

   current_segments = 5
   max_segments = 50

   while current_segments <= max_segments:
       model.set_active_segments(torch.arange(current_segments))

       # Train
       for epoch in range(max_epochs):
           loss = opt.step()
           if opt.state.get('halt'):
               break

       # Check if more capacity needed
       final_loss = loss
       if final_loss > target_loss:
           # Add more segments
           current_segments += 5
       else:
           # Achieved target, done
           break

Selective Segment Activation
-----------------------------

You can activate any subset of segments::

   # Activate specific segments
   active_indices = torch.tensor([0, 2, 5, 7, 10, 15])
   model.set_active_segments(active_indices)

   # Activate random subset
   all_segments = torch.arange(model.num_segments)
   active = all_segments[torch.randperm(len(all_segments))[:20]]
   model.set_active_segments(active)

Segment Shuffling
-----------------

The ``SegmentedAdaptor`` supports automatic segment shuffling during training::

   adaptor = nestynet.adaptors.SegmentedAdaptor(
       model,
       shuffle_parameters=True,
       shuffle_frequency=10  # Shuffle every 10 epochs
   )

This can help escape local minima and improve convergence.

Parameter Reseeding
-------------------

If some segments are not contributing, reseed them::

   # Check segment activity
   with torch.no_grad():
       x_test = torch.randn(100, 3, dtype=dtype, device=device)
       outputs = model(x_test)

   # Reseed underperforming segments
   for seg_idx in range(model.num_segments):
       if should_reseed(seg_idx):  # Your criterion
           model.reseed_segment(seg_idx)

Monitoring Segment Contributions
---------------------------------

Track which segments contribute most::

   import torch

   def analyze_segment_contributions(model, x_data):
       """Analyze contribution of each segment."""
       model.eval()

       with torch.no_grad():
           # Get per-segment outputs
           contributions = []

           for seg_idx in range(model.num_segments):
               # Temporarily activate only this segment
               original_active = model.active_segments.clone()
               model.set_active_segments(torch.tensor([seg_idx]))

               # Evaluate
               output = model(x_data)
               contribution = output.abs().mean().item()
               contributions.append(contribution)

               # Restore
               model.set_active_segments(original_active)

       return contributions

   # Usage
   x_test = torch.randn(100, 3, dtype=dtype, device=device)
   contributions = analyze_segment_contributions(model, x_test)

   print("Segment contributions:")
   for i, c in enumerate(contributions):
       print(f"  Segment {i}: {c:.6f}")

Best Practices
--------------

1. **Start Small**: Begin with fewer segments than you think you need
2. **Monitor Convergence**: Check if adding segments actually helps
3. **Use Consistent Seeds**: Initialize environment for reproducibility
4. **Track History**: Save models after each stage
5. **Validate**: Check validation loss after adding segments
6. **Consider Regularization**: May want to regularize as capacity increases

Example: Complete Incremental Training
---------------------------------------

::

   import torch
   import nestynet
   from nestynet.default_setup import initialize_environment, dtype

   initialize_environment(42)
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

   # Create model
   model = nestynet.nets.NestyNet_Model('G_Model', 2, 3, 50, 0.1, dtype, device)

   # Set up data (your data here)
   dataloader = ...  # Your dataloader

   # Training schedule
   segment_schedule = [5, 10, 20, 30, 40, 50]
   best_loss = float('inf')
   best_num_segments = 0

   for num_segments in segment_schedule:
       print(f"\n{'='*50}")
       print(f"Training with {num_segments} segments")
       print(f"{'='*50}\n")

       # Activate segments
       model.set_active_segments(torch.arange(num_segments))

       # Create fresh optimizer for this stage
       adaptor = nestynet.adaptors.SegmentedAdaptor(model)
       residuals = nestynet.optimizer.ResidualsModule(
           [adaptor], dataloader=dataloader, device=device
       )
       cfg = nestynet.optimizer.LMConfig(
           LM_strategy='direct_solve',
           max_iter=200,
           iter_info=10
       )
       opt = nestynet.optimizer.Predictive_LM_Optimizer(
           model.parameters(), [lambda _: residuals], cfg=cfg
       )

       # Train
       for epoch in range(200):
           loss = opt.step()

           if opt.state.get('halt'):
               print(f"Converged at epoch {epoch}")
               break

       # Track best
       if loss < best_loss:
           best_loss = loss
           best_num_segments = num_segments
           # Save checkpoint
           torch.save(model.state_dict(), f'model_{num_segments}_segments.pt')

       print(f"Final loss: {loss:.6e}")

       # Early stopping if not improving
       if loss > best_loss * 1.1:  # 10% worse than best
           print("Not improving, stopping incremental training")
           break

   print(f"\nBest configuration: {best_num_segments} segments, loss: {best_loss:.6e}")

   # Load best model
   model.load_state_dict(torch.load(f'model_{best_num_segments}_segments.pt'))
