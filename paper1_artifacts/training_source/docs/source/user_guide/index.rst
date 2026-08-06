User Guide
==========

This guide provides detailed information about using NestyNet for scientific computing applications.

.. toctree::
   :maxdepth: 2

   models
   density_models
   optimization
   spla
   parameter_ordering
   canonical_init
   incremental_training
   evidence_regularization
   sister_model
   prox_aux_losses
   pde_solving
   ode_integration

Overview
--------

NestyNet is designed for scientific computing with a focus on:

* **Analytic Derivatives**: Models provide built-in analytic gradients and Hessians for efficient optimization
* **Segmented Architecture**: Models are divided into segments that can be trained incrementally
* **Flexible Adaptors**: Provider system allows composition of complex training pipelines
* **Advanced Optimization**: Levenberg-Marquardt algorithm with predictive capabilities

Typical Workflow
----------------

1. **Initialize Environment**::

      from nestynet.default_setup import initialize_environment, dtype
      initialize_environment(42)  # Set random seed

2. **Create Model**::

      import nestynet
      model = nestynet.nets.NestyNet_Model('G_Model', Nout, Nx, segments, 0.1, dtype, device)

3. **Set Up Adaptor and Residuals**::

      def residual_factory(_opt):
          adaptor = nestynet.adaptors.SegmentedAdaptor(model)
          return nestynet.optimizer.ResidualsModule(
              [adaptor], dataloader=dataloader, device=device
          )

4. **Configure Optimizer**::

      cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve')
      opt = nestynet.optimizer.Predictive_LM_Optimizer(
          list(model.parameters()), [residual_factory], cfg=cfg
      )

5. **Train**::

      for epoch in range(max_epochs):
          loss = opt.step()
          if opt.state.get('halt'): break
