Modularity Examples
===================

These examples focus on composing adaptors to change model behavior without
rewriting base networks.

Scripts
-------

* ``01_input_output_wrappers.py``:
  compose ``InputTransformAdaptor`` + ``OutputLinkAdaptor`` over one segmented
  base provider.
* ``02_observation_model_swap.py``:
  wrap a latent model with ``ObservationTransformAdaptor`` and an x-dependent
  linear projection.
* ``03_periodic_residual_geometry.py``:
  use wrapped-angle residual geometry with ``ResidualTransformAdaptor``.
* ``04_residual_ladder.py``:
  build a stacked/bypass residual ladder from ``DualSegmentedAdaptor``,
  ``ConcatAdaptor``, and ``IdentityAdaptor``.
* ``05_boltzmann_autoencoder.py``:
  physical autoencoder where latent ``beta`` is decoded by fixed Boltzmann
  thermodynamics.
* ``06_sho_action_angle_autoencoder.py``:
  segmented residual encoder with a fixed SHO action-angle decoder, reporting
  reconstruction and latent/energy accuracy.

Run
---

From repository root::

   python examples/modularity/01_input_output_wrappers.py
   python examples/modularity/02_observation_model_swap.py
   python examples/modularity/03_periodic_residual_geometry.py
   python examples/modularity/04_residual_ladder.py
   python examples/modularity/05_boltzmann_autoencoder.py
   python examples/modularity/06_sho_action_angle_autoencoder.py

See ``examples/modularity/README.md`` for per-script notes.

