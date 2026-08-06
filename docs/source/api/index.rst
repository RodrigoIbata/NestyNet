API Reference
=============

This section contains the complete API reference for NestyNet.

.. toctree::
   :maxdepth: 2

   nets
   adaptors
   optimizer
   stat
   dataloader
   losses
   utils

Overview
--------

NestyNet's API is organized into several main modules:

* :doc:`nets` - Neural network models (G_Model, G_Model_ZeroAtOrigin, Complex_G_Model, G_WN_Model, G_WNs_Model_varpro, P_Model, P_Time_Model, T_Model, tJ_Model, PolyAutograd)
* :doc:`adaptors` - Provider interfaces for optimizers
* :doc:`optimizer` - Levenberg-Marquardt optimization
* :doc:`stat` - The statistical sister layer: function-space posteriors from converged fits
* :doc:`dataloader` - Data loading utilities for scientific datasets
* :doc:`losses` - Loss functions and residual computations
* :doc:`utils` - Utility functions and helpers
