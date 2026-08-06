Data Loading
============

.. automodule:: nestynet.dataloader
   :members:
   :undoc-members:
   :show-inheritance:

Dataset Classes
---------------

PhysDataset
~~~~~~~~~~~

.. autoclass:: nestynet.dataloader.dataloader.PhysDataset
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Dataset class for scientific data with train/validation splits. The default,
``split_policy="random"``, uses ``split_seed=42`` to build reproducible,
disjoint randomized train/validation subsets. Use
``split_policy="contiguous"`` when source row order is part of the scientific
protocol. Independently constructed train and validation datasets must use the
same policy and seed.

OrbitDataset
~~~~~~~~~~~~

.. autoclass:: nestynet.dataloader.dataloader.OrbitDataset
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Specialized dataset for orbital dynamics data. ``shuffle_stream_members``
controls within-stream member order independently of ``split_policy``.

Data Loading Functions
----------------------

CSV Data
~~~~~~~~

.. autofunction:: nestynet.dataloader.dataloader.get_csv_data_as_pandas

Load CSV data for training. Expects columns with prefixes for features (default: 'x') and targets (default: 'y').

FITS Data
~~~~~~~~~

.. autofunction:: nestynet.dataloader.dataloader.get_fits_image_data_as_pandas

Load FITS astronomical data as pandas DataFrame.

Hamilton-Jacobi Datasets
-------------------------

.. automodule:: nestynet.dataloader.hj_datasets
   :members:
   :undoc-members:
   :show-inheritance:
