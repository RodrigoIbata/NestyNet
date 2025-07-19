# nestynet/__init__.py

# Import main components you want to expose
from ._patch import torch
from .nets import *
from .optimizer import *
from .adaptors import *
from .dataloader import *
from .training_utils import *
from .utils import *
from .separability import *
from .losses import *

# Optional: Package metadata
__version__ = '0.1.0'
__author__ = 'Rodrigo Ibata'
