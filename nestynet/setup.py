# NestyNet/__init__.py

# Import main components to expose
from .nets import *
from .optimizer import *
from .dataloader import *

# You can also explicitly list what should be available
__all__ = [
    # Add specific classes/functions you want to expose
    # For example:
    'NestyNetModel',
    'NestyOptimizer',
    'DataLoader',
    'Separabilities'
]

# Optional: Package metadata
__version__ = '0.1.0'
__author__ = 'Rodrigo Ibata'
