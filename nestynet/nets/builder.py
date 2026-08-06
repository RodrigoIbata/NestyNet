# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# builder.py
_MODEL_REGISTRY = {}

def register(cls):
    _MODEL_REGISTRY[cls.__name__] = cls
    return cls

# ------------- change signature: add *args ---------------------------
def build(name: str, *args, **kwargs):
    """
    Factory: return an *instance* of the requested model class,
    forwarding all positional and keyword arguments to its constructor.
    """
    try:
        cls = _MODEL_REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown model '{name}'")
    return cls(*args, **kwargs)

def get_model_class(name: str):
    """Get the model class from the registry without instantiating it."""
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(_MODEL_REGISTRY.keys())}")
    return _MODEL_REGISTRY[name]
