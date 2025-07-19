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
