# nestynet/optimizer/registry.py

# Global dictionary to store provider offsets
provider_offset = {}

# Optional helper functions for managing the registry
def register_offset(provider_id, offset_value):
    """Register an offset for a specific provider."""
    provider_offset[provider_id] = offset_value

def get_offset(provider_id, default=None):
    """Get the offset for a provider, with optional default value."""
    return provider_offset.get(provider_id, default)

def clear_offsets():
    """Clear all registered offsets."""
    provider_offset.clear()
