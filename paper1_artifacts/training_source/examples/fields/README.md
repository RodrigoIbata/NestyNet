# Field Visualizations

Animated 2D field visualizations produced by random NestyNet segmented networks.
Each style demonstrates a different NestyNet capability.

## Styles

| Style | What it shows | NestyNet feature |
|-------|--------------|------------------|
| **landscape** | Evolving scalar field as a colour map | Forward evaluation `model(x)` |
| **curl** | Vorticity of a 2-component vector field | Analytic Jacobian `model.grad(x)` |
| **interference** | RGB interference fringes from a 3-output model | Multi-output evaluation |
| **wave** | Gradient-magnitude ripples | Analytic gradient magnitude via `model.grad(x)` |

The `curl` and `wave` styles use NestyNet's analytic Jacobian (`model.grad`) to
compute exact spatial derivatives, which is 10-100x faster than autograd and avoids
finite-difference approximation errors.

## Usage

```bash
# Display interactively
python field_animations.py --style landscape

# Save a single style as MP4
python field_animations.py --style curl --save

# Generate all four styles
python field_animations.py --all --save

# Adjust resolution and seed
python field_animations.py --style wave --res 512 --seed 42
```

Saving requires `ffmpeg` to be installed.
