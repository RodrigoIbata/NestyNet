# Modularity Examples

Small examples focused on adaptor composability.

## Scripts

| Script | What it demonstrates |
|---|---|
| `01_input_output_wrappers.py` | Compose `InputTransformAdaptor` and `OutputLinkAdaptor` on top of the same base `SegmentedAdaptor` to handle log-scaled inputs and enforce positive outputs (`ExpLink`). |
| `02_observation_model_swap.py` | Wrap a latent-state provider with `ObservationTransformAdaptor` + `LinearProjectionTransform` so training is done in observation space without changing the base model. |
| `03_periodic_residual_geometry.py` | Use `ResidualTransformAdaptor` with a custom wrapped-angle residual transform to make periodic variables train with circular residuals instead of raw angle differences. |
| `04_residual_ladder.py` | Build a coarse-to-fine residual ladder from `DualSegmentedAdaptor`, `ConcatAdaptor`, and `IdentityAdaptor` to demonstrate stacks plus explicit bypass connections. |
| `05_boltzmann_autoencoder.py` | Physical autoencoder for a two-level Boltzmann system: learns inverse-temperature latent `beta` with a fixed thermodynamic decoder, highlighting why high latent accuracy matters. |
| `06_sho_action_angle_autoencoder.py` | High-accuracy SHO action-angle autoencoder using a segmented residual encoder plus a fixed physics decoder (`ObservationTransformAdaptor`), with direct latent/energy diagnostics. |

## Run

From repository root:

```bash
python examples/modularity/01_input_output_wrappers.py
python examples/modularity/02_observation_model_swap.py
python examples/modularity/03_periodic_residual_geometry.py
python examples/modularity/04_residual_ladder.py
python examples/modularity/05_boltzmann_autoencoder.py
python examples/modularity/06_sho_action_angle_autoencoder.py
```

All scripts are self-contained and generate synthetic data internally.
