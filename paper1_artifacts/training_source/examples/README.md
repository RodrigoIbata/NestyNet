# Examples

This directory contains runnable NestyNet examples organized by topic.

## Main example folders

- `fitting/` - Function fitting, composition, constraints, benchmarks, and applications
- `PDEs/` - PDE solving demos (Poisson, Burgers, Fokker-Planck, Euler-Lagrange, Allen-Cahn phase transitions)
- `PINNacle/` - starter scripts, fidelity audit, and unified harness for the PINNacle PDE benchmark
- `ODEs/` - ODE and dynamical-system demos (SHO, gravity, Henon-Heiles)
- `Hamiltonian/` - Hamiltonian-specific examples and action-angle workflows
- `utils/` - Numerical integration and complex contour-integral demos
- `fields/` - Field animation and visualization examples
- `canonical_init/` - Canonical initialization demos
- `mcp/` - MCP server integration examples
- `loss_criteria/` - Loss-function examples
- `derivatives/` - Adam vs NestyNet derivative/integral benchmarking and paper plots
- `modularity/` - Adaptor-composition demos (wrappers, observation transforms, residual ladders, physical autoencoders including SHO action-angle)

## Per-folder guides

Some folders include their own `README.md` with script-level details and
recommended execution order:

- `examples/fitting/README.md`
- `examples/PDEs/README.md`
- `examples/PINNacle/README.md`
- `examples/ODEs/README.md`
- `examples/Hamiltonian/README.md`
- `examples/utils/README.md`
- `examples/fields/README.md`
- `examples/canonical_init/README.md`
- `examples/mcp/README.md`
- `examples/derivatives/README.md`
- `examples/modularity/README.md`

## Running examples

From the repository root:

```bash
python examples/fitting/fit_simple.py
python examples/PDEs/FokkerPlanck_forecasting.py
python examples/PDEs/Euler_Lagrange_AllenCahn.py
python examples/PINNacle/burgers1d.py
python examples/PINNacle/run_benchmark.py --profile smoke Burgers1d Poisson2d-C
python examples/PINNacle/run_polish_protocol.py --profile smoke --prefix-epochs 2 --continue-epochs 2 --lm-epochs 2 PNd Poisson2d-C
python examples/PINNacle/run_ablations.py --profile smoke segmentation --cases Burgers1d Poisson2d-C
python examples/PINNacle/burgers2d.py
python examples/PINNacle/gray_scott.py
python examples/PINNacle/kuramoto_sivashinsky.py
python examples/PINNacle/ns2d_c.py
python examples/PINNacle/ns2d_cg.py
python examples/PINNacle/ns2d_lt.py
python examples/PINNacle/heat_inverse.py
python examples/PINNacle/poisson_inverse.py
python examples/PINNacle/poisson2d_c.py
python examples/PINNacle/poisson2d_cg.py
python examples/PINNacle/poisson3d_cg.py
python examples/PINNacle/poisson2d_ms.py
python examples/PINNacle/wave1d_c.py
python examples/PINNacle/wave2d_ms.py
python examples/PINNacle/wave2d_cg.py
python examples/PINNacle/poisson_nd.py
python examples/PINNacle/heat_nd.py
python examples/PINNacle/heat2d_ms.py
python examples/PINNacle/heat2d_cg.py
python examples/PINNacle/heat2d_lt.py
python examples/PINNacle/heat2d_vc.py
python examples/ODEs/SHO_lagrangian.py
python examples/Hamiltonian/ActionAngles.py
python examples/utils/complex_line_integral_demo.py
python examples/derivatives/build_adam_nestynet_paper_metrics.py
python examples/derivatives/plot_adam_nestynet_scatter_2x2.py --metric error
python examples/modularity/01_input_output_wrappers.py
python examples/modularity/06_sho_action_angle_autoencoder.py
```
