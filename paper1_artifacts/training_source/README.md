# NestyNet

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MPL--2.0-blue.svg)](LICENSE)
[![Lint](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)

A PyTorch-based deep learning library for function fitting, solving PDEs, Hamiltonian dynamics, and optimization. NestyNet specializes in segmented neural networks with analytic derivatives for faster training and inference.

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Paper I Reproducibility](#paper-i-reproducibility)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)

## Features

### Core Capabilities

- **Segmented Neural Networks**: Efficient training and inference using segmented model architectures
- **Analytic Derivatives**: Built-in analytic gradient computation for faster optimization
- **Multiple Model Types**: Support for various specialized models (G_Model, P_Model, T_Model, etc.)
- **Advanced Optimization**: Levenberg-Marquardt optimizer with predictive capabilities
- **Incremental Training**: Progressive model building with segment-wise training
- **Scientific Computing**: Specialized tools for PDEs, ODEs, and physics simulations

### Model Architectures

- **G_Model**: Segmented softplus networks for general function approximation
- **P_Model**: Gaussian Mixture Models for probability density estimation
- **T_Model**: t-distribution Mixture Models for robust statistics
- **tJ_Model**: Periodic function models with trigonometric components

### Key Features

- **Parameter Segmentation**: Organized into a, b, c, and K parameter groups
- **Colinearity Avoidance**: Built-in detection and handling of parameter colinearity
- **OSTP Parameter Ordering**: Optimized parameter management for efficient computation
- **Variable Projection**: Separable nonlinear least squares optimization
- **Data Loading**: Specialized loaders for scientific datasets (CSV, FITS, etc.)

## Installation

### Prerequisites

- Python 3.10 or higher
- PyTorch 2.6 or higher
- NumPy 2.2 or higher

### Install from Source

```bash
git clone https://github.com/RodrigoIbata/NestyNet.git
cd NestyNet
pip install -e .
```

### Development Installation

For development with all dependencies:

```bash
git clone https://github.com/RodrigoIbata/NestyNet.git
cd NestyNet
pip install -e .
pip install -r requirements.txt
```

## Paper I Reproducibility

Reviewers should start with [PAPER1_REPRODUCIBILITY.md](PAPER1_REPRODUCIBILITY.md).
It provides the paper-to-code map, exact environment pins, preserved result
artifacts, and commands for regenerating the principal figures.
The exact source that produced the Paper I checkpoints is bundled as an
immutable capsule; the library at the repository root is the current release
and may continue to evolve independently.

The Paper I accuracy package is self-contained in NestyNet: its declared
120-model native derivative-suite run is bundled with the compact tables and
figures. It does not require Paper III or NestyNet-SR. To rebuild only the
compact publication artifacts from existing expensive checkpoints, use:

```bash
python scripts/regenerate_paper1_accuracy.py --stage finalize
```

The exact 120-problem AI Feynman data are hosted separately because the full
archive is 1.9 GiB. After downloading the DOI-backed
`AIF_data_zenodo.tgz`, verify and install the noiseless Paper I data with:

```bash
python data/fetch_aif_data.py --archive /path/to/AIF_data_zenodo.tgz
```

The expected archive SHA-256 and full inventory are documented in
[data/README.md](data/README.md). Fresh statistically equivalent samples can
be generated with `data/regenerate_feynman_data.py`, but they are not the exact
samples used for the reported results.


## Quick Start

You can use NestyNet either from the **command line (CLI)** or directly in **Python**.

### 1. CLI mode

If you have a CSV file with features in columns `x...` and targets in columns `y0, y1, ...`,
you can train a segmented model in one line:

```bash
nestynet-fit path/to/data.csv --model G_Model --segments 32 --batch 2000 --epochs 500 \
  --strategy direct_solve
```

### 2. Forward Evaluation and Analytic Derivatives

```python
import torch
from nestynet.nets import NestyNet_Model

model = NestyNet_Model(
    model_base_name='G_Model',
    Nout_size=1,
    Nx_size=1,
    num_segments=8,
    model_scale=0.1,
    dtype=torch.float64,
    device='cpu'
)

x = torch.linspace(-1.0, 1.0, 64, dtype=torch.float64).reshape(-1, 1)
y = model(x)                              # (samples, outputs)
dy_dx = model.base_model.grad(x)          # (samples, outputs, inputs)
d2y_dx2 = model.base_model.grad_grad(x)   # (samples, outputs, inputs, inputs)
```

For complete fitting and optimizer examples, see `examples/fitting/` and
`examples/derivatives/`.

### Parameter ordering and checkpoints

Inside base models (Segmented_Base_Model) parameters are stored in TSOP order (Type → Segment → Output → Parameter) and registered as a_fit, b_fit, c_fit, K_fit.

All training goes via adaptors (e.g. SegmentedAdaptor, SequentialAdaptor) which re‑host stage parameters as single stage_{i}_managed_params tensors. For segmented stages these tensors are in OSTP order (Output → Segment → Type → Parameter). Non‑segmented stages remain in their PyTorch native (TSOP) order.


## Usage Examples

### PDE Solving

```python
import torch
import nestynet

# Example: Poisson equation
def poisson_residual(x, y, model):
    \"\"\"Residual for Poisson equation: ∇²u = f\"\"\"
    u = model(x)
    hessian = model.base_model.grad_grad(x)
    u_xx = hessian[:, :, 0, 0]
    u_yy = hessian[:, :, 1, 1]
    laplacian = u_xx + u_yy
    f = source_term(x, y)
    return laplacian - f

# Set up model for PDE
model = nestynet.nets.NestyNet_Model(
    model_base_name='G_Model',
    Nout_size=1,  # Single output (solution u)
    Nx_size=2,    # 2D spatial domain
    num_segments=50,
    model_scale=0.1
)

# Configure for PDE solving
adaptor = nestynet.adaptors.SegmentedAdaptor(model)
residual_factory = lambda: poisson_residual

# Train to solve PDE
optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
    model.parameters(),
    [residual_factory],
    cfg=nestynet.optimizer.LMConfig()
)
```

### ODE Integration

```python
# Example: Simple Harmonic Oscillator
def sho_residual(t, model):
    \"\"\"Residual for d²x/dt² + ω²x = 0\"\"\"
    x = model(t)
    x_dot = model.base_model.grad(t)
    x_ddot = model.base_model.grad_grad(t)
    omega = 1.0
    return x_ddot + omega**2 * x

# Set up temporal model
model = nestynet.nets.NestyNet_Model(
    model_base_name='tJ_Model',  # Good for periodic solutions
    Nout_size=1,
    Nx_size=1,  # Time dimension
    num_segments=20
)
```

### Data Loading

```python
# Load scientific data
x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas('data.csv')

# Create physics dataset
dataset = nestynet.dataloader.PhysDataset(
    'data.csv',
    mode='train',
    data_loader=nestynet.dataloader.get_csv_data_as_pandas,
    ndata_select=2000,
    ndata_select_val=500,
    split_policy='random',
    split_seed=42,
    Nxvars=Nxvars
)

# Load astronomical data
from nestynet.dataloader import get_fits_image_data_as_pandas
image_data = get_fits_image_data_as_pandas('image.fits')
```

## API Documentation

### Core Classes

#### `Segmented_Base_Model`

Base class for all NestyNet models with segmented parameter structure.

**Key Methods:**
- `set_active_segments(indices)`: Activate specific segments for training
- `get_parameters()`: Retrieve current parameter values
- `grad(x)`: Compute analytic gradients
- `grad_grad(x)`: Compute second derivatives

#### `SegmentedAdaptor`

Adaptor for segmented models providing optimizer interface.

**Key Methods:**
- `num_parameters()`: Total number of parameters
- `num_parameters_active()`: Number of active parameters
- `blocks()`: Parameter block iterator for optimization

#### `Predictive_LM_Optimizer`

Advanced Levenberg-Marquardt optimizer with predictive capabilities.

**Key Features:**
- Analytic Jacobian computation
- Adaptive damping
- Parameter block processing
- Predictive step estimation

### Model Types

- **G_Model**: `a_i * Softplus(K_{ij} * x_j + b_i)`
- **P_Model**: Gaussian Mixture Model
- **T_Model**: t-distribution Mixture Model
- **tJ_Model**: Trigonometric extension of G_Model

### Parameter Structure

Models use four parameter groups:
- **a**: Amplitude/scaling parameters
- **b**: Bias parameters  
- **c**: Additional scaling (weight normalization)
- **K**: Weight/kernel parameters

## Uncertainty Quantification

`Predictive_LM_Optimizer.estimate_parameter_uncertainty()` supports multiple
inverse-Hessian approximations and covariance models:

- `method="dense" | "hutch" | "lowrank_diag"`
- `covariance="gn" | "sandwich_diag"`

Example:

```python
uq = opt.estimate_parameter_uncertainty(
    method="lowrank_diag",
    covariance="sandwich_diag",
    refresh_linearization=True,
    return_cov=False,
)
stderr = uq["stderr"]
```

You can set optimizer defaults via `LMConfig`:
`uq_covariance_default`, `uq_dense_max`, `uq_pcg_maxit`,
`uq_lowrank_rank`, `uq_lowrank_oversample`, `uq_lowrank_power_iter`.

## Testing

Run the test suite:

```bash
# Canonical local test command (forces this workspace's nestynet import)
./scripts/run_local_pytest.sh -q

# Run a specific test file
./scripts/run_local_pytest.sh tests/optimizer_tests/test_spla.py -q

# Run with coverage
./scripts/run_local_pytest.sh --cov=nestynet --cov-report=html

# Run specific markers
./scripts/run_local_pytest.sh -m "not slow" -q

# Run benchmark matrix (quick mode)
./scripts/run_lm_benchmark.sh fit_simple --quick

# Run RAS benchmark matrix (quick mode)
./scripts/run_lm_benchmark.sh fit_ras --quick

# Run benchmark and save JSON payload
./scripts/run_lm_benchmark.sh fit_simple --quick --json-out results/bench_fit_simple.json

# Save RAS benchmark payload to JSON
./scripts/run_lm_benchmark.sh fit_ras --quick --json-out results/bench_fit_ras.json

# Enforce benchmark acceptance gates (same checker used in CI)
python ./scripts/check_benchmark_gates.py \
  --label fit_simple_ci \
  --json results/phase6_fit_simple_ci.json \
  --config scripts/benchmark_gate_fit_simple_ci.json

# Optional non-blocking tracking gate profile for fit_ras
python ./scripts/check_benchmark_gates.py \
  --label fit_ras_track \
  --json results/phase6_fit_ras_ci.json \
  --config scripts/benchmark_gate_fit_ras_track.json
```

## MCP Server

NestyNet exposes run artifacts through an MCP server:

```bash
# install optional dependency
pip install -e ".[mcp]"

# run server (defaults to ./results/mcp_runs)
nestynet-mcp-server
```

Set `NESTYNET_MCP_RUNS_ROOT=/path/to/runs` to override the artifact root.

## Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Clone repository
git clone https://github.com/RodrigoIbata/NestyNet.git
cd NestyNet

# Install development dependencies
pip install -e ".[dev]"

# Run formatting
ruff format nestynet/

# Run linting and type checking
ruff check nestynet/
mypy nestynet/
```

### Code Style

We use:
- [Ruff](https://github.com/astral-sh/ruff) for formatting, import sorting, and linting
  (configured under `[tool.ruff]` in `pyproject.toml`)
- [mypy](https://github.com/python/mypy) for type checking

## Examples

See the `examples/` directory for comprehensive examples:

- `examples/fitting/`: Function fitting examples
- `examples/PDEs/`: PDE solving examples
- `examples/ODEs/`: ODE integration examples
- `examples/utils/`: Numerical integration and complex contour-integral demos
- `examples/derivatives/`: Adam vs NestyNet derivative/integral benchmarking and paper plots
- `examples/modularity/`: Adaptor-composition demos (wrappers, observation transforms, residual ladders, physical autoencoders)

See `examples/README.md` for a per-folder index and recommended run order.

Utility integral examples include:

```bash
python examples/utils/complex_line_integral_demo.py
python examples/utils/cauchy_integral_formula_demo.py
python examples/utils/greens_theorem_area_demo.py
```

Derivative comparison examples include:

```bash
python examples/derivatives/build_adam_nestynet_paper_metrics.py
python examples/derivatives/plot_adam_nestynet_scatter_2x2.py
python examples/derivatives/plot_adam_nestynet_scatter_2x2.py --metric error
```

Modularity examples include:

```bash
python examples/modularity/01_input_output_wrappers.py
python examples/modularity/02_observation_model_swap.py
python examples/modularity/03_periodic_residual_geometry.py
python examples/modularity/04_residual_ladder.py
python examples/modularity/05_boltzmann_autoencoder.py
python examples/modularity/06_sho_action_angle_autoencoder.py
```

Here is a minimal pattern using the current interfaces:

```python
import torch, nestynet
from nestynet.default_setup import dtype, initialize_environment
initialize_environment(42)

# 1) Build model (analytic derivatives available)
Nout, Nx, S = 1, 4, 32
model = nestynet.nets.NestyNet_Model('G_Model', Nout, Nx, S, 0.1, dtype, torch.device('cpu'))

# 2) Wrap in an adaptor (segment-aware provider)
provider = nestynet.adaptors.SegmentedAdaptor(model)

# 3) ResidualsModule over a dataloader
dl = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(torch.randn(1024,Nx,dtype=dtype), torch.randn(1024,Nout,dtype=dtype)),
    batch_size=256, shuffle=True, drop_last=True)
residuals = nestynet.optimizer.ResidualsModule([provider], dataloader=dl)

# 4) Optimizer
cfg = nestynet.optimizer.LMConfig(LM_strategy='explicit', iter_info=10, chisq_tol=1e-8)
opt = nestynet.optimizer.Predictive_LM_Optimizer(model.parameters(), [residuals], cfg=cfg)

# 5) Step loop
for it in range(200):
    chisq = opt.step()  # optionally pass val modules via cfg/residual_module_factories_val
    if opt.state.get('halt'): break
```

## Performance

NestyNet is designed for performance:

- **Analytic Derivatives**: Faster than automatic differentiation
- **Segmented Architecture**: Efficient parameter management
- **Optimized Algorithms**: Specialized for scientific computing
- **Memory Efficient**: Careful memory management for large problems

## Citing NestyNet

If you use NestyNet in your research, please cite:

```bibtex
@software{nestynet2026,
  title={NestyNet: A PyTorch Library for Segmented Neural Networks},
  author={Rodrigo Ibata},
  year={2026},
  url={https://github.com/RodrigoIbata/NestyNet}
}
```

## License

This project is licensed under the MPL‑2.0 License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built on [PyTorch](https://pytorch.org/)
- Inspired by scientific computing needs in physics and astronomy
- Developed for research in computational physics and machine learning

## Contact

- **Author**: Rodrigo Ibata
- **Email**: rodrigo.ibata@astro.unistra.fr
- **GitHub**: [https://github.com/RodrigoIbata/NestyNet](https://github.com/RodrigoIbata/NestyNet)

---

For more detailed documentation, please refer to the [full documentation](https://nestynet.readthedocs.io/) (coming soon).
