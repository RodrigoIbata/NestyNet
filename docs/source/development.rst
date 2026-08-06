Development Guide
=================

This guide is for developers contributing to NestyNet.

Development Setup
-----------------

Clone and Install
~~~~~~~~~~~~~~~~~

::

   git clone https://github.com/your-username/nestynet.git
   cd nestynet
   pip install -e ".[dev]"

This installs NestyNet in editable mode with all development dependencies.

Code Organization
-----------------

Project Structure
~~~~~~~~~~~~~~~~~

::

   nestynet/
   ├── nets/               # Model implementations
   ├── adaptors/           # Provider interfaces
   ├── optimizer/          # Optimization algorithms
   │   └── predictive_lm/  # Levenberg-Marquardt implementation
   ├── dataloader/         # Data loading utilities
   ├── losses/             # Loss functions
   ├── utils/              # General utilities
   ├── coords/             # Coordinate map classes
   ├── mcp/                # MCP server for AI assistant integration
   ├── distributed/        # Distributed training operations
   └── training_utils/     # Training helpers

   tests/                  # Test suite
   examples/               # Usage examples
   docs/                   # Documentation
   extras/                 # Additional utilities

Testing
-------

Run Tests
~~~~~~~~~

::

   # All tests
   ./scripts/run_local_pytest.sh -q

   # Specific test file
   ./scripts/run_local_pytest.sh tests/test_spla.py -q

   # With coverage
   ./scripts/run_local_pytest.sh --cov=nestynet --cov-report=html

   # Skip slow tests
   ./scripts/run_local_pytest.sh -m "not slow" -q

   # Benchmark matrix (quick run)
   ./scripts/run_lm_benchmark.sh fit_simple --quick

   # RAS benchmark matrix (quick run)
   ./scripts/run_lm_benchmark.sh fit_ras --quick

   # Save benchmark payload to JSON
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

MCP Development
---------------

The optional MCP server exposes run artifacts from ``results/mcp_runs`` (or a
custom root configured via ``NESTYNET_MCP_RUNS_ROOT``)::

   pip install -e ".[mcp]"
   nestynet-mcp-server

Test Organization
~~~~~~~~~~~~~~~~~

Tests use pytest fixtures defined in:

* ``tests/conftest.py``: import bootstrap that forces local workspace package resolution
* ``tests/general_tests/conftest.py``: shared model/provider fixtures

* ``small_model``: Small G_Model for testing
* ``provider``: SegmentedAdaptor instance
* ``toy_batch``: Small batch of test data

Example test::

   def test_model_forward(small_model, toy_batch):
       x, _ = toy_batch
       output = small_model(x)
       assert output.shape == (x.shape[0], small_model.Nout_size)

Code Quality
------------

Linting
~~~~~~~

::

   # Run ruff linter
   ruff check nestynet/

   # Auto-fix issues
   ruff check --fix nestynet/

Formatting
~~~~~~~~~~

::

   # Format code
   ruff format nestynet/

Type Checking
~~~~~~~~~~~~~

::

   # Run mypy
   mypy nestynet/

License Headers
---------------

All source files must include the MPL-2.0 license header::

   # SPDX-License-Identifier: MPL-2.0
   # Copyright (c) 2023-2026 Rodrigo Ibata
   # This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   # If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
   # This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

Contributing Guidelines
-----------------------

1. **Fork the repository** and create a feature branch
2. **Write tests** for new functionality
3. **Follow existing code style** (enforced by ruff)
4. **Add type hints** where appropriate
5. **Update documentation** for API changes
6. **Run tests** before submitting
7. **Write clear commit messages**

Pull Request Process
~~~~~~~~~~~~~~~~~~~~

1. Ensure all tests pass
2. Update CHANGELOG.md with your changes
3. Update documentation if needed
4. Submit PR with clear description
5. Address review feedback

Building Documentation
----------------------

Local Build
~~~~~~~~~~~

::

   # Install documentation dependencies
   pip install -e ".[dev]"

   # Build HTML documentation
   cd docs
   sphinx-build -b html source build/html

   # View in browser
   open build/html/index.html  # macOS
   xdg-open build/html/index.html  # Linux

The documentation will be available at ``docs/build/html/index.html``.

Documentation Style
~~~~~~~~~~~~~~~~~~~

* Use reStructuredText format
* Include code examples
* Add docstrings to all public APIs
* Use Google/NumPy style docstrings

Example docstring::

   def function_name(arg1: int, arg2: str) -> bool:
       """Brief description.

       Longer description if needed.

       Args:
           arg1: Description of arg1
           arg2: Description of arg2

       Returns:
           Description of return value

       Raises:
           ValueError: When something goes wrong
       """
       pass

Continuous Integration
----------------------

GitHub Actions runs tests automatically on:

* Push to main/master
* Pull requests

See ``.github/workflows/pytest.yml`` for configuration.

Version Management
------------------

Version is set in ``pyproject.toml``::

   [project]
   name = "nestynet"
   version = "0.1.0"

Follow semantic versioning:

* **MAJOR**: Breaking changes
* **MINOR**: New features (backward compatible)
* **PATCH**: Bug fixes

Release Process
---------------

1. Update version in ``pyproject.toml``
2. Update CHANGELOG.md
3. Create git tag::

      git tag v0.1.0
      git push origin v0.1.0

4. Build package::

      python -m build

5. Upload to PyPI (when ready for public release)::

      python -m twine upload dist/*

Best Practices
--------------

Code Style
~~~~~~~~~~

* Use descriptive variable names
* Keep functions focused and small
* Add comments for complex logic
* Use type hints

Performance
~~~~~~~~~~~

* Profile before optimizing
* Use ``torch.no_grad()`` during evaluation
* Prefer in-place operations when safe
* Use appropriate dtype (float64 for scientific computing)

Memory Management
~~~~~~~~~~~~~~~~~

* Clean up large tensors when done
* Use ``del`` and ``torch.cuda.empty_cache()`` if needed
* Monitor memory usage with ``psutil``

Debugging
~~~~~~~~~

* Use ``torch.autograd.set_detect_anomaly(True)`` for numerical issues
* Add assertions for shape checking
* Use descriptive error messages
* Log intermediate values when debugging
