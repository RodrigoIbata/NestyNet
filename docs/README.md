# NestyNet Documentation

This directory contains the Sphinx documentation for NestyNet.

## Building the Documentation

### Install Dependencies

First, install the documentation dependencies:

```bash
pip install -e ".[docs]"
```

Or install all dependencies including Sphinx:

```bash
pip install sphinx sphinx_rtd_theme sphinx-autodoc-typehints
```

### Build HTML Documentation

#### On Unix/macOS:

```bash
cd docs
make html
```

#### On Windows:

```bash
cd docs
make.bat html
```

### View the Documentation

The built documentation will be in `docs/build/html/`. Open `index.html` in your browser:

```bash
# macOS
open build/html/index.html

# Linux
xdg-open build/html/index.html

# Windows
start build/html/index.html
```

### Clean Build Files

```bash
# Unix/macOS
make clean

# Windows
make.bat clean
```

## Live Reload (Optional)

For live reloading during development, install `sphinx-autobuild`:

```bash
pip install sphinx-autobuild
```

Then run:

```bash
make livehtml
```

This will start a local server at http://127.0.0.1:8000 that automatically rebuilds and refreshes when you make changes.

## Documentation Structure

```
docs/
├── source/
│   ├── conf.py              # Sphinx configuration
│   ├── index.rst            # Main documentation page
│   ├── getting_started.rst  # Getting started guide
│   ├── development.rst      # Development guide
│   ├── api/                 # API reference
│   │   ├── index.rst
│   │   ├── nets.rst
│   │   ├── adaptors.rst
│   │   ├── optimizer.rst
│   │   └── ...
│   ├── user_guide/          # User guides
│   │   ├── index.rst
│   │   ├── models.rst
│   │   ├── optimization.rst
│   │   └── ...
│   └── examples/            # Examples
│       ├── index.rst
│       └── ...
├── Makefile                 # Build script (Unix/macOS)
├── make.bat                 # Build script (Windows)
└── README.md               # This file
```

## Contributing to Documentation

When adding new features:

1. Add docstrings to your code (Google/NumPy style)
2. Update relevant `.rst` files in `docs/source/`
3. Rebuild the documentation to check formatting
4. Submit with your code changes

## Troubleshooting

### Import Errors

If you get import errors when building, make sure NestyNet is installed:

```bash
pip install -e .
```

### Missing Dependencies

If Sphinx complains about missing modules:

```bash
pip install -e ".[docs]"
```

### Build Warnings

Sphinx may show warnings about missing references or formatting issues. Fix these to ensure clean documentation.
