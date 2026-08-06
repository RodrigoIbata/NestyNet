# Contributing to NestyNet

Contributions are welcome. This is a short guide; see `README.md` and `docs/`
for architecture and usage details.

## Development setup

```bash
pip install -e ".[dev]"
```

## Running the tests

```bash
./scripts/run_local_pytest.sh -q
```

## Code style

The project uses [Ruff](https://github.com/astral-sh/ruff) for formatting,
import sorting, and linting, and [mypy](https://github.com/python/mypy) for
type checking. The Ruff configuration lives under `[tool.ruff]` in
`pyproject.toml`:

```bash
ruff format nestynet/
ruff check nestynet/
mypy nestynet/
```

## Pull requests

- Keep changes focused and accompanied by tests where practical.
- Run the test suite and the linters before opening a PR.
- Use float64 by default for scientific-accuracy-sensitive code paths.
