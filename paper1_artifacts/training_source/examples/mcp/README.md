# NestyNet MCP Workflow (MVP)

This repository now includes a minimal read-only MCP server for inspecting
Streamlit fitting runs.

## 1) Run the Streamlit GUI and fit data

```bash
streamlit run examples/gui_app.py
```

In the sidebar:
- enable `Export run artifacts for MCP`
- choose `MCP runs directory` (default: `results/mcp_runs`)
- run a fit

The app writes:
- `status.json`
- `config.json`
- `metrics.json`
- `canonical_metrics.json` (when canonical init metrics are available)
- `factory_layout.json`
- `loss_history.csv`
- `summary.md`
- `model.pt`

to `results/mcp_runs/<run_id>/` and updates `results/mcp_runs/latest.json`.

## 2) Start the MCP server

Install dependency if needed:

```bash
pip install "mcp>=1.0"
```

Run server (stdio transport):

```bash
nestynet-mcp-server
```

Optional custom artifact root:

```bash
NESTYNET_MCP_RUNS_ROOT=/path/to/runs nestynet-mcp-server
```

## 3) Query from an MCP client

Tools:
- `list_runs`
- `get_run_status(run_id="latest")`
- `get_run_metrics(run_id="latest")`
- `get_run_config(run_id="latest")`
- `get_canonical_metrics(run_id="latest")`
- `get_run_summary(run_id="latest")`
- `get_loss_history(run_id="latest")`

Resources:
- `run://catalog`
- `run://latest/status`
- `run://latest/metrics`
- `run://latest/config`
- `run://latest/canonical_metrics`
- `run://latest/summary`
- `run://{run_id}/status`
- `run://{run_id}/metrics`
- `run://{run_id}/config`
- `run://{run_id}/canonical_metrics`
- `run://{run_id}/summary`
