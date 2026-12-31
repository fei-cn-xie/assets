# Day 1 lab: a permission-aware MCP tool server

One small server that exposes four tools an R&D agent needs, built so every
JD-relevant concern is visible and testable:

| Concern | Where it lives |
|---|---|
| Interface design, parameter validation | `server.py` (type hints and `Field` constraints become the JSON Schema) |
| Permission and security constraints | `policy.py` (root confinement, deny list, size limit) |
| Exception handling | `errors.py` + the adapters in `server.py` (`ToolFailure` becomes `ToolError`) |
| Functional tests | `tests/test_tools.py` (pure), `tests/test_server.py` (protocol), `tests/test_transport.py` (stdio) |

The tools are `read_file`, `list_dir`, `search_text` and `run_tests`.

## Run

```powershell
uv sync
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m mcp_tools.client_demo
.venv\Scripts\python -m mcp_tools.wire_demo
```

To click through it by hand, start the MCP Inspector against the stdio server
(set `MCP_TOOLS_ROOT` to the directory you want to expose):

```powershell
npx @modelcontextprotocol/inspector .venv\Scripts\python.exe -m mcp_tools.server
```

## Layout

```
src/mcp_tools/
  policy.py       path sandbox: what may be touched
  errors.py       anticipated failures, written for the model to read
  tools.py        plain functions, no MCP import
  server.py       MCPServer wiring: names, descriptions, schemas, annotations
  client_demo.py  SDK client over stdio
  wire_demo.py    raw newline-delimited JSON-RPC, no SDK
tests/
  test_tools.py      unit tests for the plain functions
  test_server.py     protocol contract via in-process Client
  test_transport.py  stdio subprocess, SDK client and raw JSON-RPC
```

