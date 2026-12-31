"""Speak MCP over stdio with nothing but newline-delimited JSON-RPC.

This is what the SDK does for you on the handshake-era protocol:
initialize -> notifications/initialized -> tools/list -> tools/call.
Note the camelCase keys on the wire (`inputSchema`, `isError`); the Python
attributes are snake_case.

Run:  python -m mcp_tools.wire_demo [workspace-root]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1]
PROTOCOL_VERSION = "2025-11-25"


class Wire:
    """A minimal JSON-RPC 2.0 peer over the server's stdio pipes."""

    def __init__(self, root: Path) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC)
        env["MCP_TOOLS_ROOT"] = str(root)
        env["PYTHONIOENCODING"] = "utf-8"
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "mcp_tools.server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
            cwd=str(root),
        )
        self._next_id = 0

    def _send(self, message: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("server closed the connection")
            message = json.loads(line)
            if message.get("id") == request_id:  # skip notifications
                return message

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)


def run_session(root: Path) -> list[dict[str, Any]]:
    """Run one handshake-era session and return the four responses."""
    wire = Wire(root)
    transcript: list[dict[str, Any]] = []
    try:
        transcript.append(
            wire.request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "wire-demo", "version": "0.1.0"},
                },
            )
        )
        wire.notify("notifications/initialized")
        transcript.append(wire.request("tools/list"))
        transcript.append(
            wire.request("tools/call", {"name": "read_file", "arguments": {"path": "README.md", "max_lines": 5}})
        )
        transcript.append(wire.request("tools/call", {"name": "read_file", "arguments": {"path": ".env"}}))
    finally:
        wire.close()
    return transcript


def main() -> None:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
    for message in run_session(root):
        print(json.dumps(message, indent=2, ensure_ascii=False))
        print()


if __name__ == "__main__":
    main()

