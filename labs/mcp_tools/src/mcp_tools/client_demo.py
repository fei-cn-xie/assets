"""Connect to the server over stdio and exercise it, the way an agent host would.

Run:  python -m mcp_tools.client_demo [workspace-root]
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SRC = Path(__file__).resolve().parents[1]


def server_params(root: Path) -> StdioServerParameters:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    env["MCP_TOOLS_ROOT"] = str(root)
    env["PYTHONIOENCODING"] = "utf-8"
    return StdioServerParameters(command=sys.executable, args=["-m", "mcp_tools.server"], env=env, cwd=str(root))


def _first_line(text: str | None) -> str:
    return (text or "").splitlines()[0] if text else ""


async def main() -> None:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
    async with Client(server_params(root), mode="auto") as client:
        print(f"negotiated protocol version: {client.protocol_version}\n")
        for tool in (await client.list_tools()).tools:
            print(f"- {tool.name}: {_first_line(tool.description)}")
            print(f"    input : {json.dumps(tool.input_schema, ensure_ascii=False)}")
            print(f"    output: {json.dumps(tool.output_schema, ensure_ascii=False)}")

        listing = await client.call_tool("list_dir", {"path": "."})
        print(f"\nlist_dir -> {listing.content[0].text}")

        denied = await client.call_tool("read_file", {"path": ".env"})
        print(f"\nread_file('.env') -> is_error={denied.is_error}: {denied.content[0].text}")


if __name__ == "__main__":
    asyncio.run(main())

