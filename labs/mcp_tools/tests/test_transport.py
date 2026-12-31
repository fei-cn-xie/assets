"""End to end over stdio: the SDK client, and raw JSON-RPC without the SDK."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from mcp import Client

from mcp_tools.client_demo import server_params
from mcp_tools.wire_demo import PROTOCOL_VERSION, run_session

TOOL_NAMES = {"read_file", "list_dir", "search_text", "run_tests"}


async def _asyncio_pipes_available() -> bool:
    """Whether asyncio can spawn a child with piped stdio here.

    On Windows asyncio builds those pipes from named pipes, which the DSH
    sandbox denies. The SDK's stdio transport uses the same mechanism, so the
    test below states the precondition instead of failing in such a sandbox.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "pass", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
        )
    except OSError:
        return False
    await proc.communicate()
    return True


async def test_sdk_client_over_stdio(workspace: Path) -> None:
    if not await _asyncio_pipes_available():
        pytest.skip("asyncio subprocess pipes are unavailable (sandbox blocks named pipes)")
    async with Client(server_params(workspace), mode="auto") as client:
        tools = (await client.list_tools()).tools
        result = await client.call_tool("list_dir", {"path": "."})
    assert {tool.name for tool in tools} == TOOL_NAMES
    assert result.is_error is False
    assert result.structured_content["hidden"] == 1


def test_raw_jsonrpc_handshake(workspace: Path) -> None:
    initialize, tools_list, ok, denied = run_session(workspace)

    assert initialize["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert initialize["result"]["serverInfo"]["name"] == "rd-tools"
    assert "tools" in initialize["result"]["capabilities"]

    assert {tool["name"] for tool in tools_list["result"]["tools"]} == TOOL_NAMES
    read_file = next(tool for tool in tools_list["result"]["tools"] if tool["name"] == "read_file")
    assert read_file["inputSchema"]["required"] == ["path"]

    assert ok["result"]["isError"] is False
    assert "1 | # demo" in ok["result"]["content"][0]["text"]

    assert denied["result"]["isError"] is True
    assert "path_denied" in denied["result"]["content"][0]["text"]
    assert "sk-secret" not in denied["result"]["content"][0]["text"]
