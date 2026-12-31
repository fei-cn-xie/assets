"""Protocol contract: what a client sees through MCP, in both connect modes."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import write_test
from mcp import Client

from mcp_tools.policy import WorkspacePolicy
from mcp_tools.server import build_server

# "auto" negotiates the modern protocol, "legacy" forces the initialize handshake.
MODES = ["auto", "legacy"]
TOOL_NAMES = {"read_file", "list_dir", "search_text", "run_tests"}


@pytest.fixture
def server(policy: WorkspacePolicy):
    return build_server(policy)


@pytest.mark.parametrize("mode", MODES)
async def test_tool_listing_is_a_usable_contract(server, mode: str) -> None:
    async with Client(server, mode=mode) as client:
        tools = (await client.list_tools()).tools
    by_name = {tool.name: tool for tool in tools}
    assert set(by_name) == TOOL_NAMES
    for tool in tools:
        assert tool.description and tool.description.strip()
        assert tool.input_schema["type"] == "object"
        assert tool.input_schema["properties"]
        assert tool.output_schema and tool.output_schema["type"] == "object"
        assert tool.annotations is not None
        assert tool.annotations.open_world_hint is False
    read_file = by_name["read_file"]
    assert read_file.input_schema["required"] == ["path"]
    assert read_file.input_schema["properties"]["max_lines"]["maximum"] == 500
    assert read_file.input_schema["properties"]["start_line"]["minimum"] == 1
    assert read_file.annotations.read_only_hint is True
    assert by_name["run_tests"].annotations.read_only_hint is False


@pytest.mark.parametrize("mode", MODES)
async def test_successful_call_returns_text_and_structured_content(server, mode: str) -> None:
    async with Client(server, mode=mode) as client:
        result = await client.call_tool("read_file", {"path": "src/app.py", "max_lines": 2})
    assert result.is_error is False
    assert result.structured_content["path"] == "src/app.py"
    assert result.structured_content["end_line"] == 2
    assert result.structured_content["truncated"] is True
    assert "1 | def add(a, b):" in result.content[0].text


@pytest.mark.parametrize("mode", MODES)
async def test_denied_path_is_reported_without_leaking_content(server, mode: str) -> None:
    async with Client(server, mode=mode) as client:
        result = await client.call_tool("read_file", {"path": ".env"})
    assert result.is_error is True
    text = result.content[0].text
    assert "path_denied" in text
    assert "sk-secret" not in text


@pytest.mark.parametrize("mode", MODES)
async def test_escaping_the_root_is_rejected(server, mode: str) -> None:
    async with Client(server, mode=mode) as client:
        result = await client.call_tool("read_file", {"path": "../outside.txt"})
    assert result.is_error is True
    assert "path_outside_root" in result.content[0].text


@pytest.mark.parametrize("mode", MODES)
async def test_schema_violation_is_reported_as_a_tool_error(server, mode: str) -> None:
    async with Client(server, mode=mode) as client:
        result = await client.call_tool("read_file", {"path": "src/app.py", "max_lines": 10_000})
    assert result.is_error is True
    assert "max_lines" in result.content[0].text


@pytest.mark.parametrize("mode", MODES)
async def test_unknown_tool_is_rejected(server, mode: str) -> None:
    async with Client(server, mode=mode) as client:
        result = await client.call_tool("delete_everything", {})
    assert result.is_error is True
    assert "delete_everything" in result.content[0].text


async def test_run_tests_through_the_protocol(server, workspace: Path) -> None:
    write_test(workspace, "test_ok.py", "def test_ok():\n    assert True\n")
    async with Client(server) as client:
        result = await client.call_tool("run_tests", {"target": "tests"})
    assert result.is_error is False
    assert result.structured_content["exit_code"] == 0
    assert "passed" in result.structured_content["summary"]

