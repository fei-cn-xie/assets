"""MCP wiring: thin adapters between the protocol and the pure tools.

This layer owns what the model and the client see:

* tool names, descriptions and JSON Schemas;
* tool annotations (hints for UIs and policy engines, never a security boundary);
* turning anticipated failures into ``ToolError`` so the model can read them.

Everything else lives in ``tools.py`` and ``policy.py``.

Run with ``python -m mcp_tools.server``. The workspace root comes from
``MCP_TOOLS_ROOT`` (default: the current directory). On stdio, stdout carries
the protocol, so nothing here may ever print to it.
"""

from __future__ import annotations

import os
from typing import Annotated

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from . import tools as impl
from .errors import ToolFailure
from .policy import WorkspacePolicy

INSTRUCTIONS = """\
Read-only access to one workspace directory, plus a pytest runner.

- All paths are relative to the workspace root. Absolute paths and paths that
  leave the root are rejected.
- Files on the deny list (secrets such as .env, *.pem, .ssh/) cannot be read.
  Do not try to work around a `path_denied` result.
- Results are bounded. When a result says `truncated`, narrow the request
  (start_line, max_lines, max_results) instead of guessing.
"""

_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


def build_server(policy: WorkspacePolicy) -> MCPServer:
    server = MCPServer(
        name="rd-tools",
        version="0.1.0",
        instructions=INSTRUCTIONS,
        log_level="WARNING",
    )

    @server.tool(annotations=_READ_ONLY)
    def read_file(
        path: Annotated[str, Field(description="File path relative to the workspace root, e.g. 'src/app.py'.")],
        start_line: Annotated[int, Field(ge=1, description="1-based line number to start from.")] = 1,
        max_lines: Annotated[int, Field(ge=1, le=impl.MAX_LINES, description="How many lines to return at most.")] = 200,
    ) -> impl.FileChunk:
        """Return a line-numbered slice of a text file in the workspace.

        Use this before editing a file, or when you need the exact text of a
        region. Lines come back as `<number> | <text>`. If `truncated` is true,
        more lines follow: call again with `start_line` set to `end_line + 1`.
        """
        try:
            return impl.read_file(policy, path, start_line, max_lines)
        except ToolFailure as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(annotations=_READ_ONLY)
    def list_dir(
        path: Annotated[str, Field(description="Directory relative to the workspace root; '.' is the root.")] = ".",
        max_entries: Annotated[int, Field(ge=1, le=impl.MAX_ENTRIES, description="How many entries to return at most.")] = 100,
    ) -> impl.DirListing:
        """List the files and directories directly inside a workspace directory.

        Returns names, kinds and file sizes, directories first. Entries on the
        deny list are withheld and counted in `hidden`. Does not recurse.
        """
        try:
            return impl.list_dir(policy, path, max_entries)
        except ToolFailure as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(annotations=_READ_ONLY)
    def search_text(
        pattern: Annotated[str, Field(description="Python regular expression to look for.")],
        path: Annotated[str, Field(description="File or directory to search, relative to the workspace root.")] = ".",
        glob: Annotated[str, Field(description="File-name filter such as '*.py'; no path separators.")] = "*",
        max_results: Annotated[int, Field(ge=1, le=impl.MAX_RESULTS, description="How many matches to return at most.")] = 50,
    ) -> impl.SearchResults:
        """Search workspace files for lines matching a regular expression.

        Use it to find where a symbol or string occurs before reading files.
        Scans text files under `path` whose name matches `glob`. When
        `truncated` is true, narrow `pattern` or `path` rather than guessing.
        """
        try:
            return impl.search_text(policy, pattern, path, glob, max_results)
        except ToolFailure as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def run_tests(
        target: Annotated[str, Field(description="Test file or directory relative to the workspace root.")] = "tests",
        timeout_s: Annotated[int, Field(ge=1, le=impl.MAX_TIMEOUT_S, description="Give up after this many seconds.")] = 60,
    ) -> impl.TestRun:
        """Run pytest inside the workspace and return the exit code, a summary and the tail of the output.

        Exit code 0 means every test passed. Use `output_tail` to diagnose
        failures. The runner starts with a minimal environment, so it cannot
        see API keys from the server's own environment.
        """
        try:
            # A thread keeps the event loop free, so other requests and
            # notifications are still served while tests run.
            return await anyio.to_thread.run_sync(impl.run_tests, policy, target, timeout_s)
        except ToolFailure as exc:
            raise ToolError(str(exc)) from exc

    return server


def main() -> None:
    root = os.environ.get("MCP_TOOLS_ROOT") or os.getcwd()
    build_server(WorkspacePolicy.from_root(root)).run(transport="stdio")


if __name__ == "__main__":
    main()

