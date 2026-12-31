"""Failures the tools anticipate.

The message of a `ToolFailure` is written for the model: it says what went
wrong and what to do instead. The server layer turns it into an MCP
`ToolError`, which the SDK returns as `is_error=True` with the message in
`content`, so the model can read it and correct itself.

Anything else is a crash: the SDK shows the model only
`Error executing tool <name>` and logs the traceback on the server.
"""

from __future__ import annotations


class ToolFailure(Exception):
    """An anticipated tool failure with a stable, machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message

