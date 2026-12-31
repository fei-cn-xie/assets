"""Tool implementations with no MCP import.

Every function here is a plain Python call: deterministic, no protocol, no
network. That is what makes the security rules and the edge cases cheap to
unit-test. The MCP layer is a thin adapter on top (see ``server.py``).
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .errors import ToolFailure
from .policy import WorkspacePolicy

MAX_LINES = 500
MAX_ENTRIES = 500
MAX_RESULTS = 200
MAX_PATTERN_LENGTH = 200
MAX_MATCH_TEXT = 200
MAX_LINE_LENGTH = 5_000  # longer lines are not matched: a cheap ReDoS guard
MAX_FILES_SCANNED = 5_000
OUTPUT_TAIL_LINES = 40
MAX_TIMEOUT_S = 600


# -- result models ------------------------------------------------------------
# These are the output schemas the model sees in `structured_content`.


class FileChunk(BaseModel):
    """A line-numbered slice of a file."""

    path: str
    start_line: int
    end_line: int
    total_lines: int
    truncated: bool
    content: str


class DirEntry(BaseModel):
    name: str
    kind: Literal["file", "dir"]
    size: int | None = None


class DirListing(BaseModel):
    path: str
    entries: list[DirEntry]
    hidden: int
    truncated: bool


class SearchMatch(BaseModel):
    path: str
    line: int
    text: str


class SearchResults(BaseModel):
    pattern: str
    matches: list[SearchMatch]
    files_scanned: int
    truncated: bool


class TestRun(BaseModel):
    target: str
    exit_code: int
    timed_out: bool
    summary: str
    output_tail: str


# -- helpers ------------------------------------------------------------------


def _read_text(target: Path, rel: str) -> str:
    data = target.read_bytes()
    if b"\x00" in data[:8192]:
        raise ToolFailure("binary_file", f"'{rel}' looks binary; read_file only returns text")
    # Undecodable bytes become U+FFFD instead of failing the call.
    return data.decode("utf-8", errors="replace")


def _walk_files(policy: WorkspacePolicy, root: Path) -> list[Path]:
    """Every readable file below `root`, in a stable order."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames.sort()
        filenames.sort()
        # Prune denied directories (and symlinked directories that leave the root).
        dirnames[:] = [name for name in dirnames if not policy.is_denied((here / name).resolve())]
        for name in filenames:
            candidate = (here / name).resolve()
            if not policy.is_denied(candidate):
                found.append(candidate)
    return found


def _child_env() -> dict[str, str]:
    """A minimal environment for the test runner: no API keys, no agent config."""
    keep = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE")
    env = {name: os.environ[name] for name in keep if name in os.environ}
    # Lets the nested run import this package; a real server would not need it.
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["NO_COLOR"] = "1"
    return env


def _tail(output: str) -> str:
    lines = output.splitlines()
    if len(lines) <= OUTPUT_TAIL_LINES:
        return "\n".join(lines)
    omitted = len(lines) - OUTPUT_TAIL_LINES
    return f"... {omitted} earlier lines omitted\n" + "\n".join(lines[-OUTPUT_TAIL_LINES:])


_SUMMARY_HINT = re.compile(r"(passed|failed|error|no tests ran).* in \d+\.\d+s")


def _summary(output: str) -> str:
    for line in reversed(output.splitlines()):
        candidate = line.strip("= ").strip()
        if _SUMMARY_HINT.search(candidate):
            return candidate
    return ""


def _combine(stdout: str | None, stderr: str | None) -> str:
    return "\n".join(part for part in (stdout, stderr) if part)


# -- tools --------------------------------------------------------------------


def read_file(policy: WorkspacePolicy, path: str, start_line: int = 1, max_lines: int = 200) -> FileChunk:
    if start_line < 1:
        raise ToolFailure("invalid_argument", "start_line is 1-based; use 1 or more")
    if not 1 <= max_lines <= MAX_LINES:
        raise ToolFailure("invalid_argument", f"max_lines must be between 1 and {MAX_LINES}")
    target = policy.resolve(path)
    policy.check_readable_file(target)
    rel = policy.relative(target)
    lines = _read_text(target, rel).splitlines()
    total = len(lines)
    if start_line > total:
        note = f"(no lines returned: start_line={start_line} is past the last line, {total})"
        return FileChunk(path=rel, start_line=start_line, end_line=total, total_lines=total, truncated=False, content=note)
    end = min(start_line - 1 + max_lines, total)
    width = len(str(end))
    body = "\n".join(f"{number:>{width}} | {lines[number - 1]}" for number in range(start_line, end + 1))
    truncated = end < total
    if truncated:
        body += f"\n... {total - end} more lines; call read_file with start_line={end + 1}"
    return FileChunk(path=rel, start_line=start_line, end_line=end, total_lines=total, truncated=truncated, content=body)


def list_dir(policy: WorkspacePolicy, path: str = ".", max_entries: int = 100) -> DirListing:
    if not 1 <= max_entries <= MAX_ENTRIES:
        raise ToolFailure("invalid_argument", f"max_entries must be between 1 and {MAX_ENTRIES}")
    target = policy.resolve(path)
    policy.check_directory(target)
    entries: list[DirEntry] = []
    hidden = 0
    children = sorted(target.iterdir(), key=lambda child: (not child.is_dir(), child.name.lower()))
    for child in children:
        if policy.is_denied(child.resolve()):
            hidden += 1
            continue
        if child.is_dir():
            entries.append(DirEntry(name=child.name, kind="dir"))
        else:
            entries.append(DirEntry(name=child.name, kind="file", size=child.stat().st_size))
    return DirListing(
        path=policy.relative(target),
        entries=entries[:max_entries],
        hidden=hidden,
        truncated=len(entries) > max_entries,
    )


def search_text(
    policy: WorkspacePolicy,
    pattern: str,
    path: str = ".",
    glob: str = "*",
    max_results: int = 50,
) -> SearchResults:
    if not pattern or len(pattern) > MAX_PATTERN_LENGTH:
        raise ToolFailure("invalid_pattern", f"pattern must be 1 to {MAX_PATTERN_LENGTH} characters")
    if not 1 <= max_results <= MAX_RESULTS:
        raise ToolFailure("invalid_argument", f"max_results must be between 1 and {MAX_RESULTS}")
    if "/" in glob or "\\" in glob:
        raise ToolFailure("invalid_argument", "glob matches file names only; use path to choose a directory")
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ToolFailure("invalid_pattern", f"'{pattern}' is not a valid regular expression: {exc}") from exc
    target = policy.resolve(path)
    if not target.exists():
        raise ToolFailure("not_found", f"'{policy.relative(target)}' does not exist")
    files = [target] if target.is_file() else _walk_files(policy, target)
    matches: list[SearchMatch] = []
    scanned = 0
    truncated = False
    for file in files:
        if scanned >= MAX_FILES_SCANNED:
            truncated = True
            break
        if not fnmatch.fnmatchcase(file.name, glob):
            continue
        try:
            policy.check_readable_file(file)
            text = _read_text(file, policy.relative(file))
        except ToolFailure:
            continue  # denied, too large or binary: skipped, not an error
        scanned += 1
        for number, line in enumerate(text.splitlines(), start=1):
            if len(line) > MAX_LINE_LENGTH:
                continue
            if regex.search(line):
                matches.append(
                    SearchMatch(path=policy.relative(file), line=number, text=line.strip()[:MAX_MATCH_TEXT])
                )
                if len(matches) >= max_results:
                    truncated = True
                    break
        if truncated:
            break
    return SearchResults(pattern=pattern, matches=matches, files_scanned=scanned, truncated=truncated)


def run_tests(policy: WorkspacePolicy, target: str = "tests", timeout_s: int = 60) -> TestRun:
    if not 1 <= timeout_s <= MAX_TIMEOUT_S:
        raise ToolFailure("invalid_argument", f"timeout_s must be between 1 and {MAX_TIMEOUT_S}")
    resolved = policy.resolve(target)
    if not resolved.exists():
        raise ToolFailure("not_found", f"'{policy.relative(resolved)}' does not exist")
    rel = policy.relative(resolved)
    command = [sys.executable, "-m", "pytest", rel, "-q", "--no-header", "-p", "no:cacheprovider"]
    try:
        # stdin=DEVNULL matters: the server's own stdin carries the MCP
        # protocol, and a child that inherits it would steal that stream.
        completed = subprocess.run(
            command,
            cwd=policy.root,
            env=_child_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        output = _combine(exc.stdout, exc.stderr)
        return TestRun(
            target=rel,
            exit_code=-1,
            timed_out=True,
            summary=f"timed out after {timeout_s}s",
            output_tail=_tail(output),
        )
    except OSError as exc:
        raise ToolFailure("execution_failed", f"could not start the test runner: {exc}") from exc
    output = _combine(completed.stdout, completed.stderr)
    return TestRun(
        target=rel,
        exit_code=completed.returncode,
        timed_out=False,
        summary=_summary(output),
        output_tail=_tail(output),
    )

