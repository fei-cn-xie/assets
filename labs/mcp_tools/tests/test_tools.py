"""Unit tests for the plain tool functions: fast, deterministic, no protocol."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import write_test

from mcp_tools import tools
from mcp_tools.errors import ToolFailure
from mcp_tools.policy import WorkspacePolicy


def failure_code(excinfo: pytest.ExceptionInfo[ToolFailure]) -> str:
    return excinfo.value.code


# -- read_file ----------------------------------------------------------------


def test_read_file_returns_numbered_lines(policy: WorkspacePolicy) -> None:
    chunk = tools.read_file(policy, "src/app.py", max_lines=2)
    assert chunk.path == "src/app.py"
    assert (chunk.start_line, chunk.end_line, chunk.total_lines) == (1, 2, 6)
    assert chunk.truncated is True
    assert chunk.content.startswith("1 | def add(a, b):\n2 |     return a + b")
    assert "call read_file with start_line=3" in chunk.content


def test_read_file_slice_from_the_middle(policy: WorkspacePolicy) -> None:
    chunk = tools.read_file(policy, "src/app.py", start_line=5, max_lines=10)
    assert (chunk.start_line, chunk.end_line) == (5, 6)
    assert chunk.truncated is False
    assert "5 | def broken():" in chunk.content


def test_read_file_past_the_end_explains_itself(policy: WorkspacePolicy) -> None:
    chunk = tools.read_file(policy, "src/app.py", start_line=99)
    assert chunk.content.startswith("(no lines returned")


def test_read_file_last_page_is_not_truncated(policy: WorkspacePolicy) -> None:
    chunk = tools.read_file(policy, "big.txt", start_line=1990, max_lines=20)
    assert (chunk.end_line, chunk.total_lines, chunk.truncated) == (2000, 2000, False)


@pytest.mark.parametrize(
    ("path", "code"),
    [
        ("missing.py", "not_found"),
        ("src", "not_a_file"),
        (".env", "path_denied"),
        ("src/../.env", "path_denied"),
        ("../outside.txt", "path_outside_root"),
        ("src/../../outside.txt", "path_outside_root"),
        ("/etc/passwd", "path_outside_root"),
        ("C:/Windows/win.ini", "path_outside_root"),
        ("", "invalid_argument"),
        (" src/app.py", "invalid_argument"),
    ],
)
def test_read_file_rejects_bad_paths(policy: WorkspacePolicy, path: str, code: str) -> None:
    with pytest.raises(ToolFailure) as excinfo:
        tools.read_file(policy, path)
    assert failure_code(excinfo) == code


def test_read_file_rejects_binary(policy: WorkspacePolicy) -> None:
    with pytest.raises(ToolFailure) as excinfo:
        tools.read_file(policy, "blob.bin")
    assert failure_code(excinfo) == "binary_file"


def test_read_file_enforces_size_limit(workspace: Path) -> None:
    policy = WorkspacePolicy.from_root(workspace, max_file_bytes=10)
    with pytest.raises(ToolFailure) as excinfo:
        tools.read_file(policy, "src/app.py")
    assert failure_code(excinfo) == "file_too_large"
    assert "search_text" in excinfo.value.message


@pytest.mark.parametrize(("kwargs", "code"), [({"start_line": 0}, "invalid_argument"), ({"max_lines": 501}, "invalid_argument")])
def test_read_file_validates_ranges(policy: WorkspacePolicy, kwargs: dict[str, int], code: str) -> None:
    with pytest.raises(ToolFailure) as excinfo:
        tools.read_file(policy, "src/app.py", **kwargs)
    assert failure_code(excinfo) == code


def test_symlink_out_of_the_root_is_rejected(policy: WorkspacePolicy, outside_file: Path) -> None:
    try:
        (policy.root / "escape.txt").symlink_to(outside_file)
    except OSError:
        pytest.skip("creating symlinks is not allowed on this machine")
    with pytest.raises(ToolFailure) as excinfo:
        tools.read_file(policy, "escape.txt")
    assert failure_code(excinfo) == "path_outside_root"


# -- list_dir -----------------------------------------------------------------


def test_list_dir_hides_denied_entries(policy: WorkspacePolicy) -> None:
    listing = tools.list_dir(policy)
    assert listing.path == "."
    # Directories first, then files by case-insensitive name.
    assert [entry.name for entry in listing.entries] == ["src", "big.txt", "blob.bin", "README.md"]
    assert listing.entries[0].kind == "dir" and listing.entries[0].size is None
    assert listing.hidden == 1
    assert listing.truncated is False


def test_list_dir_truncates(policy: WorkspacePolicy) -> None:
    listing = tools.list_dir(policy, max_entries=2)
    assert len(listing.entries) == 2
    assert listing.truncated is True


def test_list_dir_rejects_a_file(policy: WorkspacePolicy) -> None:
    with pytest.raises(ToolFailure) as excinfo:
        tools.list_dir(policy, "README.md")
    assert failure_code(excinfo) == "not_a_directory"


# -- search_text --------------------------------------------------------------


def test_search_finds_matches_and_skips_secrets(policy: WorkspacePolicy) -> None:
    results = tools.search_text(policy, "def ")
    assert [(m.path, m.line) for m in results.matches] == [("src/app.py", 1), ("src/app.py", 5)]
    assert results.files_scanned == 3  # README.md, big.txt, src/app.py
    assert all("sk-secret" not in m.text for m in results.matches)


def test_search_glob_filters_by_name(policy: WorkspacePolicy) -> None:
    results = tools.search_text(policy, "line 1", glob="*.txt")
    assert {m.path for m in results.matches} == {"big.txt"}


def test_search_respects_max_results(policy: WorkspacePolicy) -> None:
    results = tools.search_text(policy, "line 1[0-9]{3}", max_results=5)
    assert len(results.matches) == 5
    assert results.truncated is True


def test_search_rejects_invalid_regex(policy: WorkspacePolicy) -> None:
    with pytest.raises(ToolFailure) as excinfo:
        tools.search_text(policy, "[unclosed")
    assert failure_code(excinfo) == "invalid_pattern"


def test_search_rejects_glob_with_separator(policy: WorkspacePolicy) -> None:
    with pytest.raises(ToolFailure) as excinfo:
        tools.search_text(policy, "def", glob="src/*.py")
    assert failure_code(excinfo) == "invalid_argument"


# -- run_tests ----------------------------------------------------------------


def test_run_tests_reports_success(policy: WorkspacePolicy, workspace: Path) -> None:
    write_test(workspace, "test_ok.py", "def test_ok():\n    assert True\n")
    run = tools.run_tests(policy)
    assert run.exit_code == 0
    assert run.timed_out is False
    assert "passed" in run.summary


def test_run_tests_reports_failure(policy: WorkspacePolicy, workspace: Path) -> None:
    write_test(workspace, "test_bad.py", "def test_bad():\n    assert 1 == 2\n")
    run = tools.run_tests(policy)
    assert run.exit_code == 1
    assert "failed" in run.summary
    assert "test_bad" in run.output_tail


def test_run_tests_does_not_leak_the_parent_environment(
    policy: WorkspacePolicy, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MCP_LAB_FAKE_SECRET", "leak")
    write_test(
        workspace,
        "test_env.py",
        "import os\n\n\ndef test_no_secret():\n    assert os.environ.get('MCP_LAB_FAKE_SECRET') is None\n",
    )
    run = tools.run_tests(policy, "tests/test_env.py")
    assert run.exit_code == 0, run.output_tail


def test_run_tests_times_out(policy: WorkspacePolicy, workspace: Path) -> None:
    write_test(workspace, "test_slow.py", "import time\n\n\ndef test_slow():\n    time.sleep(5)\n")
    run = tools.run_tests(policy, "tests/test_slow.py", timeout_s=1)
    assert run.timed_out is True
    assert run.exit_code == -1


def test_run_tests_rejects_missing_target(policy: WorkspacePolicy) -> None:
    with pytest.raises(ToolFailure) as excinfo:
        tools.run_tests(policy, "nope")
    assert failure_code(excinfo) == "not_found"
