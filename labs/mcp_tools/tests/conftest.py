from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from mcp_tools.policy import WorkspacePolicy

APP_SOURCE = """\
def add(a, b):
    return a + b


def broken():
    raise ValueError("boom")
"""

_BASE = Path(__file__).parent / ".workspaces"


@pytest.fixture
def sandbox_root() -> Iterator[Path]:
    """A private scratch directory inside the project, removed afterwards.

    Deliberately not pytest's ``tmp_path``: that fixture creates its
    directories with mode 0o700, which the DSH sandbox cannot list, and it
    scatters scratch files across the system temp directory.
    """
    _BASE.mkdir(exist_ok=True)
    run = _BASE / f"run-{uuid.uuid4().hex[:12]}"
    (run / "workspace").mkdir(parents=True)
    (run / "outside").mkdir()
    try:
        yield run
    finally:
        shutil.rmtree(run, ignore_errors=True)


@pytest.fixture
def workspace(sandbox_root: Path) -> Path:
    root = sandbox_root / "workspace"
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text(APP_SOURCE, encoding="utf-8")
    (root / "README.md").write_text("# demo\n", encoding="utf-8")
    (root / ".env").write_text("API_KEY=sk-secret\n", encoding="utf-8")
    (root / "big.txt").write_text("".join(f"line {i}\n" for i in range(1, 2001)), encoding="utf-8")
    (root / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    return root


@pytest.fixture
def outside_file(sandbox_root: Path) -> Path:
    """A file that exists on disk but lies outside the workspace root."""
    path = sandbox_root / "outside" / "secret.txt"
    path.write_text("top secret\n", encoding="utf-8")
    return path


@pytest.fixture
def policy(workspace: Path) -> WorkspacePolicy:
    return WorkspacePolicy.from_root(workspace)


def write_test(workspace: Path, name: str, body: str) -> None:
    """Drop a pytest file into the workspace so `run_tests` has something to run."""
    tests = workspace / "tests"
    tests.mkdir(exist_ok=True)
    (tests / name).write_text(body, encoding="utf-8")
