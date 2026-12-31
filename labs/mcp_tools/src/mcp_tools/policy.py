"""Workspace policy: every path an agent sends is untrusted input.

Tools never resolve or open paths themselves. They ask the policy, so the
security rules live in one place and can be tested once for every tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .errors import ToolFailure

# Content that must never reach the model. Patterns match the POSIX-style path
# relative to the workspace root, so one list works on every platform.
DENIED_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "**/.env",
    "**/.env.*",
    "**/*.pem",
    "**/*.key",
    "**/id_rsa",
    "**/id_ed25519",
    "**/.ssh/**",
    "**/.aws/**",
    "**/.gnupg/**",
    "**/.netrc",
    "**/.git/config",
    "**/credentials*.json",
)

DEFAULT_MAX_FILE_BYTES = 1_000_000

_REGEX_CACHE: dict[str, re.Pattern[str]] = {}


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a path glob to a regex: ``**/`` spans directories, ``*`` does not."""
    cached = _REGEX_CACHE.get(pattern)
    if cached is not None:
        return cached
    parts: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            parts.append(".*")
            index += 2
        elif pattern[index] == "*":
            parts.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            parts.append("[^/]")
            index += 1
        else:
            parts.append(re.escape(pattern[index]))
            index += 1
    compiled = re.compile("^" + "".join(parts) + "$")
    _REGEX_CACHE[pattern] = compiled
    return compiled


@dataclass(frozen=True)
class WorkspacePolicy:
    """Decides which files inside one workspace root a tool may read or run."""

    root: Path
    denied_globs: tuple[str, ...] = DENIED_GLOBS
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES

    @classmethod
    def from_root(
        cls,
        root: str | Path,
        *,
        denied_globs: tuple[str, ...] = DENIED_GLOBS,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> "WorkspacePolicy":
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError(f"workspace root is not a directory: {resolved}")
        return cls(root=resolved, denied_globs=denied_globs, max_file_bytes=max_file_bytes)

    # -- containment -------------------------------------------------------

    def inside_root(self, target: Path) -> bool:
        """True when `target` is the root itself or lies below it."""
        return target == self.root or self.root in target.parents

    def relative(self, target: Path) -> str:
        """POSIX-style path relative to the root, for output to the model."""
        if not self.inside_root(target):
            raise ToolFailure("path_outside_root", "path resolves outside the workspace root")
        return "." if target == self.root else target.relative_to(self.root).as_posix()

    def is_denied(self, target: Path) -> bool:
        """True for anything a tool must not touch, including paths outside the root."""
        if not self.inside_root(target):
            return True
        rel = self.relative(target)
        if rel == ".":
            return False
        return any(_glob_to_regex(pattern).match(rel) for pattern in self.denied_globs)

    def resolve(self, raw: str) -> Path:
        """Map an agent-supplied path to a real path inside the root.

        Rejects absolute paths, ``..`` escapes, symlinks that leave the root,
        and anything on the deny list.
        """
        if not isinstance(raw, str) or not raw or raw != raw.strip() or "\x00" in raw:
            raise ToolFailure(
                "invalid_argument",
                "path must be a non-empty string without NUL bytes or surrounding spaces",
            )
        normalised = raw.replace("\\", "/")
        candidate = PurePosixPath(normalised)
        if candidate.is_absolute() or re.match(r"^[A-Za-z]:", normalised):
            raise ToolFailure(
                "path_outside_root",
                "absolute paths are not accepted; use a path relative to the workspace root",
            )
        target = (self.root / Path(*candidate.parts)).resolve()
        if not self.inside_root(target):
            raise ToolFailure(
                "path_outside_root",
                f"'{normalised}' resolves outside the workspace root; use a path that stays inside it",
            )
        if self.is_denied(target):
            raise ToolFailure(
                "path_denied",
                f"'{self.relative(target)}' is on the deny list and cannot be accessed",
            )
        return target

    # -- preconditions -----------------------------------------------------

    def check_readable_file(self, target: Path) -> int:
        """Return the file size, or raise the failure the tool should report."""
        rel = self.relative(target)
        if not target.exists():
            raise ToolFailure("not_found", f"'{rel}' does not exist")
        if not target.is_file():
            raise ToolFailure("not_a_file", f"'{rel}' is not a file; use list_dir for directories")
        size = target.stat().st_size
        if size > self.max_file_bytes:
            raise ToolFailure(
                "file_too_large",
                f"'{rel}' is {size} bytes, over the {self.max_file_bytes}-byte limit; "
                "use search_text to locate the lines you need",
            )
        return size

    def check_directory(self, target: Path) -> None:
        rel = self.relative(target)
        if not target.exists():
            raise ToolFailure("not_found", f"'{rel}' does not exist")
        if not target.is_dir():
            raise ToolFailure("not_a_directory", f"'{rel}' is not a directory; use read_file for files")

