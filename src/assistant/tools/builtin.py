"""Built-in file tools: list_files, find_files, read_file, open_file.

Tools take real paths and return a ToolResult. A path outside the roots raises PermissionError;
every other failure is returned as ok=False. Error messages never mention a path, so
ToolResult.paths stays complete.
"""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

from assistant.config import Config
from assistant.paths import ensure_inside_roots, is_hidden
from assistant.types import ToolResult, ToolSpec

logger = logging.getLogger(__name__)

MAX_LISTED = 30
MAX_FOUND = 10
DEFAULT_READ_CHARS = 2000
MAX_READ_CHARS = 4000
BINARY_CHECK_BYTES = 1024
MAX_UTF8_BYTES_PER_CHAR = 4

LIST_FILES = ToolSpec(
    name="list_files",
    description="List the files and folders directly inside a folder.",
    examples=(
        "what's in my downloads folder",
        "show me everything inside the project directory",
        "list the contents of Pictures",
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "The folder to list."},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    risk="low",
    path_args=("path",),
)

FIND_FILES = ToolSpec(
    name="find_files",
    description="Search for files by words in their name or folder name.",
    examples=(
        "find my notes file",
        "where did I save the tax report",
        "search the work folder for budget spreadsheets",
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Words that must all appear in the file name or its folder names.",
            },
            "folder": {
                "type": "string",
                "description": "The folder to search in; leave out to search everywhere.",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    risk="low",
    path_args=("folder",),
)

READ_FILE = ToolSpec(
    name="read_file",
    description="Read the text inside a file.",
    examples=(
        "what does my todo list say",
        "read the meeting notes to me",
        "show the contents of config.yaml",
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "The text file to read."},
            "max_chars": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_READ_CHARS,
                "description": "Maximum number of characters to read, 2000 if left out.",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    risk="low",
    path_args=("path",),
)

OPEN_FILE = ToolSpec(
    name="open_file",
    description="Open a file on screen in its default application.",
    examples=(
        "open my resume",
        "launch the holiday video",
        "pull up the budget spreadsheet in its app",
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "The file to open."},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    risk="low",
    path_args=("path",),
)


def list_files(config: Config, path: str | Path) -> ToolResult:
    """List the direct children of a folder, folders first."""
    folder = ensure_inside_roots(path, config.roots)
    if error := _folder_error(folder):
        return error
    try:
        children = [child for child in folder.iterdir() if _is_listable(child, config)]
    except OSError as exc:
        return _failure("Could not list the folder", exc)
    children.sort(key=lambda child: (not os.path.isdir(child), child.name))
    return _path_result(children, MAX_LISTED, "No visible files.")


def find_files(config: Config, query: str, folder: str | Path | None = None) -> ToolResult:
    """Find files whose name or parent folder names contain every word of the query."""
    starts = config.roots
    if folder is not None:
        start = ensure_inside_roots(folder, config.roots)
        if error := _folder_error(start):
            return error
        starts = (start,)
    words = query.casefold().split()
    # A blank query would match every file, because all() of nothing is true.
    matches = _search(config, starts, words) if words else iter(())
    # One more than the cap is enough to know that the result is truncated.
    return _path_result(list(islice(matches, MAX_FOUND + 1)), MAX_FOUND, "No matching files.")


def read_file(config: Config, path: str | Path, max_chars: int = DEFAULT_READ_CHARS) -> ToolResult:
    """Read up to `max_chars` characters of a UTF-8 text file."""
    file = ensure_inside_roots(path, config.roots)
    if not os.path.exists(file):
        return ToolResult(ok=False, output="File not found.")
    if os.path.isdir(file):
        return ToolResult(ok=False, output="This is a folder, not a file.")
    if not os.path.isfile(file):  # reading a named pipe would block forever
        return ToolResult(ok=False, output="Not a regular file.")
    max_chars = int(max_chars)  # JSON Schema accepts 100.0 as an integer
    # Enough bytes for one character more than asked, which tells whether the text was cut.
    byte_limit = max(BINARY_CHECK_BYTES, MAX_UTF8_BYTES_PER_CHAR * (max_chars + 1))
    try:
        with file.open("rb") as stream:
            data = stream.read(byte_limit)
    except OSError as exc:
        return _failure("Could not read the file", exc)
    if b"\0" in data[:BINARY_CHECK_BYTES]:
        return ToolResult(ok=False, output="Not a text file.")
    text = data.decode("utf-8", errors="replace")
    return ToolResult(ok=True, output=text[:max_chars], truncated=len(text) > max_chars)


def open_file(config: Config, path: str | Path) -> ToolResult:
    """Open a file with xdg-open, or only say so unless `config.allow_open` is set."""
    file = ensure_inside_roots(path, config.roots)
    if not os.path.exists(file):
        return ToolResult(ok=False, output="File not found.")
    if not config.allow_open:
        return ToolResult(ok=True, output=f"would open: {file}", paths=(file,))
    try:
        subprocess.Popen(
            ["xdg-open", str(file)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        return _failure("Could not start xdg-open", exc)
    return ToolResult(ok=True, output=f"opening: {file}", paths=(file,))


def _search(config: Config, starts: tuple[Path, ...], words: list[str]) -> Iterator[Path]:
    seen: set[Path] = set()  # roots may be nested
    for start in starts:
        for current, folder_names, file_names in os.walk(start, onerror=_log_walk_error):
            folder = Path(current)
            # Editing the list in place stops os.walk from entering the removed folders.
            folder_names[:] = sorted(n for n in folder_names if _is_listable(folder / n, config))
            for name in sorted(file_names):
                file = folder / name
                if file in seen or not _matches(file, words, config):
                    continue
                if _is_listable(file, config):
                    seen.add(file)
                    yield file


def _matches(file: Path, words: list[str], config: Config) -> bool:
    root = max((r for r in config.roots if file.is_relative_to(r)), key=lambda r: len(r.parts))
    parts = [part.casefold() for part in file.relative_to(root).parts]
    return all(any(word in part for part in parts) for word in words)


def _is_listable(path: Path, config: Config) -> bool:
    try:
        return not is_hidden(path, config.roots)
    except PermissionError:  # resolves outside the roots
        return False


def _log_walk_error(exc: OSError) -> None:
    logger.warning("skipped a folder during search: %s", exc)


def _folder_error(folder: Path) -> ToolResult | None:
    if not os.path.exists(folder):
        return ToolResult(ok=False, output="Folder not found.")
    if not os.path.isdir(folder):
        return ToolResult(ok=False, output="This is a file, not a folder.")
    return None


def _failure(message: str, exc: OSError) -> ToolResult:
    # str(exc) would include the path.
    return ToolResult(ok=False, output=f"{message}: {exc.strerror or type(exc).__name__}.")


def _path_result(paths: list[Path], limit: int, empty_message: str) -> ToolResult:
    shown = tuple(paths[:limit])
    return ToolResult(
        ok=True,
        output="\n".join(map(str, shown)) or empty_message,
        truncated=len(paths) > limit,
        paths=shown,
    )
