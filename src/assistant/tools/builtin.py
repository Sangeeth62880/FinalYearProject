"""Built-in file tools: list_files, find_files, read_file, open_file.

The tools take and return REAL paths. A path outside the roots raises PermissionError; any other
failure is an ok=False result. Failure messages contain no paths.
"""

from __future__ import annotations

import io
import logging
import os
import subprocess
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from pathlib import Path

from assistant.config import Config
from assistant.paths import ensure_inside_roots, is_hidden
from assistant.types import ToolResult, ToolSpec

LIST_LIMIT = 30
FIND_LIMIT = 10
DEFAULT_MAX_CHARS = 2000
MIN_MAX_CHARS = 1
MAX_MAX_CHARS = 4000
BINARY_CHECK_BYTES = 1024

NOT_FOUND = "No such file or folder."
NOT_A_FOLDER = "Not a folder."
NOT_A_TEXT_FILE = "Not a text file."
NOTHING_TO_LIST = "No visible files or folders."
NO_MATCH = "No matching files."
BAD_MAX_CHARS = f"max_chars must be from {MIN_MAX_CHARS} to {MAX_MAX_CHARS}."

logger = logging.getLogger(__name__)


def list_files(path: str | Path, *, config: Config) -> ToolResult:
    """List the visible direct children of a folder, folders first."""
    folder = ensure_inside_roots(path, config.roots)
    problem = _folder_problem(folder)
    if problem:
        return ToolResult(ok=False, output=problem)
    try:
        children = list(folder.iterdir())
    except OSError as exc:
        return _os_failure("Cannot list the folder", exc)
    # Broken links and special files such as pipes are neither, so they are left out.
    visible = [child for child in children if _is_visible(child, config.roots)]
    folders = sorted((c for c in visible if os.path.isdir(c)), key=_by_name)
    files = sorted((c for c in visible if os.path.isfile(c)), key=_by_name)
    return _path_list(folders + files, LIST_LIMIT, empty=NOTHING_TO_LIST)


def find_files(query: str, folder: str | Path | None = None, *, config: Config) -> ToolResult:
    """Find visible files where every query word is in the file name or a parent folder name."""
    if folder is None:
        starts = config.roots
    else:
        start = ensure_inside_roots(folder, config.roots)
        problem = _folder_problem(start)
        if problem:
            return ToolResult(ok=False, output=problem)
        starts = (start,)
    words = query.casefold().split()
    if not words:
        return ToolResult(ok=True, output=NO_MATCH)
    # A set, because one root can be inside another.
    matches = {
        file
        for start in starts
        for file in _walk_files(start, config.roots)
        if _matches(file, words, config.roots) and _is_visible(file, config.roots)
    }
    found = sorted((file for file in matches if os.path.isfile(file)), key=_by_name)
    return _path_list(found, FIND_LIMIT, empty=NO_MATCH)


def read_file(
    path: str | Path, max_chars: int = DEFAULT_MAX_CHARS, *, config: Config
) -> ToolResult:
    """Read the first `max_chars` characters of a text file."""
    file = ensure_inside_roots(path, config.roots)
    # Checked here as well as in the schema: a negative size would read the whole file.
    if not MIN_MAX_CHARS <= max_chars <= MAX_MAX_CHARS:
        return ToolResult(ok=False, output=BAD_MAX_CHARS)
    if not os.path.exists(file):
        return ToolResult(ok=False, output=NOT_FOUND)
    # Also refuses folders and special files; opening a pipe would block forever.
    if not os.path.isfile(file):
        return ToolResult(ok=False, output="Not a regular file.")
    limit = int(max_chars)  # JSON Schema accepts 5.0 as an integer.
    try:
        text = _read_text(file, limit + 1)
    except OSError as exc:
        return _os_failure("Cannot read the file", exc)
    if text is None:
        return ToolResult(ok=False, output=NOT_A_TEXT_FILE)
    return ToolResult(ok=True, output=text[:limit], truncated=len(text) > limit)


def open_file(path: str | Path, *, config: Config) -> ToolResult:
    """Open a file or folder in its default application, or only say so in dry-run mode."""
    target = ensure_inside_roots(path, config.roots)
    if not (os.path.isfile(target) or os.path.isdir(target)):
        return ToolResult(ok=False, output=NOT_FOUND)
    if config.allow_open is not True:
        return ToolResult(ok=True, output=f"would open: {target}", paths=(target,))
    try:
        subprocess.Popen(
            ["xdg-open", str(target)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        return _os_failure("Cannot start xdg-open", exc)
    return ToolResult(ok=True, output=f"opening: {target}", paths=(target,))


def builtin_tools(config: Config) -> list[tuple[ToolSpec, Callable[..., ToolResult]]]:
    """Return each built-in spec with its function bound to `config`."""
    return [
        (LIST_FILES, partial(list_files, config=config)),
        (FIND_FILES, partial(find_files, config=config)),
        (READ_FILE, partial(read_file, config=config)),
        (OPEN_FILE, partial(open_file, config=config)),
    ]


def _folder_problem(folder: Path) -> str | None:
    if not os.path.exists(folder):
        return NOT_FOUND
    return None if os.path.isdir(folder) else NOT_A_FOLDER


def _os_failure(what: str, exc: OSError) -> ToolResult:
    # str(exc) would include the path.
    logger.warning("%s: %s", what, exc)
    return ToolResult(ok=False, output=f"{what}: {exc.strerror or type(exc).__name__}.")


def _by_name(path: Path) -> tuple[str, str]:
    return path.name, str(path)


def _path_list(paths: list[Path], limit: int, empty: str) -> ToolResult:
    if not paths:
        return ToolResult(ok=True, output=empty)
    shown = tuple(paths[:limit])
    return ToolResult(
        ok=True,
        output="\n".join(str(path) for path in shown),
        truncated=len(paths) > limit,
        paths=shown,
    )


def _is_visible(path: Path, roots: Iterable[Path]) -> bool:
    try:
        return not is_hidden(path, roots)
    except PermissionError as exc:
        logger.debug("skipped: %s", exc)
        return False


def _walk_files(start: Path, roots: tuple[Path, ...]) -> Iterator[Path]:
    """Yield the files below `start`, without entering hidden folders or following folder links."""
    for current, folder_names, file_names in os.walk(start, onerror=_log_walk_error):
        folder = Path(current)
        folder_names[:] = [name for name in folder_names if _is_visible(folder / name, roots)]
        yield from (folder / name for name in file_names)


def _log_walk_error(exc: OSError) -> None:
    logger.warning("cannot search a folder: %s", exc)


def _matches(file: Path, words: list[str], roots: tuple[Path, ...]) -> bool:
    # With nested roots the outermost one applies, so no parent folder name is missed.
    root = min((r for r in roots if file.is_relative_to(r)), key=lambda r: len(r.parts))
    names = [part.casefold() for part in file.relative_to(root).parts]
    return all(any(word in name for name in names) for word in words)


def _read_text(file: Path, max_chars: int) -> str | None:
    """Return at most `max_chars` characters, or None if the file looks binary."""
    with file.open("rb") as raw:
        if b"\0" in raw.read(BINARY_CHECK_BYTES):
            return None
        raw.seek(0)
        # newline="" keeps the line endings as they are in the file.
        with io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="") as text:
            return text.read(max_chars)


def _parameters(properties: dict[str, dict], required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


LIST_FILES = ToolSpec(
    name="list_files",
    description="List the files and folders directly inside one folder.",
    examples=(
        "what's in my downloads folder?",
        "list everything in Documents",
        "show me the contents of the project directory",
    ),
    parameters=_parameters(
        {"path": {"type": "string", "description": "The folder to list."}}, required=["path"]
    ),
    risk="low",
    path_args=("path",),
)

FIND_FILES = ToolSpec(
    name="find_files",
    description="Find files by words in the file name or its parent folder names.",
    examples=(
        "find my notes file",
        "where did I put the 2023 tax return?",
        "search the photos folder for beach pictures",
    ),
    parameters=_parameters(
        {
            "query": {"type": "string", "description": "Words that must all match."},
            "folder": {
                "type": "string",
                "description": "Search only below this folder; leave out to search everywhere.",
            },
        },
        required=["query"],
    ),
    risk="low",
    path_args=("folder",),
)

READ_FILE = ToolSpec(
    name="read_file",
    description="Read the text at the start of one file.",
    examples=(
        "what does my todo list say?",
        "read the meeting notes to me",
        "summarize the project readme",
    ),
    parameters=_parameters(
        {
            "path": {"type": "string", "description": "The text file to read."},
            "max_chars": {
                "type": "integer",
                "minimum": MIN_MAX_CHARS,
                "maximum": MAX_MAX_CHARS,
                "default": DEFAULT_MAX_CHARS,
                "description": "The most characters to return.",
            },
        },
        required=["path"],
    ),
    risk="low",
    path_args=("path",),
)

OPEN_FILE = ToolSpec(
    name="open_file",
    description="Open one file on the user's screen in its default application.",
    examples=(
        "open my resume",
        "launch the budget spreadsheet",
        "pull up the holiday photo so I can see it",
    ),
    parameters=_parameters(
        {"path": {"type": "string", "description": "The file to open."}}, required=["path"]
    ),
    risk="low",
    path_args=("path",),
)
