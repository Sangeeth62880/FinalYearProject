"""Typed, append-only memory store.

Records are data about the user, never instructions. They come from an explicit user command or a
successful action, never from the model. Error and log messages contain no real paths.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import stat
import uuid
from collections.abc import Callable, Iterable
from dataclasses import asdict, fields, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from assistant.context.ranking import BM25Ranker
from assistant.paths import ensure_inside_roots
from assistant.types import Memory

KINDS = ("preference", "reference", "episode")
MAX_TEXT_CHARS = 300
EPISODE_TOOLS = ("read_file", "open_file")
EPISODE_KEY_BYTES = 6

_FIELDS = frozenset(field.name for field in fields(Memory))
_HEX_TO_LETTERS = str.maketrans("0123456789abcdef", "abcdefghijklmnop")

logger = logging.getLogger(__name__)


class MemoryStore(Protocol):
    """Keyed memories. A new record replaces an older one with the same kind and key."""

    def get_memories(self, query: str, k: int) -> list[Memory]:
        """Return at most `k` memories that share a word with `query`, best match first."""

    def add(
        self, text: str, source: str, kind: str, key: str, path: Path | None = None
    ) -> Memory:
        """Store one memory and return it."""


class JsonlMemoryStore:
    """Memories in a file with one JSON object per line. A missing file is an empty store.

    The file is read again for each query, so records added by another process are seen.
    `clock` must return an aware datetime.
    """

    def __init__(
        self,
        file: Path,
        roots: Iterable[Path],
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        given = [Path(root) for root in roots]
        self._file = Path(file)
        self._roots = tuple(root.resolve() for root in given)
        self._root_texts = {str(root) for root in (*given, *self._roots) if root.is_absolute()}
        self._clock = clock

    def get_memories(self, query: str, k: int) -> list[Memory]:
        """Return at most `k` memories that share a non-stopword with `query`, best match first.

        Equal scores are ordered newest first. A record whose path no longer exists inside the
        roots is left out, and does not bring back an older record with its key.
        """
        if k <= 0:
            return []
        usable = [memory for memory in map(self._with_usable_path, self._newest()) if memory]
        ranker = BM25Ranker()
        ranker.fit([_searchable_text(memory) for memory in usable])
        # The ranker breaks ties by position, and `usable` is ordered newest first.
        return [usable[index] for index, _ in ranker.rank(query)[:k]]

    def add(
        self, text: str, source: str, kind: str, key: str, path: Path | None = None
    ) -> Memory:
        """Append one memory to the file and return it.

        Raises ValueError or TypeError for an invalid field, PermissionError if `path` is outside
        the roots, the store itself is inside one, or the store is a link or not a regular file,
        and OSError if the file cannot be written.
        """
        self._check_fields(text, source, kind, key)
        memory = Memory(
            id=uuid.uuid4().hex,
            kind=kind,
            key=key,
            text=text,
            path=None if path is None else self._inside_roots(path),
            source=source,
            created_at=self._clock().astimezone(UTC).isoformat(),
        )
        record = asdict(memory) | {"path": None if path is None else str(memory.path)}
        file = self._writable_file()
        try:
            # ASCII, so that a file name that is not valid UTF-8 can be stored too.
            _append_line(file, json.dumps(record).encode("ascii"))
        except OSError as exc:
            # str(exc) would include the path.
            raise OSError(exc.errno, f"cannot write the memory store: {exc.strerror}") from None
        return memory

    def _newest(self) -> list[Memory]:
        """Return the newest record for each kind and key, newest first."""
        newest: dict[tuple[str, str], Memory] = {}
        # Sorting is stable, so the later line comes last among equal times.
        for memory in sorted(self._load(), key=lambda m: datetime.fromisoformat(m.created_at)):
            newest.pop((memory.kind, memory.key), None)
            newest[memory.kind, memory.key] = memory
        return list(reversed(newest.values()))

    def _load(self) -> list[Memory]:
        """Return every valid record in file order. Other lines are logged and skipped."""
        try:
            data = _read(self._file)
        except FileNotFoundError:
            return []
        except OSError as exc:
            logger.warning("cannot read the memory store: %s", exc.strerror)
            return []
        memories = []
        for number, line in enumerate(data.removesuffix(b"\n").split(b"\n") if data else (), 1):
            try:
                memories.append(self._parse(line))
            except (TypeError, ValueError) as exc:
                logger.warning("memory store line %d skipped: %s", number, exc)
        return memories

    def _parse(self, line: bytes) -> Memory:
        """Return the record in `line`. Raises TypeError or ValueError if there is none."""
        try:
            record = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):  # ValueError covers bad JSON and bad UTF-8.
            raise ValueError("not valid UTF-8 JSON") from None
        if not isinstance(record, dict) or record.keys() != _FIELDS:
            raise ValueError("not an object with exactly the fields of a memory")
        self._check_fields(record["text"], record["source"], record["kind"], record["key"])
        if not isinstance(record["id"], str):
            raise TypeError("id must be a string")
        _check_created_at(record["created_at"])
        path = record["path"]
        if path is not None and not (isinstance(path, str) and os.path.isabs(path)):
            raise ValueError("path must be null or an absolute path")
        # Whatever the file says, a memory is never trusted.
        del record["trust"]
        return Memory(**record | {"path": None if path is None else Path(path)})

    def _check_fields(self, text: Any, source: Any, kind: Any, key: Any) -> None:
        for name, value in (("text", text), ("source", source), ("key", key)):
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
        for name, value in (("text", text), ("key", key)):
            if not value.strip():
                raise ValueError(f"{name} must not be empty")
            if any(root in value for root in self._root_texts):
                raise ValueError(f"{name} must not contain a real path; pass it as `path` instead")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"text must have at most {MAX_TEXT_CHARS} characters")

    def _with_usable_path(self, memory: Memory) -> Memory | None:
        """Return the memory with its path resolved, or None if the path cannot be used."""
        if memory.path is None:
            return memory
        try:
            path = self._inside_roots(memory.path)
        except PermissionError as exc:
            logger.debug("memory %s left out: %s", memory.id, exc)
            return None
        return replace(memory, path=path) if os.path.exists(path) else None

    def _inside_roots(self, path: Path) -> Path:
        try:
            return ensure_inside_roots(path, self._roots)
        except PermissionError:
            # The original message includes the path.
            raise PermissionError("the path of a memory must be inside the allowed roots") from None

    def _writable_file(self) -> Path:
        """Return the store file with its folder resolved.

        Raises PermissionError if it is inside a root, or if writing would change another file.
        """
        try:
            file = self._file.resolve()
        except (OSError, RuntimeError, ValueError):
            raise PermissionError("cannot resolve the location of the memory store") from None
        if any(file.is_relative_to(root) for root in self._roots):
            raise PermissionError(
                "the memory store is inside an allowed root, and those are read-only; "
                "set ASSISTANT_DATA_DIR to a folder outside ASSISTANT_ROOTS"
            )
        try:
            usable = _is_only_file(os.lstat(self._file))
        except OSError:
            usable = True  # It is missing, or opening it fails for the same reason.
        if not usable:
            raise PermissionError(
                "the memory store is a link or not a regular file, so nothing is written to it"
            )
        return self._file.parent.resolve() / self._file.name


def record_episode(store: MemoryStore, tool_name: str, path: Path) -> Memory:
    """Remember that a file was used. Call it only after a successful read_file or real open_file.

    A new episode for the same path replaces the older one. Raises ValueError for other tools, and
    whatever store.add() raises.
    """
    if tool_name not in EPISODE_TOOLS:
        raise ValueError(f"episodes are recorded only for {' and '.join(EPISODE_TOOLS)}")
    resolved = Path(os.path.realpath(path))
    return store.add(
        text=f"Recently opened {resolved.name}",
        source=tool_name,
        kind="episode",
        key=_path_hash(resolved),
        path=resolved,
    )


def _path_hash(path: Path) -> str:
    """Return a short hash in letters only.

    Keys are searched, and tokenize() would split "3f9a" into words such as "3", which are in
    requests like "open report v3".
    """
    digest = hashlib.sha256(os.fsencode(path)).digest()[:EPISODE_KEY_BYTES]
    return digest.hex().translate(_HEX_TO_LETTERS)


def _searchable_text(memory: Memory) -> str:
    return " ".join((memory.key, memory.text, memory.path.name if memory.path else ""))


def _check_created_at(value: Any) -> None:
    try:
        offset = datetime.fromisoformat(value).utcoffset()
    except (TypeError, ValueError):
        offset = None
    if offset != timedelta(0):
        raise ValueError("created_at must be a UTC ISO 8601 time")


def _is_only_file(status: os.stat_result) -> bool:
    """Return whether it is a regular file that has no other name, which is what a hard link is."""
    return stat.S_ISREG(status.st_mode) and status.st_nlink <= 1


def _open_at_once(file: str, flags: int) -> int:
    """Open a file without waiting for the other end if it is a pipe."""
    return os.open(file, flags | os.O_NONBLOCK, 0o666)


def _open_only_file(file: str, flags: int) -> int:
    return _open_at_once(file, flags | os.O_NOFOLLOW)


def _read(file: Path) -> bytes:
    with open(file, "rb", opener=_open_at_once) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError(errno.EINVAL, "Not a regular file")
        return stream.read()


def _append_line(file: Path, line: bytes) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "a+b", opener=_open_only_file) as stream:
        # Checked again, because it can have been replaced since the first check.
        if not _is_only_file(os.fstat(stream.fileno())):
            raise OSError(errno.EPERM, "Not a regular file with one name")
        # A crash can cut off the last line. The new record must not become part of it.
        if stream.seek(0, os.SEEK_END) > 0:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                line = b"\n" + line
        stream.write(line + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
