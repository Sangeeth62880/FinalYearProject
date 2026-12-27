"""Shared dataclasses. The fields are a contract defined in AGENTS.md."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from assistant.context.aliases import AliasMap


@dataclass(frozen=True)
class ToolSpec:
    """Description of a tool, as shown to the model and used by the verifier."""

    name: str
    description: str
    examples: tuple[str, ...]
    parameters: dict
    risk: Literal["low", "high"]
    path_args: tuple[str, ...]


@dataclass(frozen=True)
class ToolCall:
    """A proposed tool call."""

    tool: str
    args: dict


@dataclass(frozen=True)
class ToolResult:
    """Internal tool output. Contains REAL paths, so it must never reach a prompt."""

    ok: bool
    output: str
    truncated: bool = False
    paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class Observation:
    """Aliased tool output, safe to show to the model."""

    ok: bool
    output: str
    truncated: bool = False


@dataclass(frozen=True)
class FileCandidate:
    """A file or folder that may match the request."""

    path: Path
    is_dir: bool
    score: float
    mtime: float
    snippet: str | None = None  # Untrusted text from the file, if its text matches the request.


@dataclass(frozen=True)
class FileRetrieval:
    """Ranked candidates, plus the files tied for best (empty if there is a clear winner)."""

    candidates: tuple[FileCandidate, ...]
    tied: tuple[Path, ...]


@dataclass(frozen=True)
class Memory:
    """One memory record. Paths belong in `path`, never in `text`."""

    id: str
    kind: Literal["preference", "reference", "episode"]
    key: str
    text: str
    path: Path | None
    source: str
    created_at: str
    trust: str = "untrusted"


@dataclass(frozen=True)
class Step:
    """One completed loop step. `call` keeps the labels the model used, not real paths."""

    call: ToolCall
    observation: Observation


@dataclass(frozen=True)
class Context:
    """The assembled prompt and what went into it."""

    prompt: str
    tool_names: tuple[str, ...]
    alias_map: AliasMap
    memories: tuple[Memory, ...]
    token_count: int
    dropped: tuple[str, ...]
