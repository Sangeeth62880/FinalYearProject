"""Configuration read from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_DATA_DIR = "~/.local/share/assistant"
DEFAULT_NUM_CTX = "4096"


class ConfigError(Exception):
    """Raised when the configuration is missing or invalid."""


@dataclass(frozen=True)
class Config:
    """Settings passed explicitly to every component that needs them."""

    model: str | None
    roots: tuple[Path, ...]
    ollama_url: str
    allow_open: bool
    data_dir: Path
    num_ctx: int

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Config:
        """Build a Config from `env`, which defaults to `os.environ`."""
        if env is None:
            env = os.environ
        return cls(
            model=env.get("ASSISTANT_MODEL") or None,
            roots=_parse_roots(env.get("ASSISTANT_ROOTS", "")),
            ollama_url=env.get("ASSISTANT_OLLAMA_URL") or DEFAULT_OLLAMA_URL,
            allow_open=env.get("ASSISTANT_ALLOW_OPEN") == "1",
            data_dir=_resolve(
                "ASSISTANT_DATA_DIR", env.get("ASSISTANT_DATA_DIR") or DEFAULT_DATA_DIR
            ),
            num_ctx=_parse_num_ctx(env.get("ASSISTANT_NUM_CTX") or DEFAULT_NUM_CTX),
        )


def _resolve(variable: str, value: str) -> Path:
    try:
        return Path(value).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConfigError(f"{variable}: cannot resolve {value!r}: {exc}") from exc


def _parse_roots(value: str) -> tuple[Path, ...]:
    # Skip empty parts: Path("") is the current directory, which nobody asked to expose.
    parts = [part for part in value.split(":") if part.strip()]
    if not parts:
        raise ConfigError("ASSISTANT_ROOTS is required: set it to one or more folders, "
                          "separated by ':'")
    roots = tuple(_resolve("ASSISTANT_ROOTS", part) for part in parts)
    for part, root in zip(parts, roots, strict=True):
        if not root.is_dir():
            raise ConfigError(f"ASSISTANT_ROOTS: {part!r} is not an existing directory")
    return roots


def _parse_num_ctx(value: str) -> int:
    try:
        num_ctx = int(value)
    except ValueError as exc:
        raise ConfigError(f"ASSISTANT_NUM_CTX must be an integer, got {value!r}") from exc
    if num_ctx <= 0:
        raise ConfigError(f"ASSISTANT_NUM_CTX must be positive, got {num_ctx}")
    return num_ctx
