"""Registry of available tool specs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from assistant.config import Config
from assistant.context.content_search import ContentIndex
from assistant.tools.builtin import builtin_tools
from assistant.types import ToolResult, ToolSpec

ToolFunc = Callable[..., ToolResult]


class Registry:
    """Tools by name, in registration order."""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, ToolFunc]] = {}

    def register(self, spec: ToolSpec, func: ToolFunc) -> None:
        """Add a tool. Raises ValueError if the name is already taken."""
        if spec.name in self._tools:
            raise ValueError(f"tool already registered: {spec.name}")
        self._tools[spec.name] = (spec, func)

    def get(self, name: str) -> tuple[ToolSpec, ToolFunc]:
        """Return the spec and function for `name`. Raises KeyError if it is unknown."""
        return self._tools[name]

    def all(self) -> list[ToolSpec]:
        """Return all specs in registration order."""
        return [spec for spec, _ in self._tools.values()]

    def validate_args(self, name: str, args: Any) -> list[str]:
        """Check `args` against the tool's schema. Returns error messages, empty when valid."""
        spec, _ = self.get(name)
        return [_describe(error) for error in Draft202012Validator(spec.parameters).iter_errors(args)]


def build_registry(config: Config, content: ContentIndex | None = None) -> Registry:
    """Create a registry with the four built-in tools. `content` is for find_files."""
    registry = Registry()
    for spec, func in builtin_tools(config, content):
        registry.register(spec, func)
    return registry


def _describe(error: ValidationError) -> str:
    # A type error does not name the argument by itself.
    argument = ".".join(str(part) for part in error.absolute_path)
    return f"{argument}: {error.message}" if argument else error.message
