"""Registry of available tool specs."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from jsonschema import Draft202012Validator

from assistant.config import Config
from assistant.tools import builtin
from assistant.types import ToolResult, ToolSpec

ToolFunc = Callable[..., ToolResult]


class Registry:
    """Tool specs and their implementations, in registration order."""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, ToolFunc]] = {}

    def register(self, spec: ToolSpec, func: ToolFunc) -> None:
        """Add a tool. Raises ValueError if the name is already taken."""
        if spec.name in self._tools:
            raise ValueError(f"tool already registered: {spec.name}")
        self._tools[spec.name] = (spec, func)

    def get(self, name: str) -> tuple[ToolSpec, ToolFunc]:
        """Return (spec, func). Raises KeyError if the name is unknown."""
        return self._tools[name]

    def all(self) -> list[ToolSpec]:
        """Return every spec in registration order."""
        return [spec for spec, _ in self._tools.values()]

    def validate_args(self, name: str, args: dict) -> list[str]:
        """Return schema error messages, empty when `args` is valid. Unknown name: KeyError."""
        spec, _ = self.get(name)
        errors = Draft202012Validator(spec.parameters).iter_errors(args)
        return [": ".join([*map(str, error.path), error.message]) for error in errors]


def build_registry(config: Config) -> Registry:
    """Create a registry holding the built-in tools, bound to `config`."""
    registry = Registry()
    registry.register(builtin.LIST_FILES, partial(builtin.list_files, config))
    registry.register(builtin.FIND_FILES, partial(builtin.find_files, config))
    registry.register(builtin.READ_FILE, partial(builtin.read_file, config))
    registry.register(builtin.OPEN_FILE, partial(builtin.open_file, config))
    return registry
