"""Checks on proposed tool calls before execution. Anything that is not clearly allowed is blocked."""

from __future__ import annotations

import logging
import os
from collections.abc import Collection
from pathlib import PurePath

from assistant.config import Config
from assistant.paths import ensure_inside_roots, is_hidden
from assistant.tools.registry import Registry
from assistant.types import ToolCall

UNKNOWN_TOOL = "There is no such tool."
NOT_SHOWN = "That tool was not offered in this step."
HIGH_RISK = "That tool is not allowed."
BAD_ARGS = "The arguments do not fit the tool."
OUTSIDE = "That file or folder is outside the allowed folders."
HIDDEN = "That file or folder is hidden, so it cannot be used."
MISSING = "That file or folder does not exist."
CHECK_FAILED = "The call could not be checked, so it was blocked."

logger = logging.getLogger(__name__)


def verify(
    call: ToolCall, registry: Registry, config: Config, shown_tools: Collection[str]
) -> tuple[bool, str]:
    """Return whether `call` may run, and the reason if not.

    `call` has real paths in its path arguments, as Path or text. `shown_tools` has the names of the
    tools the model could choose from in this step. The reason contains no real path.
    """
    try:
        reason = _problem(call, registry, config, shown_tools)
    except Exception as exc:  # Whatever went wrong, the call was not verified.
        logger.warning("the verifier failed, so the call was blocked: %s", type(exc).__name__)
        logger.debug("verifier failure", exc_info=True)
        reason = CHECK_FAILED
    return not reason, reason


def _problem(
    call: ToolCall, registry: Registry, config: Config, shown_tools: Collection[str]
) -> str:
    """Return why the call is blocked, or "" if it passes every check."""
    if call.tool not in {spec.name for spec in registry.all()}:
        return UNKNOWN_TOOL
    if call.tool not in shown_tools:
        return NOT_SHOWN
    spec, _ = registry.get(call.tool)
    if spec.risk != "low":
        return HIGH_RISK
    as_json = {
        key: str(value) if isinstance(value, PurePath) else value
        for key, value in call.args.items()
    }
    problems = registry.validate_args(call.tool, as_json)
    if problems:
        # A message can repeat an argument, and every real path has a "/".
        return " ".join([BAD_ARGS, *(f"{p}." for p in problems if "/" not in p)])
    paths = (as_json[name] for name in spec.path_args if as_json.get(name) is not None)
    return next(filter(None, (_path_problem(path, config) for path in paths)), "")


def _path_problem(path: str, config: Config) -> str:
    try:
        ensure_inside_roots(path, config.roots)
    except PermissionError:
        return OUTSIDE
    if is_hidden(path, config.roots):
        return HIDDEN
    return "" if os.path.exists(path) else MISSING
