"""Execution of verified tool calls."""

from __future__ import annotations

import logging

from assistant.tools.registry import Registry
from assistant.types import ToolCall, ToolResult

logger = logging.getLogger(__name__)


def execute(call: ToolCall, registry: Registry) -> ToolResult:
    """Run a call that has passed the verifier. An exception becomes an ok=False result."""
    try:
        _, tool = registry.get(call.tool)
        result = tool(**call.args)
        if not isinstance(result, ToolResult):
            raise TypeError(f"the tool returned {type(result).__name__}, not a ToolResult")
    except Exception as exc:  # A tool must not be able to end the request.
        # str(exc) can include a real path.
        logger.warning("the tool %s failed: %s", call.tool, type(exc).__name__)
        logger.debug("tool failure", exc_info=True)
        return ToolResult(ok=False, output=f"The tool failed ({type(exc).__name__}).")
    return result
