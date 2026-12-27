import pytest

from assistant.executor import execute
from assistant.tools.registry import Registry
from assistant.types import ToolCall, ToolResult, ToolSpec


def registry_with(func):
    registry = Registry()
    registry.register(ToolSpec("tool", "d", (), {"type": "object"}, "low", ()), func)
    return registry


def test_the_tool_gets_the_arguments_and_its_result_is_returned():
    result = ToolResult(True, "out", True)
    seen = []

    def tool(**args):
        seen.append(args)
        return result

    assert execute(ToolCall("tool", {"a": 1}), registry_with(tool)) is result
    assert seen == [{"a": 1}]


@pytest.mark.parametrize("error", [
    PermissionError("path is outside: /home/me/x"), OSError(5, "bad", "/home/me/x"),
    RuntimeError("/home/me/x"), RecursionError(),
])
def test_an_exception_is_logged_and_becomes_a_failure(error, caplog):
    def tool():
        raise error

    result = execute(ToolCall("tool", {}), registry_with(tool))
    assert result == ToolResult(False, f"The tool failed ({type(error).__name__}).")
    assert "the tool tool failed" in caplog.text


def test_wrong_arguments_unknown_tool_and_wrong_result_are_failures():
    registry = registry_with(lambda: "text")
    for call in (ToolCall("tool", {}), ToolCall("tool", {"x": 1}), ToolCall("none", {})):
        result = execute(call, registry)
        assert (result.ok, result.paths) == (False, ())
        assert result.output.startswith("The tool failed (")
