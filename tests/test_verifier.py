from pathlib import Path

import pytest

from assistant import verifier
from assistant.config import Config
from assistant.tools.registry import build_registry
from assistant.types import ToolCall, ToolResult, ToolSpec
from assistant.verifier import verify

TOOLS = ("list_files", "find_files", "read_file", "open_file")


@pytest.fixture
def root(tmp_path):
    root = tmp_path.resolve() / "home"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "a.txt").write_text("a")
    (root / ".secret").write_text("s")
    (root / ".hidden").mkdir()
    (root / ".hidden" / "b.txt").write_text("b")
    (tmp_path / "outside.txt").write_text("o")
    return root


@pytest.fixture
def config(root):
    return Config.from_env({"ASSISTANT_ROOTS": str(root)})


@pytest.fixture
def check(config):
    registry = build_registry(config)

    def run(tool, args, shown=TOOLS, registry=registry):
        return verify(ToolCall(tool, args), registry, config, shown)

    run.registry = registry
    return run


@pytest.mark.parametrize("kind", [str, Path])
def test_valid_calls_are_allowed(root, check, kind):
    file = kind(root / "docs" / "a.txt")
    for tool, args in (
        ("list_files", {"path": kind(root)}),
        ("find_files", {"query": "a"}),
        ("find_files", {"query": "/etc/passwd", "folder": kind(root / "docs")}),
        ("read_file", {"path": file, "max_chars": 10}),
        ("open_file", {"path": file}),
    ):
        assert check(tool, args) == (True, "")


def blocked(result, tmp_path):
    ok, reason = result
    assert ok is False
    assert reason and str(tmp_path) not in reason and "/" not in reason
    return reason


def test_unknown_and_not_shown_tools_are_blocked(root, check, tmp_path):
    args = {"path": root / "docs" / "a.txt"}
    assert blocked(check("delete_file", args, shown=("delete_file",)), tmp_path) == verifier.UNKNOWN_TOOL
    assert blocked(check("open_file", args, shown=("read_file",)), tmp_path) == verifier.NOT_SHOWN


@pytest.mark.parametrize("risk", ["high", "HIGH", "medium", None])
def test_only_low_risk_is_allowed(check, tmp_path, risk):
    spec = ToolSpec("wipe", "d", (), {"type": "object"}, risk, ())
    check.registry.register(spec, lambda: ToolResult(True, ""))
    assert blocked(check("wipe", {}, shown=("wipe",)), tmp_path) == verifier.HIGH_RISK


@pytest.mark.parametrize(("tool", "args", "part"), [
    ("read_file", {}, "'path' is a required property"),
    ("read_file", {"path": None}, "path: None is not of type 'string'"),
    ("read_file", {"path": "ROOT/docs/a.txt", "max_chars": 5000}, "maximum of 4000"),
    ("find_files", {"query": ["ROOT/docs"]}, verifier.BAD_ARGS),
    ("find_files", {"query": "a", "ROOT/docs": 1}, verifier.BAD_ARGS),
    ("list_files", {"path": ["ROOT"]}, verifier.BAD_ARGS),
])
def test_invalid_arguments_are_blocked(root, check, tmp_path, tool, args, part):
    def real(value):
        if isinstance(value, list):
            return [real(item) for item in value]
        return value.replace("ROOT", str(root)) if isinstance(value, str) else value

    args = {real(key): real(value) for key, value in args.items()}
    assert part in blocked(check(tool, args), tmp_path)


@pytest.mark.parametrize("name", [
    "../outside.txt", "docs/../../outside.txt", "link.txt", "/etc/passwd", "~/x",
])
def test_paths_outside_the_roots_are_blocked(root, check, tmp_path, name):
    (root / "link.txt").symlink_to(tmp_path / "outside.txt")
    for tool in ("read_file", "open_file"):
        path = name if name.startswith("~") else str(root / name)
        assert blocked(check(tool, {"path": path}), tmp_path) == verifier.OUTSIDE


@pytest.mark.parametrize("name", [".secret", ".hidden/b.txt", "visible.txt", "docs/../.secret"])
def test_hidden_files_are_blocked(root, check, tmp_path, name):
    (root / "visible.txt").symlink_to(root / ".secret")
    for tool in ("read_file", "open_file"):
        assert blocked(check(tool, {"path": root / name}), tmp_path) == verifier.HIDDEN


def test_a_missing_file_and_every_path_argument_are_checked(root, check, tmp_path):
    result = check("read_file", {"path": root / "docs" / "none.txt"})
    assert blocked(result, tmp_path) == verifier.MISSING
    result = check("find_files", {"query": "a", "folder": root / ".hidden"})
    assert blocked(result, tmp_path) == verifier.HIDDEN


def test_any_exception_means_blocked(root, check, config, tmp_path, monkeypatch, caplog):
    def fail(*args):
        raise RuntimeError(f"secret {root}")

    call = {"path": root / "docs" / "a.txt"}
    for name in ("is_hidden", "ensure_inside_roots"):
        with monkeypatch.context() as patch:
            patch.setattr(verifier, name, fail)
            assert blocked(check("read_file", call), tmp_path) == verifier.CHECK_FAILED
    assert blocked(check("read_file", None), tmp_path) == verifier.CHECK_FAILED
    assert blocked(check("read_file", call, registry=None), tmp_path) == verifier.CHECK_FAILED
    assert len(caplog.records) == 4
    assert str(root) not in caplog.text
