import importlib
import pkgutil
import runpy
from pathlib import Path

import pytest

import assistant
from assistant import cli

REPO = Path(__file__).resolve().parents[1]
MODULES = ["assistant"] + [
    m.name for m in pkgutil.walk_packages(assistant.__path__, prefix="assistant.")
]
SCRIPTS = ["scripts/try_planner.py", "eval/validate_data.py", "eval/run_eval.py"]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    assert importlib.import_module(name).__doc__


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_imports(script):
    runpy.run_path(str(REPO / script), run_name="smoke")


def test_expected_modules_are_present():
    expected = {
        "__main__", "config", "paths", "types", "planner", "verifier", "executor", "loop", "cli",
        "tools", "tools.registry", "tools.builtin",
        "context", "context.tokens", "context.ranking", "context.tool_retrieval",
        "context.aliases", "context.file_retrieval", "context.memory", "context.assembler",
    }
    assert {f"assistant.{name}" for name in expected} <= set(MODULES)


def test_cli_is_not_implemented(capsys):
    assert cli.main() == 1
    assert capsys.readouterr().out == "not implemented\n"
