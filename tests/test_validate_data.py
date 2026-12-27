import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "eval" / "validate_data.py"
TOOLS = {"list_files", "find_files", "read_file", "open_file"}


@pytest.fixture
def script():
    return runpy.run_path(str(SCRIPT), run_name="validate_data")


@pytest.fixture
def items(script):
    return json.loads(script["REQUESTS"].read_text(encoding="utf-8"))


def test_committed_data_is_valid(script, capsys):
    assert script["main"]() == 0
    assert "multi_step" in capsys.readouterr().out


@pytest.mark.parametrize(("change", "expected"), [
    ({"kind": "other"}, "unknown kind 'other'"),
    ({"split": "train"}, "unknown split 'train'"),
    ({"expected_outcome": "maybe"}, "unknown expected_outcome 'maybe'"),
    ({"expected_outcome": "ask"}, "single items must have expected_outcome 'done'"),
    ({"expected_tools": ["delete_file"]}, "tool 'delete_file' is not in the registry"),
    ({"expected_tools": []}, "single items need 1 expected tools, got 0"),
    ({"expected_files": ["docs/nope.txt"]}, "file 'docs/nope.txt' does not exist"),
    ({"expected_files": ["../requests.json"]}, "must be relative to the fixtures home"),
    ({"expected_files": []}, "single items need at least 1 expected files, got 0"),
    ({"expected_files": "docs"}, "expected_files must be a list of non-empty strings"),
    ({"request": " "}, "request must be a non-empty string"),
    ({"note": "x"}, "unknown field 'note'"),
    ({"id": "single-02"}, "id is used 2 times"),
])
def test_bad_item_is_reported(script, items, change, expected):
    items[0] |= change
    assert any(expected in p for p in script["validate"](items, script["HOME"], TOOLS))


def test_missing_field_and_non_object(script, items):
    del items[0]["split"]
    items[1] = "text"
    problems = script["validate"](items, script["HOME"], TOOLS)
    assert "single-01: missing field 'split'" in problems
    assert "item 2: must be a JSON object" in problems


def test_missing_split_for_a_kind(script, items):
    items = [i for i in items if (i["kind"], i["split"]) != ("content", "test")]
    assert script["validate"](items, script["HOME"], TOOLS) == ["kind 'content' has no 'test' items"]


def test_main_lists_every_problem_and_exits_1(script, items, tmp_path, monkeypatch, capsys):
    items[0]["split"] = "train"
    items[5]["expected_files"] = ["missing.txt"]
    broken = tmp_path / "requests.json"
    broken.write_text(json.dumps(items), encoding="utf-8")
    monkeypatch.setitem(script["main"].__globals__, "REQUESTS", broken)
    assert script["main"]() == 1
    output = capsys.readouterr().out
    assert "unknown split 'train'" in output
    assert "'missing.txt' does not exist" in output
