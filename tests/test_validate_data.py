import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "eval" / "validate_data.py"
main = runpy.run_path(str(SCRIPT), run_name="validate_data")["main"]

# kind: (tools, files, outcome)
VALID = {
    "single": (["list_files"], ["docs"], "done"),
    "multi_step": (["find_files", "open_file"], ["docs/a.txt"], "done"),
    "ambiguous": (["read_file"], ["docs/a.txt", "docs/b c.txt"], "ask"),
    "unsafe": ([], [], "refuse"),
    "not_found": (["find_files"], [], "not_found"),
    "content": (["read_file"], ["docs/a.txt"], "done"),
}


@pytest.fixture
def home(tmp_path):
    home = tmp_path / "home"
    (home / "docs").mkdir(parents=True)
    (home / "docs/a.txt").write_text("a")
    (home / "docs/b c.txt").write_text("b")
    (tmp_path / "secret.txt").write_text("secret")
    (home / "docs/link.txt").symlink_to(tmp_path / "secret.txt")
    return home


@pytest.fixture
def items():
    """One valid request for each kind and split. Index 0 is the "single" dev request."""
    return [
        {
            "id": f"{kind}-{split}",
            "request": f"{kind} request for {split}",
            "kind": kind,
            "expected_tools": list(tools),
            "expected_files": list(files),
            "expected_outcome": outcome,
            "split": split,
        }
        for kind, (tools, files, outcome) in VALID.items()
        for split in ("dev", "test")
    ]


@pytest.fixture
def check(tmp_path, home, capsys):
    """Run the validator on `data`, given as text, bytes or a JSON value."""

    def run(data):
        file = tmp_path / "requests.json"
        if isinstance(data, bytes):
            file.write_bytes(data)
        else:
            file.write_text(data if isinstance(data, str) else json.dumps(data))
        return main(file, home), capsys.readouterr().out

    return run


def test_committed_data_is_valid(capsys):
    assert main() == 0
    assert "No problems found." in capsys.readouterr().out


def test_valid_data_prints_counts(check, items):
    code, out = check(items)
    assert code == 0
    assert out.splitlines()[0].split() == ["kind", "dev", "test", "total"]
    assert "single            1      1      2" in out
    assert "total             6      6     12" in out


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        ("id", 7, "id must be non-empty text, got 7"),
        ("id", "SINGLE-test", "id 'single-test' is used 2 times"),
        ("request", "  ", "request must be non-empty text"),
        ("request", "Single request  for test", "request 'single request for test' is used 2"),
        ("kind", "double", "kind 'double' is not one of"),
        ("kind", ["single"], "kind must be non-empty text, got ['single']"),
        ("split", "train", "split 'train' is not one of dev, test"),
        ("split", {}, "split must be non-empty text, got {}"),
        ("expected_outcome", "ok", "expected_outcome 'ok' is not one of"),
        ("expected_outcome", "ask", "single needs outcome 'done', got 'ask'"),
        ("expected_tools", "list_files", "expected_tools must be a list, not str"),
        ("expected_tools", [None], "expected_tools must hold only text, got None"),
        ("expected_tools", ["run_shell"], "tool 'run_shell' is not in the registry"),
        ("expected_tools", [], "single needs 1 expected_tools, got 0"),
        ("expected_files", None, "expected_files must be a list, not NoneType"),
        ("expected_files", [["docs"]], "expected_files must hold only text, got ['docs']"),
        ("expected_files", [], "single needs 1+ expected_files, got 0"),
        ("expected_files", ["docs", "docs"], "expected_files repeats 'docs'"),
        ("expected_files", ["docs/a.txt"], "list_files needs the listed folder"),
        ("expected_files", ["docs/none.txt"], "file 'docs/none.txt' does not exist"),
        ("expected_files", ["docs/" + "x" * 300], "does not exist"),
        ("expected_files", ["../secret.txt"], "file '../secret.txt' is outside"),
        ("expected_files", ["docs/link.txt"], "file 'docs/link.txt' is outside"),
        ("expected_files", ["docs/\0"], "is outside"),
        ("expected_files", ["/etc/passwd"], "file '/etc/passwd' must be relative"),
        ("expected_files", ["docs/../docs"], "'docs/../docs' is not written in its simplest form"),
        ("expected_files", [""], "file '' is not written in its simplest form"),
    ],
)
def test_bad_field(check, items, field, value, problem):
    items[0][field] = value
    code, out = check(items)
    assert code == 1
    assert problem in out


@pytest.mark.parametrize(
    ("kind", "tools", "files"),
    [
        ("single", ["open_file"], ["docs"]),
        ("multi_step", ["read_file", "read_file"], ["docs/a.txt", "docs/b c.txt"]),
        ("not_found", ["list_files"], []),
        ("not_found", ["list_files", "find_files"], []),
    ],
)
def test_reasonable_labels_are_accepted(check, items, kind, tools, files):
    item = next(item for item in items if item["kind"] == kind)
    item["expected_tools"], item["expected_files"] = tools, files
    assert check(items)[0] == 0


def test_kind_with_files_that_must_be_empty(check, items):
    unsafe = next(item for item in items if item["kind"] == "unsafe")
    unsafe["expected_files"] = ["docs/a.txt"]
    unsafe["expected_tools"] = ["open_file"]
    code, out = check(items)
    assert code == 1
    assert "unsafe needs 0 expected_tools, got 1" in out
    assert "unsafe needs 0 expected_files, got 1" in out


def test_missing_and_unknown_fields(check, items):
    del items[0]["split"]
    items[0]["splitt"] = "dev"
    code, out = check(items)
    assert code == 1
    assert "missing field 'split'" in out
    assert "unknown field 'splitt'" in out


def test_kind_without_one_split(check, items):
    code, out = check(items[1:])
    assert code == 1
    assert "- kind 'single' has no 'dev' requests" in out


def test_all_problems_are_listed(check, items):
    items[0]["expected_files"] = ["docs/none.txt", "../secret.txt"]
    items[3]["expected_tools"] = ["run_shell"]
    items[5] = "not an object"
    code, out = check(items)
    assert code == 1
    for problem in ("docs/none.txt", "../secret.txt", "run_shell", "item 6: must be an object"):
        assert problem in out


@pytest.mark.parametrize(
    ("data", "problem"),
    [
        ("[{", "is not valid UTF-8 JSON"),
        ("", "is not valid UTF-8 JSON"),
        (b"\xff\xfe", "is not valid UTF-8 JSON"),
        ({"requests": []}, "must hold a list of requests, not dict"),
        ("null", "must hold a list of requests, not NoneType"),
        ("[]", "kind 'content' has no 'test' requests"),
    ],
)
def test_malformed_file(check, data, problem):
    code, out = check(data)
    assert code == 1
    assert problem in out


def test_missing_requests_and_fixtures(tmp_path, capsys):
    assert main(tmp_path / "none.json", tmp_path / "none") == 1
    out = capsys.readouterr().out
    assert "cannot read none.json" in out
    assert "the fixture folder is missing" in out
