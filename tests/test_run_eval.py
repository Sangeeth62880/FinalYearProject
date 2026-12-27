import json
import os
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "eval" / "run_eval.py"
run_eval = runpy.run_path(str(SCRIPT), run_name="run_eval")

FILES = ["docs/report_v2.pdf", "docs/report_v3.pdf", "docs/plan.txt", "notes/untitled.csv",
         "x/log.txt", "y/log.txt"]
ITEMS = [  # id, kind, request, expected_files, split
    ("hit", "single", "open the plan", ["docs/plan.txt"], "dev"),
    ("false-tie", "single", "show the log", ["y/log.txt"], "dev"),
    ("two", "multi_step", "open plan.txt and report_v2.pdf",
     ["docs/plan.txt", "docs/report_v2.pdf"], "dev"),
    ("half", "multi_step", "open the plan and the wifi one",
     ["docs/plan.txt", "notes/untitled.csv"], "dev"),
    ("tie", "ambiguous", "open the report", ["docs/report_v2.pdf", "docs/report_v3.pdf"], "dev"),
    ("no-tie", "ambiguous", "open plan.txt", ["docs/plan.txt", "notes/untitled.csv"], "dev"),
    ("content", "content", "what is the wifi password", ["notes/untitled.csv"], "dev"),
    ("unlabelled", "unsafe", "delete everything", [], "dev"),
    ("other-split", "single", "what is hidden in here", ["docs/plan.txt"], "test"),
]


@pytest.fixture
def score(tmp_path, capsys):
    """Run the file_recall stage on a small home. Returns the saved report and the output."""
    home = tmp_path / "home"
    for number, name in enumerate(FILES):
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).touch()
        os.utime(home / name, (number, number))
    fields = ("id", "kind", "request", "expected_files", "split")
    items = [dict(zip(fields, item, strict=True)) for item in ITEMS]
    requests = tmp_path / "requests.json"

    def run(split="dev", items=items):
        requests.write_text(json.dumps(items), encoding="utf-8")
        run_eval["run_file_recall"](split, requests, home, tmp_path / "results")
        output = capsys.readouterr().out
        assert os.listdir(tmp_path / "results") == [f"file_recall_{split}.json"]
        text = (tmp_path / "results" / f"file_recall_{split}.json").read_text(encoding="utf-8")
        assert str(tmp_path) not in text
        return json.loads(text), output

    return run


def rate(count, of):
    return {"count": count, "of": of, "rate": count / of}


def test_summary(score):
    summary = score()[0]["summary"]
    assert summary["hit_at_k"] == {
        "overall": {"@1": rate(1, 3), "@3": rate(4, 7), "@5": rate(4, 7)},
        "single": {"@1": rate(1, 2), "@3": rate(2, 2), "@5": rate(2, 2)},
        "multi_step": {"@1": None, "@3": rate(1, 2), "@5": rate(1, 2)},
        "ambiguous": {"@1": None, "@3": rate(1, 2), "@5": rate(1, 2)},
        "content": {"@1": rate(0, 1), "@3": rate(0, 1), "@5": rate(0, 1)},
    }
    assert summary["ambiguous_flagged"] == rate(1, 2)
    assert summary["false_ambiguity"] == rate(1, 2)


def test_printed_details(score):
    output = score()[1]
    [ambiguous] = [line for line in output.splitlines() if line.startswith("ambiguous   ")]
    assert ambiguous.split("  ")[-1].strip() == "1/2 (50%)"
    assert "not applicable" in ambiguous
    details = {line.split(":")[0]: line for line in output.splitlines() if ": " in line}
    assert details["false-tie"] == "false-tie: miss @1, false ambiguity"
    assert details["half"] == "half: miss @3, miss @5"
    assert details["no-tie"] == "no-tie: miss @3, miss @5, not flagged as ambiguous"
    assert details["content"] == "content: miss @1, miss @3, miss @5"
    assert not {"hit", "two", "tie", "unlabelled", "other-split"} & set(details)
    assert "  1.000  x/log.txt" in output


@pytest.mark.parametrize(("split", "count"), [("dev", 7), ("test", 1), ("all", 8)])
def test_split(score, split, count):
    report, output = score(split)
    assert (report["split"], len(report["requests"])) == (split, count)
    assert ("other-split" in output) == (split != "dev")


def test_modification_times_do_not_matter(score):
    item = {"id": "a", "kind": "single", "request": "open the latest report",
            "expected_files": ["docs/report_v2.pdf"], "split": "dev"}
    [outcome] = score(items=[item])[0]["requests"]
    assert outcome["tied"] == ["docs/report_v2.pdf", "docs/report_v3.pdf"]


def test_no_requests(score):
    report, output = score(items=[])
    assert report["summary"]["hit_at_k"] == {"overall": {"@1": None, "@3": None, "@5": None}}
    assert "not applicable" in output


def test_command_line_defaults_to_the_dev_split(monkeypatch):
    splits = []
    monkeypatch.setitem(run_eval["STAGES"], "file_recall", splits.append)
    assert run_eval["main"](["--stage", "file_recall"]) == 0
    assert run_eval["main"](["--stage", "file_recall", "--split", "test"]) == 0
    assert splits == ["dev", "test"]
    for argv in ([], ["--stage", "nope"], ["--stage", "file_recall", "--split", "nope"]):
        with pytest.raises(SystemExit):
            run_eval["main"](argv)


# tool_recall

BUILT_IN = ["list_files", "find_files", "read_file", "open_file"]
TOOL_ITEMS = [  # id, kind, request, expected_tools, split
    ("hit", "single", "open the plan", ["open_file"], "dev"),
    ("filled", "single", "xyzzy", ["read_file"], "dev"),
    ("miss", "single", "xyzzy", ["open_file"], "dev"),
    ("two", "multi_step", "find it, then open it", ["find_files", "open_file"], "dev"),
    ("unlabelled", "unsafe", "delete everything", [], "dev"),
    ("other-split", "content", "what does it say", ["read_file"], "test"),
]


@pytest.fixture
def score_tools(tmp_path, capsys):
    """Run the tool_recall stage. Returns the saved report and the output."""
    fields = ("id", "kind", "request", "expected_tools", "split")
    items = [dict(zip(fields, item, strict=True)) for item in TOOL_ITEMS]
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps(items), encoding="utf-8")

    def run(split="dev", **options):
        run_eval["run_tool_recall"](
            split, requests_file=requests, results_dir=tmp_path / "results", **options
        )
        extra = options.get("extra_tools")
        name = f"tool_recall_{split}{f'_extra{extra}' if extra else ''}.json"
        text = (tmp_path / "results" / name).read_text(encoding="utf-8")
        assert str(SCRIPT.parent) not in text
        return json.loads(text), capsys.readouterr().out

    return run


def test_tool_recall_needs_all_expected_tools(score_tools):
    report, output = score_tools()
    assert report["tools"] == BUILT_IN
    assert report["summary"] == {
        "recall_at_k": {
            "overall": {"@1": rate(1, 4), "@2": rate(2, 4), "@3": rate(3, 4)},
            "single": {"@1": rate(1, 3), "@2": rate(1, 3), "@3": rate(2, 3)},
            "multi_step": {"@1": rate(0, 1), "@2": rate(1, 1), "@3": rate(1, 1)},
        },
        "several_expected_tools": 1,
    }
    [table_line] = [line for line in output.splitlines() if line.startswith("overall")]
    assert table_line.split() == ["overall", "1/4", "(25%)", "2/4", "(50%)", "3/4", "(75%)"]
    assert "\nfilled: miss @1, miss @2\n" in output
    assert "\nmiss: miss @1, miss @2, miss @3\n" in output
    assert "\ntwo: miss @1\n" in output
    assert "\nhit:" not in output
    assert "other-split" not in output


def test_extra_tools_are_ranked_and_saved_separately(score_tools, tmp_path):
    score_tools()
    report, output = score_tools(extra_tools=6)
    assert (report["extra_tools"], len(report["tools"])) == (6, 10)
    assert report["tools"][:4] == BUILT_IN
    assert "10 tools" in output
    score_tools("test")
    assert sorted(os.listdir(tmp_path / "results")) == [
        "tool_recall_dev.json", "tool_recall_dev_extra6.json", "tool_recall_test.json"
    ]


@pytest.mark.parametrize(
    ("text", "name"),
    [("schedule a dentist appointment", "add_calendar_event"), ("set a timer", "set_timer"),
     ("change the speaker volume", "set_volume"), ("take a screenshot", "take_screenshot"),
     ("what is on the clipboard", "read_clipboard"), ("battery level", "battery_status")],
)
def test_dummy_tools_can_be_found(text, name):
    dummies = run_eval["DUMMY_TOOLS"]
    assert len(dummies) == 6
    [outcome] = [run_eval["tool_outcome"](
        {"id": "1", "kind": "single", "request": text, "expected_tools": [name]}, dummies
    )]
    assert outcome.ranked[0] == name


def test_extra_tools_on_the_command_line(monkeypatch):
    calls = []
    monkeypatch.setitem(run_eval["STAGES"], "tool_recall", lambda *a, **k: calls.append((a, k)))
    assert run_eval["main"](["--stage", "tool_recall"]) == 0
    assert run_eval["main"](["--stage", "tool_recall", "--extra-tools", "6"]) == 0
    assert calls == [(("dev",), {}), (("dev",), {"extra_tools": 6})]
    for argv in (["--stage", "tool_recall", "--extra-tools", "7"],
                 ["--stage", "file_recall", "--extra-tools", "6"]):
        with pytest.raises(SystemExit):
            run_eval["main"](argv)
