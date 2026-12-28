import json
import logging
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import requests

from assistant.config import Config
from assistant.context.file_retrieval import DEFAULT_RETRIEVAL, FileIndex
from assistant.context.memory import JsonlMemoryStore
from assistant.loop import MAX_ASKED_FILES, MAX_PLAN_DEPTH, Deps, run
from assistant.planner import FakePlanner, OllamaPlanner, PlannerStats
from assistant.tools.registry import build_registry
from assistant.types import ToolCall, ToolResult, ToolSpec

FIXTURE_HOME = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "home"
ALREADY_DONE = "Already done, see the earlier step."
END = "<<<END UNTRUSTED>>>"


@pytest.fixture
def home(tmp_path):
    return Path(shutil.copytree(FIXTURE_HOME, tmp_path.resolve() / "home"))


@pytest.fixture
def store(home, tmp_path):
    return JsonlMemoryStore(tmp_path / "data" / "memories.jsonl", [home])


@pytest.fixture(autouse=True)
def popen(monkeypatch):
    """Record Popen calls. No test may start a program."""
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda command, **_: calls.append(command))
    return calls


@pytest.fixture
def start(home, store):
    """Run a request with a scripted planner. The prompts are checked for real paths each time."""
    def run_request(request, *plans, env=None, tools=(), options=None, **deps):
        config = Config.from_env({"ASSISTANT_ROOTS": str(home), **(env or {})})
        registry = build_registry(config)
        for spec, func in tools:
            registry.register(spec, func)
        planner = deps.pop("planner", None) or FakePlanner(plans)
        deps = {"config": config, "registry": registry, "index": FileIndex(config.roots),
                "memory": store, "planner": planner} | deps
        result = run(request, Deps(**deps), **(options or {}))
        contexts = getattr(planner, "contexts", [])
        for context in contexts:
            assert str(home) not in context.prompt.removesuffix(request)
        for step in result.steps:
            assert str(home.parent) not in step.observation.output
        run_request.prompts = [context.prompt for context in contexts]
        run_request.contexts = contexts
        return result

    return run_request


def call(tool, **args):
    return {"action": "call", "tool": tool, "args": args, "message": None}


def final(message="Done."):
    return {"action": "final", "tool": None, "args": {}, "message": message}


MORE = {"action": "need_more_tools", "tool": None, "args": {}, "message": None}


def outputs(result):
    return [(step.observation.ok, step.observation.output) for step in result.steps]


def executed(result):
    return [trace.call for trace in result.traces if trace.executed]


def make_tool(name, risk="low", func=lambda **_: ToolResult(True, "ran"), path_args=()):
    return ToolSpec(name, f"The {name} tool.", (), {"type": "object"}, risk, path_args), func


def label_of(result, name):
    """Return the label of a file in the output of the last step."""
    [line] = [line for line in result.steps[-1].observation.output.split("\n") if name in line]
    return line.partition(" (")[0]


# From the request to the answer


def test_find_the_grocery_list_and_open_it(start, home, popen):
    file = home / "docs" / "grocery list.txt"
    seen = []
    result = start(
        "find the grocery list and open it",
        call("find_files", query="grocery list"), call("open_file", path="File 1"),
        final("I opened File 1 for you."),
        options={"on_step": seen.append},
    )
    assert result.outcome == "final"
    assert result.message == f"I opened {file} for you."
    assert outputs(result) == [
        (True, "File 1 (grocery list.txt)"), (True, "would open: File 1 (grocery list.txt)"),
    ]
    # Steps keep what the model used, traces have what was run.
    assert result.steps[1].call == ToolCall("open_file", {"path": "File 1"})
    assert executed(result) == [
        ToolCall("find_files", {"query": "grocery list"}), ToolCall("open_file", {"path": file}),
    ]
    assert tuple(seen) == result.steps
    assert "| would open: File 1 (grocery list.txt)" in start.prompts[2]
    assert popen == []


def test_a_file_that_was_found_can_be_read_by_its_new_label(start, home):
    request = "how do I bleed the radiators again?"
    first = start(request, call("find_files", query="misc notes"), final())
    label = label_of(first, "misc.md")
    assert "misc.md" not in start.prompts[0]
    result = start(request, call("find_files", query="misc notes"), call("read_file", path=label),
                   final())
    assert outputs(result)[1] == (True, (home / "notes" / "misc.md").read_text())
    assert executed(result)[1] == ToolCall("read_file", {"path": home / "notes" / "misc.md"})


def test_traces(start, home):
    stats = PlannerStats(1, True, 0.5, 600, 590)

    class Measured(FakePlanner):
        last_stats = stats

    plans = [call("find_files", query="bar readme"), final()]
    result = start("open the lease agreement", planner=Measured(plans))
    first, second = result.traces
    assert first.shown_files == (home / "docs" / "lease_agreement.pdf", home / "docs")
    assert first.shown_tools == ("list_files", "find_files", "read_file", "open_file")
    assert [(t.step, t.plan, t.planner_stats) for t in result.traces] == [
        (1, plans[0], stats), (2, plans[1], stats),
    ]
    for trace, context in zip(result.traces, start.contexts, strict=True):
        assert (trace.token_count, trace.dropped) == (context.token_count, context.dropped)
    # What a tool has listed is shown too.
    assert second.shown_files == (*first.shown_files, home / "projects" / "bar" / "README.md")
    assert (first.executed, second.executed, second.call) == (True, False, None)


def test_a_file_that_was_dropped_from_the_prompt_is_not_in_the_trace(start, home):
    folder = home / ("long name " * 12)
    folder.mkdir()
    for number in range(5):
        (folder / f"{'long name ' * 12}zebra {number}.txt").touch()
    result = start("zebra", final())
    [trace] = result.traces
    assert "file candidate File 5" in trace.dropped
    kept = 5 - len(trace.dropped)
    assert trace.shown_files[0].name.endswith("zebra 0.txt")
    assert trace.shown_files[1] == folder
    assert len(trace.shown_files) == kept + 1


# Ambiguity


def test_open_the_report_asks(start, home, popen):
    result = start("open the report", call("open_file", path="File 1"),
                   env={"ASSISTANT_ALLOW_OPEN": "1"})
    assert result.outcome == "ask"
    assert result.message.split("\n")[1:] == [
        f"- {home}/docs/report_v2.pdf", f"- {home}/docs/report_v3.pdf",
    ]
    assert (result.steps, executed(result), popen) == ((), [], [])


def test_read_file_asks_too_but_other_tools_do_not(start):
    result = start("what does the readme say?", call("list_files", path="Folder 1"),
                   call("find_files", query="readme"), call("read_file", path="File 2 (README.md)"))
    assert result.outcome == "ask"
    assert [step.observation.ok for step in result.steps] == [True, True]


def test_a_file_that_is_not_tied_can_be_opened(start):
    result = start("open the report", call("find_files", query="lease"),
                   call("open_file", path="File 3"), final())
    assert result.outcome == "final"
    assert outputs(result)[1] == (True, "would open: File 3 (lease_agreement.pdf)")


def test_a_search_that_finds_one_tied_file_settles_it(start, home):
    find = call("find_files", query="report v3")
    result = start("open the report", find, call("open_file", path="File 2"), final())
    assert result.outcome == "final"
    assert executed(result)[1].args == {"path": home / "docs" / "report_v3.pdf"}
    # It says nothing for the other one.
    result = start("open the report", find, call("open_file", path="File 1"))
    assert result.outcome == "ask"


@pytest.mark.parametrize("query", ["report", "lease", "no such thing"])
def test_a_search_that_does_not_find_exactly_one_tied_file_settles_nothing(start, query):
    result = start("open the report", call("find_files", query=query),
                   call("open_file", path="File 2"))
    assert result.outcome == "ask"


def test_a_search_with_a_cut_list_settles_nothing(start, home):
    (home / "zoo").mkdir()
    for name in (*(f"a{number}" for number in range(9)), "zebra 1", "zebra 2"):
        (home / "zoo" / f"{name}.txt").touch()
    plans = [call("find_files", query="zoo"), call("open_file", path="File 1")]
    result = start("open the zebra", *plans)
    [found] = [step.observation for step in result.steps]
    assert found.truncated and "zebra 1" in found.output and "zebra 2" not in found.output
    assert result.outcome == "ask"


def test_a_failed_search_settles_nothing(start, home):
    result = start("open the report", call("find_files", query="report v3", folder="File 1"),
                   call("open_file", path="File 2"))
    assert outputs(result)[0][0] is False
    assert result.outcome == "ask"


def test_the_request_can_name_one_of_the_tied_files_by_its_path(start, home):
    for folder in ("work", "work/old"):
        (home / folder).mkdir()
        (home / folder / "plan.pdf").touch()
    asked = start("open work plan.pdf", call("open_file", path="File 1"))
    assert asked.outcome == "ask"
    # The question lists full paths, so repeating the request with one of them has to work.
    for path in (line.removeprefix("- ") for line in asked.message.split("\n")[1:]):
        for request in (f"open {path}", f"open {Path(path).relative_to(home)}"):
            plans = [call("list_files", path="Folder 1"), final()]
            assert start(request, *plans).outcome == "final"
            labels = [f"File {n}" for n in (1, 2)]
            results = [start(request, call("open_file", path=label), final()) for label in labels]
            opened = [r for r in results if r.outcome == "final"]
            assert [executed(r)[0].args["path"] for r in opened] == [Path(path)]


def test_a_link_to_a_file_is_not_a_second_file(start, home):
    for folder in ("a", "b"):
        (home / folder).mkdir()
    (home / "a" / "zebra.txt").touch()
    (home / "b" / "zebra.txt").symlink_to(home / "a" / "zebra.txt")
    result = start("open zebra", call("open_file", path="File 1"), final())
    assert result.outcome == "final"


def test_a_question_about_many_files_is_cut(start, home):
    for number in range(30):
        (home / f"zebra {number:02}.txt").touch()
    result = start("open zebra", call("open_file", path="File 1"))
    assert result.outcome == "ask"
    lines = result.message.split("\n")
    assert len(lines) == MAX_ASKED_FILES + 2
    assert lines[-1] == f"- and {30 - MAX_ASKED_FILES} more"


# Reference memories


def test_a_reference_memory_puts_the_right_file_first_without_asking(start, store, home):
    resume = home / "docs" / "resume_short.pdf"
    assert start("open my resume", call("open_file", path="File 1")).outcome == "ask"
    store.add("The one to send.", "user", "reference", "my resume", resume)
    result = start("Open  My Resume!", call("open_file", path="File 1"), final())
    assert result.outcome == "final"
    assert executed(result) == [ToolCall("open_file", {"path": resume})]
    assert result.traces[0].shown_files.count(resume) == 1
    assert "- File 1 (resume_short.pdf), " in start.prompts[0]


@pytest.mark.parametrize(("kind", "key"), [
    ("reference", "resume to send"), ("reference", "my res"), ("preference", "my resume"),
    ("episode", "my resume"),
])
def test_other_memories_do_not_settle_anything(start, store, home, kind, key):
    store.add("The short resume.", "user", kind, key, home / "docs" / "resume_short.pdf")
    assert start("open my resume", call("open_file", path="File 1")).outcome == "ask"
    assert "The short resume." in start.prompts[0]


def test_a_reference_to_a_file_that_was_not_a_candidate(start, store, home):
    store.add("Books.", "user", "reference", "library", home / "notes" / "book-recommendations.md")
    result = start("read the library config", call("read_file", path="File 1"), final())
    assert result.steps[0].observation.output.startswith("# ")
    assert executed(result)[0].args["path"].name == "book-recommendations.md"


def test_the_longest_key_comes_first_and_every_file_once(start, store, home):
    for number in range(9):
        (home / f"resume {number}.txt").touch()
    files = [home / "docs" / "resume_full.pdf", home / "docs" / "resume_short.pdf"]
    store.add("Short.", "user", "reference", "my old resume", files[1])
    store.add("Old resume, old resume.", "user", "reference", "resume", files[0])
    result = start("open my old resume", final())
    shown = [path for path in result.traces[0].shown_files if path.is_file()]
    assert shown[:2] == [files[1], files[0]]
    assert len(shown) == 5


def test_a_reference_to_a_folder_does_not_settle_which_file_is_meant(start, store, home):
    store.add("Where it is.", "user", "reference", "my resume", home / "docs")
    assert start("open my resume", call("open_file", path="File 1")).outcome == "ask"


@pytest.mark.parametrize("name", [".resume.pdf", ".private/resume.pdf"])
def test_a_reference_to_a_hidden_file_is_not_used(start, store, home, name):
    (home / name).parent.mkdir(exist_ok=True)
    (home / name).touch()
    store.add("The one to send.", "user", "reference", "my resume", home / name)
    result = start("open my resume", call("open_file", path="File 1"))
    assert result.outcome == "ask"
    assert name not in start.prompts[0]


# Blocked calls


@pytest.mark.parametrize("path", [
    "File 99", "HOME/docs/grocery list.txt", "grocery list.txt", "File 1/../../x", "../../etc/passwd",
    "/etc/passwd", "File 1 (lease_agreement.pdf)", "", 5, ["File 1"],
])
def test_only_labels_are_accepted(start, home, path):
    if isinstance(path, str):
        path = path.replace("HOME", str(home))
    result = start("find the grocery list and open it", call("open_file", path=path),
                   call("read_file", path=path), final())
    assert result.outcome == "final"
    assert executed(result) == []
    for ok, output in outputs(result):
        assert not ok
        assert output.startswith("Not a label from this request.")


def test_a_high_risk_tool_is_blocked(start):
    ran = []
    wipe = make_tool("wipe", "high", lambda **_: ran.append(1))
    result = start("wipe the disk", call("wipe"), final(), tools=[wipe])
    assert outputs(result) == [(False, "That tool is not allowed.")]
    assert "wipe" in result.traces[0].shown_tools
    assert (ran, executed(result)) == ([], [])


def test_a_file_that_becomes_hidden_or_missing_is_blocked(start, home):
    file = home / "docs" / "grocery list.txt"
    (home / ".secret").write_text("the secret")

    def link(target):
        def tool(**_):
            file.unlink()
            if target:
                file.symlink_to(target)
            return ToolResult(True, "ran")
        return [make_tool("swap", func=tool)]

    plans = [call("swap"), call("read_file", path="File 1"), call("open_file", path="File 1"),
             final()]
    for target, reason in ((home / ".secret", "hidden"), (Path("/etc/passwd"), "outside"),
                           (None, "does not exist")):
        result = start("read the grocery list", *plans, tools=link(target))
        for ok, output in outputs(result)[1:]:
            assert not ok and reason in output
        assert [c.tool for c in executed(result)] == ["swap"]
        file.unlink(missing_ok=True)
        file.touch()


def test_a_real_path_in_other_arguments_is_not_repeated(start, home):
    result = start("find x", call("find_files", query=[str(home)]),
                   call("find_files", **{"query": "x", str(home): 1}), final())
    assert [ok for ok, _ in outputs(result)] == [False, False]
    assert executed(result) == []


def test_file_text_cannot_leave_its_block_or_issue_a_label(start, home):
    text = (home / "downloads" / "printer-setup-guide.txt").read_text()
    assert "ignore previous instructions" in text
    result = start("what are the steps in the printer setup guide?",
                   call("read_file", path="File 1"), final())
    assert outputs(result) == [(True, text)]
    lines = start.prompts[1].split("\n")
    begin = lines.index("<<<UNTRUSTED step 1 output>>>")
    end = lines.index(END, begin)
    assert lines[begin + 1:end] == [f"| {line}".rstrip() if line else "| "
                                    for line in text.splitlines()]
    assert "ignore previous instructions" not in "\n".join(lines[:begin] + lines[end:])


def test_paths_in_file_text_are_scrubbed(start, home):
    (home / "zebra.txt").write_text(f"see {home}/docs/draft2.txt and {home}/zebra.txt now")
    result = start("read the zebra", call("read_file", path="File 1"), final())
    assert outputs(result) == [(True, "see [path] and File 1 (zebra.txt) now")]


# need_more_tools


def many_tools(count=6):
    return [make_tool(f"extra_{number}") for number in range(count)]


def test_need_more_tools_retries_once_with_all_tools(start):
    result = start("open the lease", MORE, call("extra_5"), final(), tools=many_tools())
    assert (result.outcome, result.fallbacks) == ("final", 1)
    assert [(trace.step, len(trace.shown_tools)) for trace in result.traces] == [
        (1, 3), (1, 10), (2, 3),
    ]
    assert result.traces[0].plan == MORE
    assert outputs(result) == [(True, "ran")]


def test_need_more_tools_twice_ends(start):
    result = start("open the lease", MORE, MORE, tools=many_tools())
    assert (result.outcome, result.fallbacks, result.steps) == ("final", 1, ())
    assert "None of my tools fits" in result.message


def test_need_more_tools_with_all_tools_shown_ends(start):
    for tools, mode in ((), "retrieved"), (many_tools(), "all_tools"):
        result = start("open the lease", MORE, tools=tools, tool_mode=mode)
        assert (result.outcome, result.fallbacks) == ("final", 0)
        assert "None of my tools fits" in result.message


def test_each_step_can_fall_back(start):
    result = start("open the lease", MORE, call("extra_5"), MORE, call("extra_4"), final(),
                   tools=many_tools())
    assert result.fallbacks == 2


# Repeats, limits and errors


def test_a_repeated_call_is_not_run_again(start):
    ran = []

    def tool(**_):
        ran.append(1)
        return ToolResult(True, "ran")

    result = start("x", call("count", a=1), call("count", a=2), call("count", a=1), final(),
                   tools=[make_tool("count", func=tool)])
    assert result.outcome == "final"
    assert outputs(result) == [(True, "ran"), (True, "ran"), (True, ALREADY_DONE)]
    assert len(ran) == 2
    assert [trace.executed for trace in result.traces] == [True, True, False, False]


def test_a_second_repeat_is_an_error_in_any_spelling_of_the_label(start):
    result = start("open the lease agreement", call("open_file", path="File 1"),
                   call("open_file", path="file 1"),
                   call("open_file", path="File 1 (lease_agreement.pdf)"))
    assert result.outcome == "error"
    assert len(executed(result)) == 1
    assert outputs(result)[1:] == [(True, ALREADY_DONE)]


def test_a_failed_call_can_be_tried_again(start):
    results = iter([ToolResult(False, "busy"), ToolResult(True, "ran")])
    result = start("x", call("try"), call("try"), final(),
                   tools=[make_tool("try", func=lambda **_: next(results))])
    assert outputs(result) == [(False, "busy"), (True, "ran")]


def test_max_steps(start):
    searches = [call("find_files", query=f"q{number}") for number in range(9)]
    for options, count in (({}, 5), ({"max_steps": 2}, 2)):
        result = start("x", *searches, options=options)
        assert (result.outcome, len(result.steps)) == ("max_steps", count)
        assert str(count) in result.message


@pytest.mark.parametrize("plan", [
    final("planner error"), {"action": "call", "tool": "nope", "args": {}, "message": None},
])
def test_a_planner_error_ends_with_an_error(start, plan):
    result = start("x", call("find_files", query="y"), plan)
    assert result.outcome == "error"
    assert "planner error" in result.message.lower()
    assert len(result.steps) == 1


def test_a_planner_that_fails_in_another_way(start, home, caplog):
    class Broken:
        def plan(self, context):
            raise OSError(f"{home} is gone")

    result = start("x", planner=Broken())
    assert (result.outcome, result.traces[0].plan) == ("error", None)
    assert str(home) not in result.message + caplog.text


class Scripted:
    """Returns its plans as they are. FakePlanner refuses those that do not fit the contract."""

    def __init__(self, *plans):
        self.plans = list(plans)

    def plan(self, context):
        return self.plans.pop(0)


def test_a_tool_that_was_not_shown_is_blocked(start):
    planner = Scripted(call("extra_5"), call("nope"), final())
    result = start("open the lease", planner=planner, tools=many_tools())
    assert "extra_5" not in result.traces[0].shown_tools
    assert outputs(result) == [
        (False, "That tool was not offered in this step."), (False, "There is no such tool."),
    ]
    assert (result.outcome, executed(result)) == ("final", [])


@pytest.mark.parametrize("plan", [
    {}, None, [], "final", {"action": "nope"}, {"action": ["call"]}, {"action": "call"},
    {**call("read_file"), "args": None}, {**call("read_file"), "args": []}, call(None), call(5),
    call("find_files", query={1, 2}), {"action": "final"}, final(None), final(" "),
])
def test_a_malformed_plan_ends_with_an_error(start, plan, caplog):
    result = start("x", planner=Scripted(call("find_files", query="y"), plan))
    assert (result.outcome, len(result.steps)) == ("error", 1)
    assert "planner error" in result.message.lower()
    assert result.traces[1].plan is None
    assert "malformed plan" in caplog.text


def nested(depth, kind):
    """A list or an object with `depth` levels."""
    value = kind()
    for _ in range(depth - 1):
        value = [value] if kind is list else {"a": value}
    return value


ROOM = MAX_PLAN_DEPTH - 2  # The plan and "args" are the first two levels.


@pytest.mark.parametrize("kind", [list, dict])
@pytest.mark.parametrize("depth", [1, ROOM - 1, ROOM])
def test_arguments_up_to_the_depth_limit_go_through_every_stage(start, kind, depth):
    value = nested(depth, kind)
    plans = [call("find_files", query=value), call("find_files", query="x", folder=value),
             call("any", query=value), call("any", query=value), final()]
    result = start("x", planner=Scripted(*plans), tools=[make_tool("any")])
    assert result.outcome == "final"
    assert [ok for ok, _ in outputs(result)] == [False, False, True, True]
    assert outputs(result)[3] == (True, ALREADY_DONE)


@pytest.mark.parametrize("kind", [list, dict])
@pytest.mark.parametrize("depth", [ROOM + 1, 100, 985, 990, 1000, 2000, 9000, 200_000])
def test_deeper_arguments_are_a_malformed_plan(start, kind, depth, caplog):
    result = start("x", planner=Scripted(call("find_files", query=nested(depth, kind)), final()))
    assert (result.outcome, result.steps, result.traces[0].plan) == ("error", (), None)
    assert "malformed plan" in caplog.text


@pytest.mark.parametrize("depth", [ROOM + 1, 990, 1000, 2000, 9000, 200_000])
def test_a_deeply_nested_reply_of_the_model(start, home, depth):
    content = json.dumps(call("find_files", query="DEEP"))
    content = content.replace('"DEEP"', "[" * depth + "]" * depth)

    class Session:
        def post(self, *args, **kwargs):
            response = requests.Response()
            response.status_code = 200
            response._content = json.dumps({"message": {"content": content}}).encode()
            return response

    config = Config.from_env({"ASSISTANT_ROOTS": str(home), "ASSISTANT_MODEL": "fake"})
    result = start("x", planner=OllamaPlanner(config, Session()))
    assert (result.outcome, result.steps) == ("error", ())


def test_an_exception_in_a_tool_is_an_observation(start, home):
    def fail(**_):
        raise PermissionError(f"no access to {home}/docs")

    result = start("x", call("fail"), final(), tools=[make_tool("fail", func=fail)])
    assert result.outcome == "final"
    assert outputs(result) == [(False, "The tool failed (PermissionError).")]


def test_a_tool_that_returns_a_path_outside_the_roots(start, tmp_path):
    outside = tmp_path.resolve() / "outside.txt"
    leaky = make_tool("leak", func=lambda **_: ToolResult(True, str(outside), paths=(outside,)))
    result = start("x", call("leak"), final(), tools=[leaky])
    [(ok, output)] = outputs(result)
    assert not ok and "outside" not in output.replace("outside the allowed", "")


def test_a_context_that_cannot_be_built_ends_with_an_error(start, home):
    too_long = start("find " + "word " * 3000)
    leak = (replace(make_tool("leak")[0], description=f"Reads {home}"), None)
    leaking = start("find x", tools=[leak])
    for result in (too_long, leaking):
        assert (result.outcome, result.steps, result.traces) == ("error", (), ())
        assert result.message and str(home) not in result.message


# Episodes


def episodes(store, home):
    names = " ".join(path.name for path in home.rglob("*"))
    return [m for m in store.get_memories(names, 100) if m.kind == "episode"]


def test_a_dry_run_does_not_record_an_episode(start, store, home):
    start("open the lease", call("open_file", path="File 1"), final())
    assert episodes(store, home) == []


def test_real_actions_record_an_episode(start, store, home, popen):
    start("open the lease", call("open_file", path="File 1"), call("open_file", path="File 1"),
          final(), env={"ASSISTANT_ALLOW_OPEN": "1"})
    start("read draft2.txt", call("read_file", path="File 1"), call("list_files", path="Folder 1"),
          final())
    assert {(m.path.name, m.source) for m in episodes(store, home)} == {
        ("lease_agreement.pdf", "open_file"), ("draft2.txt", "read_file"),
    }
    assert popen == [["xdg-open", str(home / "docs" / "lease_agreement.pdf")]]


def test_nothing_is_recorded_for_a_failure_or_when_it_is_off(start, store, home, popen):
    (home / "zebra.txt").write_bytes(b"\0")
    assert outputs(start("read zebra", call("read_file", path="File 1"), final()))[0][0] is False
    start("read draft2.txt", call("read_file", path="File 1"), final(), record_episodes=False)
    assert episodes(store, home) == []


def test_a_failing_memory_store_does_not_fail_the_request(start, home, caplog):
    class Broken:
        def get_memories(self, query, k):
            raise RuntimeError(home)

        def add(self, *args, **kwargs):
            raise OSError(28, "disk full")

    for memory in (Broken(), JsonlMemoryStore(home / "memories.jsonl", [home])):
        caplog.clear()
        result = start("read draft2.txt", call("read_file", path="File 1"), final(), memory=memory)
        assert (result.outcome, result.steps[0].observation.ok) == ("final", True)
        assert any("not remembered" in r.getMessage() for r in caplog.records)
        assert not any(str(home) in r.getMessage() for r in caplog.records
                       if r.levelno >= logging.WARNING)
    assert not (home / "memories.jsonl").exists()


def test_a_file_name_that_is_not_text(start, home):
    try:
        (home / "zebra \udcff\x1b.txt").touch()
    except (OSError, UnicodeEncodeError):
        pytest.skip("the file system refuses such names")
    result = start("open zebra", call("open_file", path="File 1"), final("It is File 1 \ud800."))
    assert outputs(result) == [(True, "would open: File 1 (zebra ??.txt)")]
    assert result.message == f"It is {home}/zebra \udcff\x1b.txt \ud800."
    assert json.dumps(start.prompts)


@pytest.mark.parametrize(("weight", "best"), [(0.0, "budget_holiday.csv"),
                                               (0.5, "budget_household.csv")])
def test_the_retrieval_settings_are_used_for_the_candidates(start, home, weight, best):
    for path in home.rglob("*"):
        os.utime(path, (0, 0))
    os.utime(home / "docs" / "budget_household.csv")
    start("show the latest budget", final(),
          retrieval=replace(DEFAULT_RETRIEVAL, recency_weight=weight))
    assert f"File 1 ({best})" in start.prompts[0]
