"""The one call for a final answer when a run has got stuck."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import requests

from assistant import cli
from assistant.config import Config
from assistant.context.assembler import CLOSING_RULES, SYSTEM_RULES
from assistant.context.file_retrieval import FileIndex
from assistant.context.memory import JsonlMemoryStore
from assistant.context.tokens import count_tokens
from assistant.loop import NO_PLAN, REPEATED, Deps, run
from assistant.planner import FakePlanner, OllamaPlanner, PlannerStats
from assistant.tools.registry import build_registry

NOTE = "I got stuck, so this answer may be wrong: "  # Written out: the user must see it.

ALREADY_DONE = "Already done, see the earlier step."
OUT_OF_STEPS = "I stopped after 5 steps without reaching an answer."
STATS = PlannerStats(1, True, 0.5, 600, 590)


def call(tool, **args):
    return {"action": "call", "tool": tool, "args": args, "message": None}


def final(message):
    return {"action": "final", "tool": None, "args": {}, "message": message}


READ = call("read_file", path="File 1")
READ_BY_NAME = call("read_file", path="File 1 (plan.txt)")
STUCK = [READ, READ_BY_NAME, READ]
SEARCHES = [call("find_files", query=f"plan {number}") for number in range(5)]
FAILURES = [call("read_file", path=f"File {number}") for number in range(5, 10)]
ANSWER = final("File 1 says: water the plants.")


class Scripted(FakePlanner):
    """Returns the plans as they are, or raises them. Unlike FakePlanner it checks nothing."""

    last_stats = STATS

    def plan(self, context):
        self.contexts.append(context)
        plan = self._responses[len(self.contexts) - 1]
        if isinstance(plan, BaseException):
            raise plan
        return plan


@pytest.fixture
def home(tmp_path):
    home = tmp_path.resolve() / "home"
    home.mkdir()
    (home / "plan.txt").write_text("water the plants")
    return home


@pytest.fixture
def start(home, tmp_path):
    def run_request(*plans, planner=Scripted, request="read the plan", **options):
        config = Config.from_env({"ASSISTANT_ROOTS": str(home), "ASSISTANT_MODEL": "m"})
        planner = planner(plans)
        store = JsonlMemoryStore(tmp_path / "data" / "memories.jsonl", [home])
        deps = Deps(config, build_registry(config), FileIndex([home]), store, planner)
        seen = []
        result = run(request, deps, on_step=seen.append, **options)
        assert tuple(seen) == result.steps
        run_request.contexts = getattr(planner, "contexts", [])
        return result

    return run_request


def test_a_repeated_step_ends_with_an_answer(start, home):
    result = start(*STUCK, ANSWER)
    assert (result.outcome, result.message) == (
        "final", f"{NOTE}{home}/plan.txt says: water the plants."
    )
    assert [s.observation.output for s in result.steps] == [
        "water the plants", ALREADY_DONE, ALREADY_DONE]
    assert [(t.step, t.executed, t.plan) for t in result.traces] == [
        (1, True, READ), (2, False, READ_BY_NAME), (3, False, READ), (4, False, ANSWER)]
    closing = result.traces[-1]
    assert (closing.shown_tools, closing.call, closing.planner_stats) == ((), None, STATS)
    assert closing.token_count == start.contexts[-1].token_count
    assert len(start.contexts) == 4


def test_the_step_limit_ends_with_an_answer(start):
    result = start(*SEARCHES, final("Done."))
    assert (result.outcome, result.message) == ("final", f"{NOTE}Done.")
    assert (len(result.steps), [t.step for t in result.traces]) == (5, [1, 2, 3, 4, 5, 6])
    assert start(SEARCHES[0], final("Done."), max_steps=1).message == f"{NOTE}Done."


def test_the_closing_prompt(start):
    start(*STUCK, ANSWER)
    *normal, closing = start.contexts
    for context in normal:
        assert context.prompt.startswith(SYSTEM_RULES) and CLOSING_RULES not in context.prompt
    assert closing.prompt.startswith(CLOSING_RULES)
    assert "no more steps are possible" in closing.prompt
    assert closing.prompt.endswith("with the final answer)\nread the plan")
    assert "| water the plants" in closing.prompt
    for text in ("# Tools", '"action":"call"', "need_more_tools", "next step", "# Files",
                 "Possible matches", ALREADY_DONE):
        assert text not in closing.prompt
    assert (closing.tool_names, closing.tools) == ((), ())
    assert count_tokens(CLOSING_RULES) <= 200


def test_a_repeat_does_not_push_the_text_of_a_long_file_out_of_the_closing_prompt(start, home):
    (home / "plan.txt").write_text("water the plants. " * 200)
    start(*STUCK, ANSWER)
    assert "water the plants. water" not in start.contexts[2].prompt
    assert start.contexts[3].prompt.count("water the plants") > 50


def test_steps_that_failed_are_shown(start):
    start(READ, *FAILURES[:4], ANSWER)
    closing = start.contexts[-1].prompt
    assert "water the plants" in closing
    assert closing.count("-> failed") == 4


@pytest.mark.parametrize("bad", [
    final("planner error"), final(" "), final(None), READ, call("nope"), None, {}, OSError("x"),
    {"action": "need_more_tools", "tool": None, "args": {}, "message": "I give up."},
])
@pytest.mark.parametrize(("plans", "end", "steps"), [
    (STUCK, ("error", REPEATED), 2), (SEARCHES, ("max_steps", OUT_OF_STEPS), 5),
])
def test_without_a_usable_answer_the_run_ends_as_before(start, plans, end, steps, bad):
    result = start(*plans, bad)
    assert (result.outcome, result.message, len(result.steps)) == (*end, steps)
    assert len(start.contexts) == len(plans) + 1  # It was asked once.
    # It counts as a planner call, but a call in it is not one the planner could make.
    assert len(result.traces) == len(plans) + 1
    closing = result.traces[-1]
    assert closing.plan == (bad if bad == final("planner error") else None)
    assert (closing.call, closing.executed) == (None, False)


def test_a_prompt_that_does_not_fit_ends_as_before(start, monkeypatch):
    from assistant import loop

    build, budgets = loop.build_context, []

    def too_small(request, tools, *args):
        budgets.append(1500 if tools else 10)
        return build(request, tools, *args, budget=budgets[-1])

    monkeypatch.setattr(loop, "build_context", too_small)
    result = start(*STUCK)
    assert (result.outcome, result.message) == ("error", REPEATED)
    assert (budgets[-1], len(result.traces)) == (10, 3)


def test_the_closing_context_does_not_name_candidates_as_dropped(start, home, monkeypatch):
    from assistant import loop

    for number in range(5):
        (home / f"{'long name ' * 12}plan {number}.txt").touch()
    plans = [call("find_files", query="plan"), *SEARCHES[:4], final("Done.")]
    start(*plans)
    needed, build = start.contexts[-1].token_count, loop.build_context
    monkeypatch.setattr(loop, "build_context", lambda request, tools, *args: build(
        request, tools, *args, budget=1500 if tools else needed - 1))
    assert start(*plans).outcome == "final"
    first, *_, closing = start.contexts
    assert "- File 5 (" in first.prompt
    assert closing.dropped  # Something had to go.
    assert not any("candidate" in entry for entry in closing.dropped)


def test_no_closing_call_if_nothing_has_succeeded(start):
    result = start(*FAILURES)
    assert (result.outcome, result.message) == ("max_steps", OUT_OF_STEPS)
    assert len(start.contexts) == 5


@pytest.mark.parametrize("plans", [
    [READ, final("planner error")], [READ, OSError("x")], [READ, None],
])
def test_no_closing_call_after_another_end(start, plans):
    result = start(*plans)
    assert (result.outcome, result.message) == ("error", NO_PLAN)
    assert len(start.contexts) == 2


def test_no_closing_call_after_a_question(start, home):
    (home / "plan.md").touch()
    result = start(call("find_files", query="plan"), READ)
    assert result.outcome == "ask"
    assert len(start.contexts) == 2


def test_the_first_repeat_still_goes_on(start, home):
    (home / "other.txt").write_text("feed the cat")
    result = start(READ, READ, call("find_files", query="other"),
                   call("read_file", path="File 2"), final("Both."), request="read plan")
    assert result.message == "Both."
    assert result.steps[-1].observation.output == "feed the cat"
    assert all(context.tool_names for context in start.contexts)


def test_only_a_final_answer_is_asked_of_ollama(start, home):
    bodies = []

    class Session:
        def post(self, url, json, timeout):
            bodies.append(json)
            return response(([*STUCK, ANSWER])[len(bodies) - 1])

    config = Config.from_env({"ASSISTANT_ROOTS": str(home), "ASSISTANT_MODEL": "m"})
    result = start(planner=lambda _: OllamaPlanner(config, Session()))
    assert result.outcome == "final"
    schemas = [body["format"] for body in bodies]
    assert schemas[0]["properties"]["action"]["enum"] == ["call", "final", "need_more_tools"]
    assert schemas[3]["properties"]["action"]["enum"] == ["final"]
    assert result.traces[-1].planner_stats.valid


def response(plan):
    reply = requests.Response()
    reply.status_code = 200
    reply._content = json.dumps({"message": {"content": json.dumps(plan)}}).encode()
    return reply


# The CLI


@pytest.fixture
def ask(home, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASSISTANT_ROOTS", str(home))
    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ASSISTANT_MODEL", "fake")

    def main(*plans, args=()):
        monkeypatch.setattr(cli, "OllamaPlanner", lambda config: FakePlanner(plans))
        code = cli.main([*args, "read the plan"])
        return code, capsys.readouterr().out

    return main


def test_cli(ask, home):
    code, out = ask(*STUCK, ANSWER)
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == 'read_file {"path": "File 1"}'
    assert lines[1:] == [
        "  ok: water the plants", 'read_file {"path": "File 1 (plan.txt)"}', f"  ok: {ALREADY_DONE}",
        'read_file {"path": "File 1"}', f"  ok: {ALREADY_DONE}",
        f"{NOTE}{home}/plan.txt says: water the plants.",
    ]
    code, out = ask(*STUCK)
    assert code == 1
    assert out.splitlines()[4:] == [REPEATED]


def test_debug_names_the_closing_prompt(ask):
    _, out = ask(*STUCK, ANSWER, args=["--debug"])
    assert out.count("----- prompt, about ") == 3
    assert out.count("----- closing prompt, without tools, about ") == 1
    assert out.index("----- closing prompt") < out.index("no more steps are possible")


# The eval


SCRIPT = Path(__file__).resolve().parents[1] / "eval" / "run_eval.py"
spec = importlib.util.spec_from_file_location("run_eval_closing", SCRIPT)
run_eval = sys.modules["run_eval_closing"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)


@pytest.mark.parametrize(("plans", "ended", "steps", "calls"), [
    ([*STUCK, ANSWER], "final", 4, 4), ([*STUCK, None], "error", 3, 4),
    ([*SEARCHES, ANSWER], "final", 6, 6), ([*SEARCHES, None], "max_steps", 5, 6),
])
def test_the_eval_counts_the_closing_call(start, home, plans, ended, steps, calls):
    result = start(*plans)
    item = {"id": "x", "kind": "single", "request": "x", "expected_tools": ["read_file"],
            "expected_files": ["plan.txt"], "expected_outcome": "done"}
    score = run_eval.score_run(run_eval.E2eRun(item, result, (), home))
    assert (result.outcome, score.steps) == (ended, steps)
    assert (score.replies, score.prompt_tokens) == (calls, (600,) * calls)
