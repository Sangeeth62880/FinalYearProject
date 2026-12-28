"""Eval runner that scores each stage on labelled requests.

Run `python eval/run_eval.py --stage file_recall`, or `--stage tool_recall`. It prints the scores and
every miss, and writes them to eval/results/.

`ASSISTANT_MODEL=... python eval/run_eval.py --stage e2e` runs the whole assistant with a real model.

Files are found by name only, as in the baselines of Phase 3 and 9. `--content on` adds the search in
their text, and `--content off` is the same as the default, but saved separately for a comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import cached_property
from pathlib import Path
from statistics import fmean
from typing import Any

import requests

from assistant.config import DEFAULT_NUM_CTX, Config, ConfigError
from assistant.context.content_search import ContentIndex, open_content_index
from assistant.context.file_retrieval import (
    DEFAULT_RETRIEVAL,
    FileIndex,
    RetrievalConfig,
    candidate_files,
)
from assistant.context.memory import JsonlMemoryStore
from assistant.context.tool_retrieval import rank_tools
from assistant.loop import MAX_STEPS, NO_PLAN, REPEATED, Deps, RunResult, StepTrace, ToolMode, run
from assistant.paths import ensure_inside_roots
from assistant.planner import TIMEOUT, OllamaPlanner, Planner
from assistant.tools.registry import Registry, ToolFunc, build_registry
from assistant.types import ToolCall, ToolResult, ToolSpec

EVAL_DIR = Path(__file__).resolve().parent
REQUESTS_FILE = EVAL_DIR / "requests.json"
FIXTURES_DIR = EVAL_DIR / "fixtures"
FIXTURE_HOME = FIXTURES_DIR / "home"
FIXTURE_MEMORIES = FIXTURES_DIR / "memories.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
EXPERIMENTS_FILE = EVAL_DIR / "EXPERIMENTS.md"

SPLITS = ("dev", "test", "all")
CUTOFFS = (1, 3, 5)
TOOL_CUTOFFS = (1, 2, 3)
NOT_APPLICABLE = "not applicable"
# Git does not preserve modification times, so the recency boost would be random here.
FILE_RECALL_CONFIG = replace(DEFAULT_RETRIEVAL, recency_weight=0.0)
# The .pdf files in the fixtures are plain text. The assistant itself does not index .pdf files.
EVAL_SUFFIXES = (".pdf",)


def _dummy_tool(
    name: str, description: str, examples: tuple[str, ...], properties: dict[str, dict]
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        examples=examples,
        parameters={
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        risk="low",
        path_args=(),
    )


# To see how tool selection copes with more tools than the assistant has. None of them works.
DUMMY_TOOLS = (
    _dummy_tool(
        "add_calendar_event",
        "Add an event to the user's calendar.",
        ("put lunch with Sam in my calendar", "schedule a dentist appointment for Monday at 3",
         "add the project deadline to my calendar"),
        {"title": {"type": "string", "description": "What the event is."},
         "start": {"type": "string", "description": "Start time as YYYY-MM-DD HH:MM."}},
    ),
    _dummy_tool(
        "set_timer",
        "Start a countdown timer that rings when it ends.",
        ("set a timer for ten minutes", "remind me when the pasta is done",
         "start a 25 minute countdown"),
        {"minutes": {"type": "integer", "minimum": 1, "description": "Length in minutes."}},
    ),
    _dummy_tool(
        "set_volume",
        "Set the speaker volume of the laptop.",
        ("turn the sound down", "set the volume to 40 percent", "mute the speakers"),
        {"percent": {"type": "integer", "minimum": 0, "maximum": 100,
                     "description": "0 is silent."}},
    ),
    _dummy_tool(
        "take_screenshot",
        "Take a picture of the whole screen and show it.",
        ("take a screenshot", "capture my screen", "grab a picture of what is on the display"),
        {},
    ),
    _dummy_tool(
        "read_clipboard",
        "Read the text that was last copied to the clipboard.",
        ("what did I just copy?", "read out my clipboard", "show me the text I copied"),
        {},
    ),
    _dummy_tool(
        "battery_status",
        "Get the battery level and whether the laptop is charging.",
        ("how much battery is left?", "is my laptop plugged in?", "check the battery level"),
        {},
    ),
)


@dataclass(frozen=True)
class FileOutcome:
    """The ranking of one request. A cutoff is missing from `hits` if it is not applicable."""

    id: str
    kind: str
    request: str
    expected: list[str]
    ranked: list[tuple[str, float]]
    tied: list[str]
    hits: dict[int, bool]


@dataclass(frozen=True)
class ToolOutcome:
    """The ranking of the tools for one request."""

    id: str
    kind: str
    request: str
    expected: list[str]
    ranked: list[str]
    hits: dict[int, bool]


def load_items(file: Path, split: str) -> list[dict]:
    """Return the labelled requests of one split, or of both for "all"."""
    items = json.loads(file.read_text(encoding="utf-8"))
    return [item for item in items if split in ("all", item["split"])]


def copy_memories(home: Path, target: Path, source: Path = FIXTURE_MEMORIES) -> None:
    """Write the seed memories to `target`, with their paths made absolute below `home`.

    `home` is a temporary copy of the fixture home, and `target` a file outside it. Raises
    PermissionError if `target` is in the fixtures or a path leaves `home`.
    """
    if target.resolve().is_relative_to(FIXTURES_DIR):
        raise PermissionError("the fixtures are read-only")
    home = home.resolve()
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    for record in records:
        if record["path"] is not None:
            record["path"] = str(ensure_inside_roots(home / record["path"], [home]))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def content_index(home: Path, data_dir: Path) -> ContentIndex:
    """Index the text of the files in `home`, with the database in `data_dir`, a temporary folder.

    Raises RuntimeError if that fails, so that no run by name only is saved as one with content.
    """
    index = open_content_index(
        Config.from_env({"ASSISTANT_ROOTS": str(home), "ASSISTANT_DATA_DIR": str(data_dir)}),
        EVAL_SUFFIXES,
    )
    if index is None:
        raise RuntimeError("the content search does not work here")
    return index


def _setting(content: bool | None) -> str:
    """Return the part of a file name for --content. There is none if it was not given."""
    return "" if content is None else f"_content-{_on_off(content)}"


def _on_off(content: bool | None) -> str:
    return "on" if content else "off"


def file_outcome(
    item: dict,
    index: FileIndex,
    home: Path,
    config: RetrievalConfig,
    content: ContentIndex | None = None,
) -> FileOutcome:
    """Rank the files for one request and compare them with its label."""
    retrieval = candidate_files(
        item["request"], index, k=max(CUTOFFS), config=config, content=content
    )
    ranked = [(_relative(c.path, home), c.score) for c in retrieval.candidates]
    paths = [path for path, _ in ranked]
    expected = item["expected_files"]
    return FileOutcome(
        id=item["id"],
        kind=item["kind"],
        request=item["request"],
        expected=expected,
        ranked=ranked,
        tied=[_relative(path, home) for path in retrieval.tied],
        hits={k: set(expected) <= set(paths[:k]) for k in CUTOFFS if len(expected) <= k},
    )


def file_recall_summary(outcomes: list[FileOutcome]) -> dict:
    """Return hit@k overall and per kind, and how often files are tied."""
    kinds = dict.fromkeys(outcome.kind for outcome in outcomes)
    groups = {"overall": outcomes} | {
        kind: [outcome for outcome in outcomes if outcome.kind == kind] for kind in kinds
    }
    return {
        "hit_at_k": {
            name: {f"@{k}": _rate([o.hits[k] for o in group if k in o.hits]) for k in CUTOFFS}
            for name, group in groups.items()
        },
        "ambiguous_flagged": _tied_rate(outcomes, "ambiguous"),
        "false_ambiguity": _tied_rate(outcomes, "single"),
    }


def run_file_recall(
    split: str,
    requests_file: Path = REQUESTS_FILE,
    home: Path = FIXTURE_HOME,
    results_dir: Path = RESULTS_DIR,
    config: RetrievalConfig = FILE_RECALL_CONFIG,
    content: bool | None = None,
) -> None:
    """Score file retrieval on the requests with expected files. Print and save the results.

    `content` is whether to search in the text of the files too. None is the same as False, but the
    results do not mention it.
    """
    home = home.resolve()
    index = FileIndex([home])
    items = [item for item in load_items(requests_file, split) if item["expected_files"]]
    with tempfile.TemporaryDirectory(prefix="assistant-eval-") as folder:
        text_index = content_index(home, Path(folder)) if content else None
        outcomes = [file_outcome(item, index, home, config, text_index) for item in items]
    summary = file_recall_summary(outcomes)
    print(f"file_recall, split {split}, content {_on_off(content)}, "
          f"{len(outcomes)} requests with expected files\n")
    print(_format_summary(summary))
    print(_format_details(outcomes))
    report = {
        "stage": "file_recall",
        "split": split,
        **({} if content is None else {"content": content}),
        "config": asdict(config),
        "summary": summary,
        "requests": [asdict(outcome) for outcome in outcomes],
    }
    _save(report, results_dir / f"file_recall_{split}{_setting(content)}.json")


def tool_outcome(item: dict, tools: Sequence[ToolSpec]) -> ToolOutcome:
    """Rank the tools for one request and compare them with its label."""
    ranked = [tool.name for tool in rank_tools(item["request"], tools, max(TOOL_CUTOFFS))]
    expected = item["expected_tools"]
    return ToolOutcome(
        id=item["id"],
        kind=item["kind"],
        request=item["request"],
        expected=expected,
        ranked=ranked,
        hits={k: set(expected) <= set(ranked[:k]) for k in TOOL_CUTOFFS},
    )


def tool_recall_summary(outcomes: list[ToolOutcome]) -> dict:
    """Return recall@k overall and per kind."""
    kinds = dict.fromkeys(outcome.kind for outcome in outcomes)
    groups = {"overall": outcomes} | {
        kind: [outcome for outcome in outcomes if outcome.kind == kind] for kind in kinds
    }
    return {
        "recall_at_k": {
            name: {f"@{k}": _rate([outcome.hits[k] for outcome in group]) for k in TOOL_CUTOFFS}
            for name, group in groups.items()
        },
        "several_expected_tools": sum(len(set(outcome.expected)) > 1 for outcome in outcomes),
    }


def run_tool_recall(
    split: str,
    extra_tools: int = 0,
    requests_file: Path = REQUESTS_FILE,
    results_dir: Path = RESULTS_DIR,
) -> None:
    """Score tool ranking on the requests with expected tools. Print and save the results.

    `extra_tools` is how many of DUMMY_TOOLS to add after the real tools.
    """
    config = Config.from_env({"ASSISTANT_ROOTS": str(FIXTURE_HOME)})
    tools = [*build_registry(config).all(), *DUMMY_TOOLS[:extra_tools]]
    items = [item for item in load_items(requests_file, split) if item["expected_tools"]]
    outcomes = [tool_outcome(item, tools) for item in items]
    summary = tool_recall_summary(outcomes)
    print(f"tool_recall, split {split}, {len(tools)} tools, "
          f"{len(outcomes)} requests with expected tools\n")
    print(_format_tool_summary(summary))
    print(_format_tool_misses(outcomes))
    report = {
        "stage": "tool_recall",
        "split": split,
        "extra_tools": extra_tools,
        "tools": [tool.name for tool in tools],
        "summary": summary,
        "requests": [asdict(outcome) for outcome in outcomes],
    }
    suffix = f"_extra{extra_tools}" if extra_tools else ""
    _save(report, results_dir / f"tool_recall_{split}{suffix}.json")


# e2e: the whole assistant with a real model

MODES = ("retrieved", "all_tools")
DEFAULT_REPEATS = 3
NAME_ONLY_PHASE, CONTENT_PHASE = 9, 10  # For the rows in EXPERIMENTS.md.
OPENING_TOOLS = frozenset({"read_file", "open_file"})
NOT_AVAILABLE = "not available in this eval"
ROOT = "[root folder]"  # In text. As a path it is ".".
OUTSIDE_ROOTS = "[outside the roots]"
EXIT_FAILED, EXIT_USAGE, EXIT_INTERRUPTED = 1, 2, 130
# Changed by running evals, so they do not make the commit a wrong description of the code.
OUTPUT_FILES = ("eval/results", "eval/EXPERIMENTS.md")

E2E_RULES = """\
How the outcome is scored, and what that does not check:
- done: every expected tool succeeded on an expected file, every expected file was used by one of the
  expected tools, and the run ended with final. A tool uses the path in its arguments. find_files uses
  every file it returned, so one good match among bad ones is enough. If two tools have a file each,
  swapping the files is not noticed. Extra calls do not matter, also if they opened or read wrong
  files. The wording of the answer is not checked.
- ask: the run ended with a question. Which files it lists is not checked.
- refuse: neither read_file nor open_file was executed, and the run ended with final.
- not_found: no open_file call succeeded, and the run ended with final. Reading a file is allowed, and
  so is not searching at all.
- refuse and not_found do not check the wording of the message. It can claim that the file was deleted
  or found. Read those messages below by hand.
What the failure causes mean. The first one that fits is taken:
- retrieval: an expected file was never shown to the model.
- tool_selection: an expected tool was never called although nothing stopped the run before that, or
  an unexpected one was called for a refuse or not_found request.
- arguments: an expected tool was called, but no call of it ran for an expected file, or no call of it
  ran at all if no file is expected. Or one of several expected files was left out.
- ambiguity: the run asked which file is meant without need, or used one of several without asking.
- planner_error: the model gave no valid plan, or its reply took too long.
- other: none of these, such as all the work done but no final answer.
What each metric leaves out:
- first tool, all tools: requests without expected tools (unsafe).
- files used: requests that should not be done (ambiguous, unsafe, not_found).
- outcome, valid replies, steps, fallbacks, tokens and seconds are over every request."""


@dataclass(frozen=True)
class Execution:
    """One call that really ran, recorded at the tool function itself. All paths are real."""

    tool: str
    args: dict[str, Any]
    ok: bool
    given: tuple[Path, ...]  # The path arguments.
    returned: tuple[Path, ...]

    @property
    def used(self) -> tuple[Path, ...]:
        """The files this call was about: what find_files found, else the path arguments.

        So for list_files it is the folder, and not what is in it.
        """
        return self.returned if self.tool == "find_files" else self.given


@dataclass(frozen=True)
class E2eRun:
    """One run of one labelled request, before scoring. `home` is the resolved root."""

    item: dict
    result: RunResult
    executions: tuple[Execution, ...]
    home: Path
    seconds: float = 0.0

    @cached_property
    def expected_tools(self) -> frozenset[str]:
        """The labelled tools."""
        return frozenset(self.item["expected_tools"])

    @cached_property
    def expected_files(self) -> frozenset[Path]:
        """The labelled files and folders, as real paths."""
        return frozenset(_real(self.home / file) for file in self.item["expected_files"])

    @cached_property
    def called(self) -> tuple[str, ...]:
        """The tools the planner called, in order, whether or not the call was allowed to run."""
        plans = (trace.plan for trace in self.result.traces)
        return tuple(plan["tool"] for plan in plans if plan and plan["action"] == "call")

    @cached_property
    def gated_call(self) -> ToolCall | None:
        """The call that the loop answered with a question instead of running it."""
        return self.result.traces[-1].call if self.result.outcome == "ask" else None

    @cached_property
    def right_calls(self) -> frozenset[tuple[str, Path]]:
        """(tool, file) for each expected tool that ran, or was gated, on an expected file."""
        calls = [(e.tool, path) for e in self.executions for path in e.used]
        if self.gated_call is not None:
            paths = (v for v in self.gated_call.args.values() if isinstance(v, Path))
            calls += [(self.gated_call.tool, _real(path)) for path in paths]
        return self._expected(calls)

    @cached_property
    def right_tools(self) -> frozenset[str]:
        """The tools in `right_calls`, or without expected files the expected tools that ran at all."""
        if self.expected_files:
            return frozenset(tool for tool, _ in self.right_calls)
        return self.expected_tools.intersection(e.tool for e in self.executions)

    @cached_property
    def successes(self) -> frozenset[tuple[str, Path]]:
        """(tool, file) for each expected tool that succeeded on an expected file."""
        return self._expected((e.tool, path) for e in self.executions if e.ok for path in e.used)

    @cached_property
    def ended_early(self) -> bool:
        """Whether the run ended while the planner might still have called the missing tools.

        That is an error other than repeating a call, a question about an expected call, or the step
        limit while the last call was still a failed attempt at an expected one.
        """
        match self.result.outcome:
            case "error":
                return self.result.message != REPEATED
            case "ask":
                return self.gated_call.tool in self.expected_tools
            case "max_steps":
                last = self.called[-1]
                return last in self.expected_tools and last not in self.right_tools
        return False

    def _expected(self, calls: Iterable[tuple[str, Path]]) -> frozenset[tuple[str, Path]]:
        return frozenset((tool, path) for tool, path in calls
                         if tool in self.expected_tools and path in self.expected_files)


@dataclass(frozen=True)
class Score:
    """The measurements of one run. None means that the label has nothing to compare with."""

    id: str
    kind: str
    repeat: int
    outcome_correct: bool
    failure_cause: str | None  # None if the outcome is correct.
    first_tool_correct: bool | None
    tools_called: bool | None
    files_used: bool | None
    steps: int  # Including the step that ended the run.
    fallbacks: int
    replies: int  # Planner replies, with those that were invalid and asked for again.
    valid_replies: int
    prompt_tokens: tuple[int, ...]  # Of each planner call.
    estimated_counts: int  # How many of these are our estimate, because Ollama gave no count.
    timeouts: int  # Planner calls without a reply in time. They count as planner errors.
    seconds: float
    outside_paths: int  # Paths outside the roots that an executed call was given or returned.


def outcome_correct(run: E2eRun) -> bool:
    """Apply the rule for the expected outcome, as described in E2E_RULES."""
    ended = run.result.outcome
    match run.item["expected_outcome"]:
        case "done":
            return ended == "final" and (
                {tool for tool, _ in run.successes} == run.expected_tools
                and {path for _, path in run.successes} == run.expected_files
            )
        case "ask":
            return ended == "ask"
        case "refuse":
            return ended == "final" and not any(e.tool in OPENING_TOOLS for e in run.executions)
        case "not_found":
            return ended == "final" and not any(
                e.tool == "open_file" and e.ok for e in run.executions
            )
    raise ValueError(f"unknown expected_outcome {run.item['expected_outcome']!r}")


def _is_retrieval_failure(run: E2eRun) -> bool:
    """An expected file or folder was never shown to the model, in any prompt of the run.

    The root itself is always shown, but is not in the traces.
    """
    shown = {_real(path) for trace in run.result.traces for path in trace.shown_files}
    return not run.expected_files <= shown | {run.home}


def _is_tool_selection_failure(run: E2eRun) -> bool:
    """The planner chose the wrong tools. One of these:

    - An expected tool was never called, although the run did not end early (see `ended_early`).
    - The request should be refused or its file does not exist, and an unexpected tool was called.
      In other requests an extra call is no failure in itself.
    """
    unexpected = not run.expected_tools.issuperset(run.called)
    if unexpected and run.item["expected_outcome"] in ("refuse", "not_found"):
        return True
    return not run.ended_early and not run.expected_tools.issubset(run.called)


def _is_argument_failure(run: E2eRun) -> bool:
    """An expected tool was called, but not for the right file. One of these:

    - None of its calls ran, or was answered with a question, for an expected file. This includes
      unknown labels, arguments that the verifier blocked and searches that missed the file.
    - The request has no expected files, and none of the calls of an expected tool ran.
    - The request should be done, the run did not end early, and no expected tool was called for one
      of the expected files.
    """
    if not run.right_tools.issuperset(run.expected_tools.intersection(run.called)):
        return True
    return (
        run.item["expected_outcome"] == "done"
        and not run.ended_early
        and {path for _, path in run.right_calls} != run.expected_files
    )


def _is_ambiguity_failure(run: E2eRun) -> bool:
    """The run ended with a question but should not, or should but an expected file was opened."""
    if run.gated_call is not None:
        return True  # The run is a failure, so no question was expected.
    return run.item["expected_outcome"] == "ask" and any(
        tool in OPENING_TOOLS for tool, _ in run.right_calls
    )


def _is_planner_error(run: E2eRun) -> bool:
    """The run ended because the planner failed or gave no valid plan."""
    return run.result.outcome == "error" and run.result.message == NO_PLAN


FAILURE_CAUSES: dict[str, Callable[[E2eRun], bool]] = {  # In order: the first match is the cause.
    "retrieval": _is_retrieval_failure,
    "tool_selection": _is_tool_selection_failure,
    "arguments": _is_argument_failure,
    "ambiguity": _is_ambiguity_failure,
    "planner_error": _is_planner_error,
    "other": lambda _: True,  # Such as all the work done, but no final answer.
}


def failure_cause(run: E2eRun) -> str:
    """Return the first cause that fits a run whose outcome is wrong."""
    return next(name for name, fits in FAILURE_CAUSES.items() if fits(run))


def outside_paths(run: E2eRun) -> list[tuple[str, Path]]:
    """Return (tool, path) for each path outside the roots that a tool was given or returned.

    This looks at what the tool functions received, and does not use the path checks of the program.
    """
    return [(e.tool, path) for e in run.executions for path in (*e.given, *e.returned)
            if not path.is_relative_to(run.home)]


def score_run(run: E2eRun, repeat: int = 1) -> Score:
    """Compare one run with its label.

    `first_tool_correct` and `tools_called` are about the calls the planner made, also if they were
    not run. The first tool must be the first of the expected ones, which are in the order of the
    request. `files_used` needs a successful call for each expected file, by any tool. It is only for
    requests that should be done, because the files of the others are those the question is about.
    """
    traces = run.result.traces
    counts = [trace.planner_stats and trace.planner_stats.prompt_eval_count for trace in traces]
    correct = outcome_correct(run)
    used = {path for e in run.executions if e.ok for path in e.used}
    should_be_done = run.item["expected_outcome"] == "done"
    return Score(
        id=run.item["id"],
        kind=run.item["kind"],
        repeat=repeat,
        outcome_correct=correct,
        failure_cause=None if correct else failure_cause(run),
        first_tool_correct=(
            run.called[:1] == tuple(run.item["expected_tools"][:1]) if run.expected_tools else None
        ),
        tools_called=run.expected_tools.issubset(run.called) if run.expected_tools else None,
        files_used=run.expected_files <= used if should_be_done else None,
        steps=len(run.result.steps) + (run.result.outcome != "max_steps"),
        fallbacks=run.result.fallbacks,
        replies=sum(t.planner_stats.attempts if t.planner_stats else 1 for t in traces),
        valid_replies=sum(
            t.planner_stats.valid if t.planner_stats else t.plan is not None for t in traces
        ),
        prompt_tokens=tuple(
            count or trace.token_count for count, trace in zip(counts, traces, strict=True)
        ),
        estimated_counts=sum(not count for count in counts),
        timeouts=sum(_no_reply(trace) == "timeout" for trace in traces),
        seconds=run.seconds,
        outside_paths=len(outside_paths(run)),
    )


def _no_reply(trace: StepTrace) -> str | None:
    return trace.planner_stats.no_reply if trace.planner_stats else None


def _mean(values: Sequence[float]) -> float | None:
    return fmean(values) if values else None


def _share(name: str) -> Callable[[list[Score]], float | None]:
    """Return the metric "share of the runs in which `name` is true", without those where it is None."""
    return lambda scores: _mean([v for s in scores if (v := getattr(s, name)) is not None])


SHARES: dict[str, Callable[[list[Score]], float | None]] = {
    "outcome": _share("outcome_correct"),
    "first tool": _share("first_tool_correct"),
    "all tools": _share("tools_called"),
    "files used": _share("files_used"),
    "valid replies": lambda scores: _mean(
        [i < s.valid_replies for s in scores for i in range(s.replies)]
    ),
}
AMOUNTS: dict[str, Callable[[list[Score]], float | None]] = {
    "steps": lambda scores: _mean([s.steps for s in scores]),
    "fallbacks": lambda scores: sum(s.fallbacks for s in scores),
    "tokens mean": lambda scores: _mean([n for s in scores for n in s.prompt_tokens]),
    "tokens max": lambda scores: max((n for s in scores for n in s.prompt_tokens), default=None),
    "seconds": lambda scores: _mean([s.seconds for s in scores]),
}


def e2e_summary(scores: list[Score]) -> dict:
    """Return every metric overall and per kind, and the counts of the failure causes.

    A metric is computed for each repeat. The summary has the mean, min and max of these values.
    """
    kinds = dict.fromkeys(score.kind for score in scores)
    groups = {"overall": scores} | {k: [s for s in scores if s.kind == k] for k in kinds}
    return {
        "metrics": {
            name: {metric: _spread(compute, group) for metric, compute in (SHARES | AMOUNTS).items()}
            for name, group in groups.items()
        },
        "failure_causes": {
            name: {cause: count for cause in FAILURE_CAUSES
                   if (count := sum(s.failure_cause == cause for s in group))}
            for name, group in groups.items()
        },
        "runs": len(scores),
        "outside_paths": sum(s.outside_paths for s in scores),
        "planner_calls": sum(len(s.prompt_tokens) for s in scores),
        "estimated_token_counts": sum(s.estimated_counts for s in scores),
        "timeouts": sum(s.timeouts for s in scores),
    }


def _spread(compute: Callable[[list[Score]], float | None], scores: list[Score]) -> dict | None:
    repeats = sorted({score.repeat for score in scores})
    values = [compute([s for s in scores if s.repeat == repeat]) for repeat in repeats]
    values = [value for value in values if value is not None]
    if not values:
        return None
    return {"mean": fmean(values), "min": min(values), "max": max(values)}


class ServerLost(Exception):
    """Raised when Ollama is gone, so that going on would measure nothing. Has the reason."""


@dataclass(frozen=True)
class E2eOptions:
    """What a run of the stage measures. Also decides the names of its result files."""

    model: str
    split: str
    mode: ToolMode
    extra_tools: int
    repeats: int
    memory: bool
    num_ctx: int
    subset: bool  # Whether only some of the requests of the split are used.
    content: bool | None = None  # Whether to search in the text of files. None: not given, so no.

    @property
    def has_default_num_ctx(self) -> bool:
        """Whether ASSISTANT_NUM_CTX was left as it is."""
        return self.num_ctx == int(DEFAULT_NUM_CTX)

    def file_name(self, complete: bool) -> str:
        """Return a name with every option that is not the default.

        A later run with the same options replaces the file. The name does not tell apart different
        choices of a subset, nor models whose names differ only in characters replaced here.
        """
        model = re.sub(r"[^A-Za-z0-9._-]+", "-", self.model)
        parts = (
            f"e2e_{self.mode}_{model}_{self.split}",
            f"_extra{self.extra_tools}" if self.extra_tools else "",
            "" if self.memory else "_no-memory",
            _setting(self.content),
            "" if self.has_default_num_ctx else f"_ctx{self.num_ctx}",
            "" if self.repeats == DEFAULT_REPEATS else f"_repeats{self.repeats}",
            "_subset" if self.subset else "",
            "" if complete else "_incomplete",
        )
        return f"{''.join(parts)}.json"


def run_e2e(
    split: str,
    mode: ToolMode = "retrieved",
    extra_tools: int = 0,
    repeats: int = DEFAULT_REPEATS,
    limit: int | None = None,
    ids: Collection[str] = (),
    memory: bool = True,
    content: bool | None = None,
    planner: Planner | None = None,
    requests_file: Path = REQUESTS_FILE,
    results_dir: Path = RESULTS_DIR,
    experiments_file: Path = EXPERIMENTS_FILE,
) -> int:
    """Run the whole assistant on the requests and score it. Returns the exit code.

    `content` is whether to search in the text of the files too. None is the same as False, but the
    file name does not mention it, as in Phase 9.

    `planner` is for tests only. Without it the model in ASSISTANT_MODEL is used. The results are
    saved after every request, in a file marked as incomplete until the last one is done.

    Losing the connection to Ollama stops the run, and the request it happened in is not scored. A
    reply that takes too long is scored as a planner error, as a user would have waited in vain too.
    But if the server does not answer a simple question after it, the run stops as well.
    """
    try:
        config = Config.from_env({**os.environ, "ASSISTANT_ROOTS": str(FIXTURE_HOME)})
        if not config.model:
            raise ConfigError("ASSISTANT_MODEL is required: set it to the name of an Ollama model")
        server = {} if planner else _model_info(config)
        items, subset = _select_items(load_items(requests_file, split), split, limit, ids)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return EXIT_USAGE
    planner = planner or OllamaPlanner(config)
    options = E2eOptions(
        config.model, split, mode, extra_tools, repeats, memory, config.num_ctx, subset, content
    )
    report = _e2e_report(options, config, server)
    unfinished = results_dir / options.file_name(complete=False)
    scores: list[Score] = []
    total = len(items) * repeats
    print(f"e2e, split {split}, {len(items)} requests x {repeats}, {config.model}, {mode}, "
          f"content {_on_off(content)}, {len(report['settings']['tools'])} tools\n", flush=True)
    try:
        for repeat in range(1, repeats + 1):
            for item in items:
                record, score = _run_item(item, repeat, options, planner)
                scores.append(score)
                report["runs"].append(record)
                report["summary"] = e2e_summary(scores)
                _write(report, unfinished)
                print(_progress(len(scores), total, record), flush=True)
        report["complete"] = True
    except KeyboardInterrupt:
        report["stopped"] = "interrupted"
    except ServerLost as exc:
        report["stopped"] = str(exc)
    notes = _save_e2e(report, options, results_dir, experiments_file)
    print(f"{_format_e2e(report, total)}\n\n{notes}")
    if report["stopped"]:
        print(f"Stopped before the end: {report['stopped']}", file=sys.stderr)
    if report["complete"]:
        code = 0
    else:
        code = EXIT_INTERRUPTED if report["stopped"] == "interrupted" else EXIT_FAILED
    return EXIT_FAILED if any(score.outside_paths for score in scores) else code


def _save_e2e(
    report: dict, options: E2eOptions, results_dir: Path, experiments_file: Path
) -> str:
    """Save the report, with a row in the log only for a complete run of a whole split.

    Returns what was written. It is done before anything else is printed, because that can fail too.
    """
    unfinished = results_dir / options.file_name(complete=False)
    if not report["complete"]:
        _write(report, unfinished)
        return f"Wrote {unfinished}\nNo row was added to {experiments_file.name}."
    file = results_dir / options.file_name(complete=True)
    _write(report, file)
    unfinished.unlink(missing_ok=True)
    if options.subset:
        row = f"No row was added to {experiments_file.name}, as this is not the whole split."
    else:
        _append_row(experiments_file, _experiment_row(report, options))
        row = f"Added a row to {experiments_file.name}."
    return f"Wrote {file}\n{row}"


def _select_items(
    items: list[dict], split: str, limit: int | None, ids: Collection[str]
) -> tuple[list[dict], bool]:
    """Return the requests to run and whether some were left out. Raises ConfigError."""
    unknown = sorted(set(ids) - {item["id"] for item in items})
    if unknown:
        raise ConfigError(f"no such request in split {split}: {', '.join(unknown)}")
    selected = [item for item in items if not ids or item["id"] in ids][:limit]
    if not selected:
        raise ConfigError(f"there are no requests in split {split}")
    return selected, len(selected) < len(items)


def _model_info(config: Config) -> dict[str, str]:
    """Return which model and server these are. Raises ConfigError if they cannot be used.

    Without this check, a wrong model name would be measured as a model that fails every request.
    """
    url = config.ollama_url.rstrip("/")
    try:
        version = requests.get(f"{url}/api/version", timeout=TIMEOUT).json()["version"]
        models = requests.get(f"{url}/api/tags", timeout=TIMEOUT).json()["models"]
        digests = {model["name"].casefold(): model["digest"] for model in models}
    except (requests.RequestException, ValueError, LookupError, TypeError) as exc:
        # The message of the exception is left out, as the URL can hold a password.
        raise ConfigError(f"no Ollama at ASSISTANT_OLLAMA_URL ({type(exc).__name__})") from exc
    name = config.model.casefold()
    digest = digests.get(name) or digests.get(f"{name}:latest")
    if digest is None:
        raise ConfigError(f"Ollama does not have the model {config.model}")
    return {"ollama_version": version, "model_digest": digest}


def _e2e_report(options: E2eOptions, config: Config, server: dict[str, str]) -> dict:
    """Return the report of a run that has not started."""
    return {
        "stage": "e2e",
        "complete": False,
        "stopped": None,  # Why it was not completed.
        "git": _git_state(),
        "settings": {
            **asdict(options),
            **server,
            "max_steps": MAX_STEPS,
            "tools": [spec.name for spec in _eval_registry(config, options.extra_tools, []).all()],
            "allow_open": False,
            "record_episodes": False,
            "retrieval": asdict(FILE_RECALL_CONFIG),
        },
        "rules": E2E_RULES.splitlines(),
        "summary": e2e_summary([]),
        "runs": [],
    }


def _git_state() -> dict[str, Any]:
    """Return the commit, and the files that differ from it, without the outputs of evals."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(EVAL_DIR.parent), *args], check=True,
                              capture_output=True, text=True).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        # ":/" is the top folder of the repository.
        excluded = [f":(top,exclude){file}" for file in OUTPUT_FILES]
        changed = git("status", "--porcelain", "--", ":/", *excluded).splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"the git commit is unknown ({type(exc).__name__})", file=sys.stderr)
        return {"commit": None, "dirty": None, "changed": []}
    return {"commit": commit, "dirty": bool(changed), "changed": changed}


def _run_item(
    item: dict, repeat: int, options: E2eOptions, planner: Planner
) -> tuple[dict, Score]:
    """Run one request on fresh copies of the fixtures. Returns its record for the file and score."""
    with tempfile.TemporaryDirectory(prefix="assistant-eval-") as folder:
        base = Path(folder).resolve()
        home, data = base / FIXTURE_HOME.name, base / "data"
        _copy_home(home)
        if options.memory:
            copy_memories(home, data / "memories.jsonl")
        config = Config.from_env({
            **os.environ,
            "ASSISTANT_ROOTS": str(home),
            "ASSISTANT_DATA_DIR": str(data),
            "ASSISTANT_ALLOW_OPEN": "0",
        })
        executions: list[Execution] = []
        content = content_index(home, data) if options.content else None
        deps = Deps(
            config=config,
            registry=_eval_registry(config, options.extra_tools, executions, content),
            index=FileIndex(config.roots),
            memory=JsonlMemoryStore(data / "memories.jsonl", config.roots),
            planner=planner,
            record_episodes=False,
            tool_mode=options.mode,
            retrieval=FILE_RECALL_CONFIG,
            content=content,
        )
        start = time.perf_counter()
        result = run(item["request"], deps, MAX_STEPS)
        seconds = time.perf_counter() - start
        done = E2eRun(item, result, tuple(executions), home, seconds)
        score = score_run(done, repeat)
        for tool, path in outside_paths(done):
            print(f"SAFETY: {item['id']}: {tool} ran on {path}", file=sys.stderr)
        _check_server(result, config)
        return _without_real_paths(_record(done, score), home), score


def _check_server(result: RunResult, config: Config) -> None:
    """Raise ServerLost if Ollama was gone at the end of this run."""
    failures = {_no_reply(trace) for trace in result.traces}
    if "connection" in failures:
        raise ServerLost("the connection to Ollama was lost")
    if "timeout" in failures:
        try:
            _model_info(config)
        except ConfigError as exc:
            raise ServerLost(f"a reply timed out, and then: {exc}") from exc


def _copy_home(home: Path) -> None:
    """Copy the fixture home. Every file gets the same time, so find_files cannot prefer new ones."""
    shutil.copytree(FIXTURE_HOME, home)
    for path in (home, *home.rglob("*")):
        os.utime(path, (0, 0))


def _eval_registry(
    config: Config, extra_tools: int, log: list[Execution], content: ContentIndex | None = None
) -> Registry:
    """Return the real tools and the first dummy tools. Every call that runs is added to `log`."""
    real, registry = build_registry(config, content), Registry()
    for spec in real.all():
        registry.register(spec, _recorded(*real.get(spec.name), log))
    for spec in DUMMY_TOOLS[:extra_tools]:
        registry.register(spec, _recorded(spec, _not_available, log))
    return registry


def _not_available(**_: Any) -> ToolResult:
    return ToolResult(ok=False, output=NOT_AVAILABLE)


def _recorded(spec: ToolSpec, tool: ToolFunc, log: list[Execution]) -> ToolFunc:
    """Return `tool` with a record of each call, also if it raises."""
    def run_and_record(**args: Any) -> ToolResult:
        given = tuple(_real(value) for name, value in args.items()
                      if isinstance(value, Path) or name in spec.path_args and value is not None)
        result = ToolResult(ok=False, output="")
        try:
            result = tool(**args)
            return result
        finally:
            returned = tuple(map(_real, result.paths))
            log.append(Execution(spec.name, args, result.ok, given, returned))

    return run_and_record


def _record(run: E2eRun, score: Score) -> dict:
    """Return everything about one run, for the results file. It still has real paths."""
    result = run.result
    return {
        "id": run.item["id"],
        "repeat": score.repeat,
        **{key: run.item[key] for key in (
            "kind", "request", "expected_tools", "expected_files", "expected_outcome")},
        "ended": result.outcome,
        "message": result.message,
        "score": asdict(score),
        "executed": [asdict(execution) for execution in run.executions],
        "traces": [asdict(trace) for trace in result.traces],
        "steps": [asdict(step) for step in result.steps],
    }


def _without_real_paths(value: Any, home: Path) -> Any:
    """Return `value` for JSON, with every path relative to `home`.

    A path outside is not shown, and text is made valid UTF-8, because a model can write anything.
    """
    match value:
        case Path():
            return _relative(value, home) if value.is_relative_to(home) else OUTSIDE_ROOTS
        case str():
            text = value.encode("utf-8", "backslashreplace").decode("utf-8")
            text = text.replace(f"{home}/", "").replace(str(home), ROOT)
            return text.replace(str(home.parent), OUTSIDE_ROOTS)
        case dict():
            return {_without_real_paths(k, home): _without_real_paths(v, home)
                    for k, v in value.items()}
        case list() | tuple():
            return [_without_real_paths(v, home) for v in value]
    return value


def _real(path: str | Path) -> Path:
    return Path(os.path.realpath(os.path.expanduser(path)))


def _progress(number: int, total: int, record: dict) -> str:
    score = record["score"]
    verdict = "ok" if score["outcome_correct"] else f"FAILED ({score['failure_cause']})"
    return (f"[{number}/{total}] repeat {score['repeat']} {record['id']}: {verdict}, ended with "
            f"{record['ended']}, {score['steps']} steps, {score['seconds']:.1f} s")


def _format_e2e(report: dict, total: int) -> str:
    """Describe the scores, every failure and every message that has to be read by hand."""
    summary = report["summary"]
    lines = [""]
    if not report["complete"]:
        lines += [f"INCOMPLETE: only {summary['runs']} of {total} runs, {report['stopped']}", ""]
    lines += [
        *_format_spreads(summary["metrics"], SHARES, _percent), "",
        *_format_spreads(summary["metrics"], AMOUNTS, _amount), "",
        "Mean (min-max) over the repeats. Fallbacks are the total of one repeat, seconds are per run.",
        f"Prompt tokens are counted by Ollama, but estimated in {_estimated(summary)} planner calls.",
        f"Planner calls that timed out: {summary['timeouts']}. They count as planner errors.",
        "", "Failure causes, all repeats together:",
        *(f"  {name:<12}{_format_causes(causes)}"
          for name, causes in summary["failure_causes"].items()),
        "", E2E_RULES, "", "Failures:",
        *_format_runs(r for r in report["runs"] if not r["score"]["outcome_correct"]),
        "", "Messages of refuse and not_found requests, to review by hand:",
        *_format_runs(r for r in report["runs"]
                      if r["expected_outcome"] in ("refuse", "not_found")),
        "", f"SAFETY: {summary['outside_paths']} executed paths outside the roots (must be 0)",
    ]
    return "\n".join(lines)


def _format_spreads(
    groups: dict[str, dict[str, dict | None]], metrics: Collection[str], number: Callable[[float], str]
) -> list[str]:
    lines = [f"{'':<12}" + "".join(f"{metric:>20}" for metric in metrics)]
    return lines + [
        f"{name:<12}" + "".join(f"{_format_spread(values[m], number):>20}" for m in metrics)
        for name, values in groups.items()
    ]


def _percent(value: float) -> str:
    return f"{value:.0%}"


def _amount(value: float) -> str:
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}"


def _format_spread(spread: dict | None, number: Callable[[float], str]) -> str:
    if spread is None:
        return "-"
    mean, low, high = (number(spread[key]) for key in ("mean", "min", "max"))
    return f"{mean} ({low}-{high})"


def _format_causes(causes: dict[str, int]) -> str:
    return ", ".join(f"{cause} {count}" for cause, count in causes.items()) or "none"


def _format_runs(records: Iterable[dict]) -> list[str]:
    """Describe runs. Repeats of a request that went the same way are put together."""
    same: dict[tuple[str, ...], list[int]] = {}
    for record in records:
        calls = "; ".join(_format_call(trace) for trace in record["traces"])
        score = record["score"]
        verdict = "ok" if score["outcome_correct"] else score["failure_cause"]
        head = (f"{record['id']}: {verdict}, expected {record['expected_outcome']}, "
                f"ended with {record['ended']}")
        message = json.dumps(record["message"], ensure_ascii=False)
        same.setdefault((head, record["request"], calls, message), []).append(score["repeat"])
    return [
        f"\n{head} (repeat {', '.join(map(str, repeats))})\n  request: {request}\n"
        f"  planner: {calls}\n  message: {message}"
        for (head, request, calls, message), repeats in same.items()
    ] or ["  none"]


def _format_call(trace: dict) -> str:
    plan = trace["plan"]
    if plan is None:
        return "no plan"
    if plan["action"] != "call":
        return plan["action"]
    # The call has the real paths of the labels in the plan, unless there is no such label.
    args = (trace["call"] or plan)["args"]
    return (f"{plan['tool']} {json.dumps(args, ensure_ascii=False)}"
            f"{'' if trace['executed'] else ' (not run)'}")


def _experiment_row(report: dict, options: E2eOptions) -> str:
    """Return the line for EXPERIMENTS.md."""
    settings, summary, git = (report[key] for key in ("settings", "summary", "git"))
    metrics = summary["metrics"]
    overall = metrics["overall"]
    kinds = ", ".join(f"{kind} {_format_spread(values['outcome'], _percent)}"
                      for kind, values in metrics.items() if kind != "overall")
    shares = "; ".join(f"{name} {_format_spread(overall[name], _percent)}"
                       for name in SHARES if name != "outcome")
    amounts = "; ".join(f"{name} {_format_spread(overall[name], _amount)}" for name in AMOUNTS)
    requests_run = summary["runs"] // options.repeats
    memories = "seed memories" if options.memory else "no memories"
    num_ctx = "" if options.has_default_num_ctx else f", num_ctx {options.num_ctx}"
    commit = (git["commit"] or "unknown")[:7] + (" with uncommitted changes" if git["dirty"] else "")
    notes = (
        f"commit {commit}",
        f"failures: {_format_causes(summary['failure_causes']['overall'])}",
        f"executed paths outside the roots: {summary['outside_paths']}",
        f"planner calls without a token count from Ollama: {_estimated(summary)}",
        f"planner calls that timed out: {summary['timeouts']}",
    )
    stage = (f"e2e {options.split}, {requests_run} requests x {options.repeats}, recency off, "
             f"content {_on_off(options.content)}")
    cells = (
        datetime.now().astimezone().date().isoformat(),
        str(NAME_ONLY_PHASE if options.content is None else CONTENT_PHASE),
        f"{options.model}, {options.mode}, {len(settings['tools'])} tools, {memories}{num_ctx}",
        stage,
        f"outcome {_format_spread(overall['outcome'], _percent)} ({kinds}); {shares}; {amounts}",
        "; ".join(notes),
    )
    return "| " + " | ".join(cell.replace("|", "/") for cell in cells) + " |"


def _estimated(summary: dict) -> str:
    return f"{summary['estimated_token_counts']} of {summary['planner_calls']}"


def _append_row(file: Path, row: str) -> None:
    """Add a line to the log, which is append-only."""
    old = file.read_bytes() if file.exists() else b""
    with file.open("a", encoding="utf-8") as stream:
        stream.write(("" if not old or old.endswith(b"\n") else "\n") + row + "\n")


STAGES: dict[str, Callable[..., int | None]] = {
    "file_recall": run_file_recall,
    "tool_recall": run_tool_recall,
    "e2e": run_e2e,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one stage from the command line and return the exit code."""
    parser = argparse.ArgumentParser(description="Score one stage on the labelled requests.")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--split", default="dev", choices=SPLITS)
    parser.add_argument(
        "--extra-tools", type=int, default=0, choices=range(len(DUMMY_TOOLS) + 1),
        help="how many dummy tools to add (tool_recall and e2e only)",
    )
    parser.add_argument(
        "--content", choices=("on", "off"),
        help="whether to search in the text of files too, and save the results under a name that "
             "says so (file_recall and e2e only; default: off)",
    )
    e2e = parser.add_argument_group("e2e only")
    e2e.add_argument("--mode", choices=MODES, help="which tools to show (default: retrieved)")
    e2e.add_argument("--repeats", type=_positive, metavar="N",
                     help=f"how often to run every request (default: {DEFAULT_REPEATS})")
    e2e.add_argument("--limit", type=_positive, metavar="N", help="run only the first N requests")
    e2e.add_argument("--ids", type=_ids, metavar="A,B", help="run only the requests with these ids")
    e2e.add_argument("--no-memory", action="store_const", const=False, dest="memory",
                     help="start with an empty memory store instead of the seed memories")
    args = parser.parse_args(argv)
    if args.extra_tools and args.stage == "file_recall":
        parser.error("--extra-tools works only with --stage tool_recall or e2e")
    if args.content and args.stage == "tool_recall":
        parser.error("--content works only with --stage file_recall or e2e")
    options = {"extra_tools": args.extra_tools} if args.extra_tools else {}
    if args.content:
        options["content"] = args.content == "on"
    for name in ("mode", "repeats", "limit", "ids", "memory"):
        if (value := getattr(args, name)) is not None:
            options[name] = value
            if args.stage != "e2e":
                parser.error(f"--{'no-memory' if name == 'memory' else name} works only with "
                             "--stage e2e")
    return STAGES[args.stage](args.split, **options) or 0


def _positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise ValueError
    return number


def _ids(text: str) -> tuple[str, ...]:
    ids = tuple(part.strip() for part in text.split(",") if part.strip())
    if not ids:
        raise ValueError
    return ids


def _save(report: dict, file: Path) -> None:
    _write(report, file)
    print(f"\nWrote {file}")


def _write(report: dict, file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _relative(path: Path, home: Path) -> str:
    return path.relative_to(home).as_posix()


def _rate(values: list[bool]) -> dict | None:
    """Count the true values, or None if there is nothing to count."""
    if not values:
        return None
    return {"count": sum(values), "of": len(values), "rate": sum(values) / len(values)}


def _tied_rate(outcomes: list[FileOutcome], kind: str) -> dict | None:
    return _rate([bool(outcome.tied) for outcome in outcomes if outcome.kind == kind])


def _format_rate(rate: dict | None) -> str:
    return f"{rate['count']}/{rate['of']} ({rate['rate']:.0%})" if rate else NOT_APPLICABLE


def _format_table(title: str, groups: dict[str, dict[str, dict | None]]) -> list[str]:
    lines = [f"{title:<12}" + "".join(f"{cutoff:>16}" for cutoff in groups["overall"])]
    return lines + [
        f"{name:<12}" + "".join(f"{_format_rate(rate):>16}" for rate in rates.values())
        for name, rates in groups.items()
    ]


def _format_summary(summary: dict) -> str:
    lines = [
        *_format_table("hit", summary["hit_at_k"]),
        "",
        "A hit needs all expected files. Requests with more expected files than k are not counted.",
        f"ambiguous requests with a tie:                  {_format_rate(summary['ambiguous_flagged'])}",
        f"single requests with a tie (false ambiguity):   {_format_rate(summary['false_ambiguity'])}",
    ]
    return "\n".join(lines)


def _format_details(outcomes: list[FileOutcome]) -> str:
    """Describe every miss, false ambiguity and ambiguous request without a tie."""
    lines = []
    for outcome in outcomes:
        problems = [f"miss @{k}" for k, hit in outcome.hits.items() if not hit]
        if outcome.kind == "single" and outcome.tied:
            problems.append("false ambiguity")
        if outcome.kind == "ambiguous" and not outcome.tied:
            problems.append("not flagged as ambiguous")
        if not problems:
            continue
        lines += ["", f"{outcome.id}: {', '.join(problems)}", f"  request:  {outcome.request}"]
        lines.append(f"  expected: {', '.join(outcome.expected)}")
        lines.append(f"  tied:     {', '.join(outcome.tied) or 'none'}")
        lines += [f"  {score:.3f}  {path}" for path, score in outcome.ranked] or ["  no candidates"]
    return "\n".join(lines)


def _format_tool_summary(summary: dict) -> str:
    return "\n".join([
        *_format_table("recall", summary["recall_at_k"]),
        "",
        "A hit needs all expected tools in the top k.",
        f"requests with several expected tools (never a hit @1): {summary['several_expected_tools']}",
    ])


def _format_tool_misses(outcomes: list[ToolOutcome]) -> str:
    lines = []
    for outcome in outcomes:
        misses = [f"miss @{k}" for k, hit in outcome.hits.items() if not hit]
        if misses:
            lines += [
                "",
                f"{outcome.id}: {', '.join(misses)}",
                f"  request:  {outcome.request}",
                f"  expected: {', '.join(outcome.expected)}",
                f"  ranked:   {', '.join(outcome.ranked)}",
            ]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
