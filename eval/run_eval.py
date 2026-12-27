"""Eval runner that scores each stage on labelled requests.

Run `python eval/run_eval.py --stage file_recall`, or `--stage tool_recall`. It prints the scores and
every miss, and writes them to eval/results/.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from assistant.config import Config
from assistant.context.file_retrieval import (
    DEFAULT_RETRIEVAL,
    FileIndex,
    RetrievalConfig,
    candidate_files,
)
from assistant.context.tool_retrieval import rank_tools
from assistant.paths import ensure_inside_roots
from assistant.tools.registry import build_registry
from assistant.types import ToolSpec

EVAL_DIR = Path(__file__).resolve().parent
REQUESTS_FILE = EVAL_DIR / "requests.json"
FIXTURES_DIR = EVAL_DIR / "fixtures"
FIXTURE_HOME = FIXTURES_DIR / "home"
FIXTURE_MEMORIES = FIXTURES_DIR / "memories.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

SPLITS = ("dev", "test", "all")
CUTOFFS = (1, 3, 5)
TOOL_CUTOFFS = (1, 2, 3)
NOT_APPLICABLE = "not applicable"
# Git does not preserve modification times, so the recency boost would be random here.
FILE_RECALL_CONFIG = replace(DEFAULT_RETRIEVAL, recency_weight=0.0)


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


# Specs only, to see how tool selection copes with more tools than the assistant has.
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


def file_outcome(item: dict, index: FileIndex, home: Path, config: RetrievalConfig) -> FileOutcome:
    """Rank the files for one request and compare them with its label."""
    retrieval = candidate_files(item["request"], index, k=max(CUTOFFS), config=config)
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
) -> None:
    """Score file retrieval on the requests with expected files. Print and save the results."""
    home = home.resolve()
    index = FileIndex([home])
    items = [item for item in load_items(requests_file, split) if item["expected_files"]]
    outcomes = [file_outcome(item, index, home, config) for item in items]
    summary = file_recall_summary(outcomes)
    print(f"file_recall, split {split}, {len(outcomes)} requests with expected files\n")
    print(_format_summary(summary))
    print(_format_details(outcomes))
    report = {
        "stage": "file_recall",
        "split": split,
        "config": asdict(config),
        "summary": summary,
        "requests": [asdict(outcome) for outcome in outcomes],
    }
    _save(report, results_dir / f"file_recall_{split}.json")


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


STAGES: dict[str, Callable[..., None]] = {
    "file_recall": run_file_recall,
    "tool_recall": run_tool_recall,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one stage from the command line."""
    parser = argparse.ArgumentParser(description="Score one stage on the labelled requests.")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--split", default="dev", choices=SPLITS)
    parser.add_argument(
        "--extra-tools", type=int, default=0, choices=range(len(DUMMY_TOOLS) + 1),
        help="how many dummy tools to add (tool_recall only)",
    )
    args = parser.parse_args(argv)
    if args.extra_tools and args.stage != "tool_recall":
        parser.error("--extra-tools works only with --stage tool_recall")
    options = {"extra_tools": args.extra_tools} if args.extra_tools else {}
    STAGES[args.stage](args.split, **options)
    return 0


def _save(report: dict, file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {file}")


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
