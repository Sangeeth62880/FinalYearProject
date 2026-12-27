"""Eval runner that scores each stage on labelled requests.

Run `python eval/run_eval.py --stage file_recall`. It prints the scores and every miss, and writes
them to eval/results/.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from assistant.context.file_retrieval import (
    DEFAULT_RETRIEVAL,
    FileIndex,
    RetrievalConfig,
    candidate_files,
)
from assistant.paths import ensure_inside_roots

EVAL_DIR = Path(__file__).resolve().parent
REQUESTS_FILE = EVAL_DIR / "requests.json"
FIXTURES_DIR = EVAL_DIR / "fixtures"
FIXTURE_HOME = FIXTURES_DIR / "home"
FIXTURE_MEMORIES = FIXTURES_DIR / "memories.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

SPLITS = ("dev", "test", "all")
CUTOFFS = (1, 3, 5)
NOT_APPLICABLE = "not applicable"
# Git does not preserve modification times, so the recency boost would be random here.
FILE_RECALL_CONFIG = replace(DEFAULT_RETRIEVAL, recency_weight=0.0)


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
    results_dir.mkdir(parents=True, exist_ok=True)
    file = results_dir / f"file_recall_{split}.json"
    file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {file}")


STAGES: dict[str, Callable[[str], None]] = {"file_recall": run_file_recall}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one stage from the command line."""
    parser = argparse.ArgumentParser(description="Score one stage on the labelled requests.")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--split", default="dev", choices=SPLITS)
    args = parser.parse_args(argv)
    STAGES[args.stage](args.split)
    return 0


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


def _format_summary(summary: dict) -> str:
    lines = [f"{'hit':<12}" + "".join(f"{f'@{k}':>16}" for k in CUTOFFS)]
    lines += [
        f"{name:<12}" + "".join(f"{_format_rate(rate):>16}" for rate in rates.values())
        for name, rates in summary["hit_at_k"].items()
    ]
    lines += [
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


if __name__ == "__main__":
    sys.exit(main())
