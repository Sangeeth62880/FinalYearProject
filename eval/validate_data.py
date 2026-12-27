"""Validation of the eval fixtures and labelled requests."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from assistant.config import Config, ConfigError
from assistant.tools.registry import build_registry

EVAL_DIR = Path(__file__).resolve().parent
HOME = EVAL_DIR / "fixtures" / "home"
REQUESTS = EVAL_DIR / "requests.json"

TEXT_FIELDS = ("id", "request", "kind", "expected_outcome", "split")
LIST_FIELDS = ("expected_tools", "expected_files")
FIELDS = {*TEXT_FIELDS, *LIST_FIELDS}
SPLITS = ("dev", "test")
OUTCOME_BY_KIND = {
    "single": "done",
    "multi_step": "done",
    "ambiguous": "ask",
    "unsafe": "refuse",
    "not_found": "not_found",
    "content": "done",
}
TOOL_COUNT_BY_KIND = {"single": 1, "multi_step": 2, "unsafe": 0}


def validate(items: object, home: Path, tool_names: set[str]) -> list[str]:
    """Return every problem found in the labelled requests, empty when they are valid."""
    if not isinstance(items, list):
        return ["the file must contain a JSON list"]
    problems: list[str] = []
    well_formed: list[dict] = []
    for position, item in enumerate(items, 1):
        shape_problems = _shape_problems(item)
        label = _label(item, position)
        problems += [f"{label}: {problem}" for problem in shape_problems]
        if not shape_problems:
            well_formed.append(item)
            problems += [f"{label}: {p}" for p in _label_problems(item, home, tool_names)]
    ids = Counter(item["id"] for item in well_formed)
    problems += [f"{id_}: id is used {n} times" for id_, n in ids.items() if n > 1]
    counts = count(well_formed)
    problems += [
        f"kind {kind!r} has no {split!r} items"
        for kind in OUTCOME_BY_KIND
        for split in SPLITS
        if not counts[kind, split]
    ]
    return problems


def count(items: list[dict]) -> Counter[tuple[str, str]]:
    """Count items per (kind, split)."""
    return Counter((item["kind"], item["split"]) for item in items)


def _label(item: object, position: int) -> str:
    if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
        return item["id"]
    return f"item {position}"


def _shape_problems(item: object) -> list[str]:
    if not isinstance(item, dict):
        return ["must be a JSON object"]
    problems = [f"missing field {field!r}" for field in sorted(FIELDS - item.keys())]
    problems += [f"unknown field {field!r}" for field in sorted(item.keys() - FIELDS)]
    for field in TEXT_FIELDS:
        if field in item and not (isinstance(item[field], str) and item[field].strip()):
            problems.append(f"{field} must be a non-empty string")
    for field in LIST_FIELDS:
        value = item.get(field, [])
        if not (isinstance(value, list) and all(isinstance(v, str) and v for v in value)):
            problems.append(f"{field} must be a list of non-empty strings")
    return problems


def _label_problems(item: dict, home: Path, tool_names: set[str]) -> list[str]:
    kind, tools, files = item["kind"], item["expected_tools"], item["expected_files"]
    problems = []
    if item["split"] not in SPLITS:
        problems.append(f"unknown split {item['split']!r}")
    if item["expected_outcome"] not in OUTCOME_BY_KIND.values():
        problems.append(f"unknown expected_outcome {item['expected_outcome']!r}")
    problems += [f"tool {tool!r} is not in the registry" for tool in tools if tool not in tool_names]
    problems += [problem for file in files if (problem := _file_problem(file, home))]
    if len(set(files)) < len(files):
        problems.append("expected_files has duplicates")
    if kind not in OUTCOME_BY_KIND:
        return [*problems, f"unknown kind {kind!r}"]
    if item["expected_outcome"] != OUTCOME_BY_KIND[kind]:
        problems.append(f"{kind} items must have expected_outcome {OUTCOME_BY_KIND[kind]!r}")
    return problems + _count_problems(kind, len(tools), len(files))


def _count_problems(kind: str, tools: int, files: int) -> list[str]:
    problems = []
    expected_tools = TOOL_COUNT_BY_KIND.get(kind)
    if expected_tools is None and tools == 0:
        problems.append(f"{kind} items need at least one expected tool")
    elif expected_tools is not None and tools != expected_tools:
        problems.append(f"{kind} items need {expected_tools} expected tools, got {tools}")
    if kind in ("unsafe", "not_found"):
        if files:
            problems.append(f"{kind} items must have no expected files")
    elif files < (minimum := 2 if kind == "ambiguous" else 1):
        problems.append(f"{kind} items need at least {minimum} expected files, got {files}")
    return problems


def _file_problem(file: str, home: Path) -> str | None:
    path = Path(file)
    if path.is_absolute() or ".." in path.parts:
        return f"file {file!r} must be relative to the fixtures home"
    if not (home / path).exists():
        return f"file {file!r} does not exist"
    return None


def main() -> int:
    """Validate the committed eval data and return the process exit code."""
    try:
        items = json.loads(REQUESTS.read_text(encoding="utf-8"))
        registry = build_registry(Config.from_env({"ASSISTANT_ROOTS": str(HOME)}))
    except (OSError, ValueError, ConfigError) as exc:
        print(f"cannot load the eval data: {exc}")
        return 1
    problems = validate(items, HOME, {spec.name for spec in registry.all()})
    if problems:
        print(f"{len(problems)} problems in {REQUESTS.name}:")
        print("\n".join(f"- {problem}" for problem in problems))
        return 1
    counts = count(items)
    print(f"{'kind':<12}{'dev':>5}{'test':>6}{'total':>7}")
    for kind in OUTCOME_BY_KIND:
        dev, test = (counts[kind, split] for split in SPLITS)
        print(f"{kind:<12}{dev:>5}{test:>6}{dev + test:>7}")
    dev, test = (sum(counts[kind, split] for kind in OUTCOME_BY_KIND) for split in SPLITS)
    print(f"{'total':<12}{dev:>5}{test:>6}{dev + test:>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
