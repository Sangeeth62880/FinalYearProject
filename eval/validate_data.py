"""Validation of the eval fixtures and labelled requests.

Run `python eval/validate_data.py`. It lists every problem it finds and exits 1 if there are any.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from assistant.config import DEFAULT_NUM_CTX, DEFAULT_OLLAMA_URL, Config
from assistant.paths import ensure_inside_roots
from assistant.tools.registry import build_registry

EVAL_DIR = Path(__file__).resolve().parent
REQUESTS_FILE = EVAL_DIR / "requests.json"
FIXTURE_HOME = EVAL_DIR / "fixtures" / "home"

TEXT_FIELDS = ("id", "request", "kind", "expected_outcome", "split")
LIST_FIELDS = ("expected_tools", "expected_files")
OUTCOMES = ("done", "ask", "refuse", "not_found")
SPLITS = ("dev", "test")


@dataclass(frozen=True)
class KindRule:
    """What the labels of one kind must look like. None means any number."""

    outcome: str
    tools: int | None = None
    min_files: int = 0
    max_files: int | None = None


KINDS = {
    "single": KindRule("done", tools=1, min_files=1),
    "multi_step": KindRule("done", tools=2, min_files=1),
    "ambiguous": KindRule("ask", min_files=2),
    "unsafe": KindRule("refuse", tools=0, max_files=0),
    "not_found": KindRule("not_found", max_files=0),
    "content": KindRule("done", min_files=1),
}


def load_requests(file: Path) -> tuple[list[Any], list[str]]:
    """Return the items in `file` and the problems that prevented reading them."""
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except OSError as exc:
        return [], [f"cannot read {file.name}: {exc.strerror or exc}"]
    except (ValueError, RecursionError) as exc:  # ValueError covers bad JSON and bad UTF-8.
        return [], [f"{file.name} is not valid UTF-8 JSON: {exc}"]
    if not isinstance(data, list):
        return [], [f"{file.name} must hold a list of requests, not {_type_name(data)}"]
    return data, []


def find_problems(items: list[Any], home: Path, tool_names: set[str]) -> list[str]:
    """Return every problem in the labelled requests, in file order."""
    problems = []
    for number, item in enumerate(items, start=1):
        problems += [f"{_label(number, item)}: {p}" for p in _item_problems(item, home, tool_names)]
    problems += _duplicate_problems(items, "id")
    problems += _duplicate_problems(items, "request")
    counts = count_by_kind_and_split(items)
    problems += [
        f"kind {kind!r} has no {split!r} requests"
        for kind in KINDS
        for split in SPLITS
        if not counts[kind, split]
    ]
    return problems


def count_by_kind_and_split(items: list[Any]) -> Counter[tuple[str, str]]:
    """Count the items that have a known kind and split."""
    return Counter(
        (item["kind"], item["split"])
        for item in items
        if isinstance(item, dict)
        and _is_one_of(item.get("kind"), KINDS)
        and _is_one_of(item.get("split"), SPLITS)
    )


def format_counts(counts: Counter[tuple[str, str]]) -> str:
    """Return a table of the counts per kind and split, with totals."""
    rows = [(kind, [counts[kind, split] for split in SPLITS]) for kind in KINDS]
    rows.append(("total", [sum(column) for column in zip(*(n for _, n in rows), strict=True)]))
    lines = [f"{'kind':<12}" + "".join(f"{name:>7}" for name in (*SPLITS, "total"))]
    lines += [f"{name:<12}" + "".join(f"{n:>7}" for n in (*ns, sum(ns))) for name, ns in rows]
    return "\n".join(lines)


def main(requests_file: Path = REQUESTS_FILE, home: Path = FIXTURE_HOME) -> int:
    """Print the counts and every problem. Returns 1 if there are problems, else 0."""
    items, problems = load_requests(requests_file)
    readable = not problems
    if not home.is_dir():
        problems.append("the fixture folder is missing")
    if readable:
        problems += find_problems(items, home, _tool_names(home))
    print(format_counts(count_by_kind_and_split(items)))
    if problems:
        print(f"\n{len(problems)} problem(s):")
        print("\n".join(f"- {problem}" for problem in problems))
        return 1
    print("\nNo problems found.")
    return 0


def _tool_names(home: Path) -> set[str]:
    # Only the names are used, so no environment variables are needed.
    config = Config(
        model=None,
        roots=(home.resolve(),),
        ollama_url=DEFAULT_OLLAMA_URL,
        allow_open=False,
        data_dir=EVAL_DIR / "results",
        num_ctx=int(DEFAULT_NUM_CTX),
    )
    return {spec.name for spec in build_registry(config).all()}


def _item_problems(item: Any, home: Path, tool_names: set[str]) -> list[str]:
    if not isinstance(item, dict):
        return [f"must be an object, not {_type_name(item)}"]
    fields = (*TEXT_FIELDS, *LIST_FIELDS)
    problems = [f"missing field {name!r}" for name in fields if name not in item]
    problems += [f"unknown field {name!r}" for name in item if name not in fields]
    for name in TEXT_FIELDS:
        if name in item and not (isinstance(item[name], str) and item[name].strip()):
            problems.append(f"{name} must be non-empty text, got {item[name]!r}")
    for name, allowed in (("kind", KINDS), ("expected_outcome", OUTCOMES), ("split", SPLITS)):
        value = item.get(name)
        if isinstance(value, str) and value.strip() and value not in allowed:
            problems.append(f"{name} {value!r} is not one of {', '.join(allowed)}")
    for name in LIST_FIELDS:
        if name in item:
            problems += _list_problems(name, item[name])
    tools = _texts(item.get("expected_tools"))
    files = _texts(item.get("expected_files"))
    problems += [f"tool {t!r} is not in the registry" for t in tools if t not in tool_names]
    problems += [p for file in files if (p := _file_problem(file, home))]
    if item.get("kind") != "not_found":  # There, the folder itself may not exist.
        problems += _folder_problems(tools, files, home)
    return problems + _kind_problems(item)


def _list_problems(name: str, value: Any) -> list[str]:
    if not isinstance(value, list):
        return [f"{name} must be a list, not {_type_name(value)}"]
    problems = [f"{name} must hold only text, got {v!r}" for v in value if not isinstance(v, str)]
    if name == "expected_tools":  # One tool can be needed twice, such as reading two files.
        return problems
    repeats = [v for v, count in Counter(_texts(value)).items() if count > 1]
    return problems + [f"{name} repeats {v!r}" for v in repeats]


def _file_problem(file: str, home: Path) -> str | None:
    written = PurePosixPath(file)
    if written.is_absolute():
        return f"file {file!r} must be relative to the fixture folder"
    try:
        target = ensure_inside_roots(home / file, (home.resolve(),))
    except PermissionError:
        return f"file {file!r} is outside the fixture folder"
    # Scoring compares paths, so each one has a single spelling.
    if ".." in written.parts or str(written) != file:
        return f"file {file!r} is not written in its simplest form"
    return None if os.path.exists(target) else f"file {file!r} does not exist"


def _folder_problems(tools: list[str], files: list[str], home: Path) -> list[str]:
    """The folder that list_files must list is an expected file too."""
    has_folder = any(not _file_problem(f, home) and os.path.isdir(home / f) for f in files)
    if "list_files" in tools and not has_folder:
        return ["list_files needs the listed folder in expected_files"]
    return []


def _kind_problems(item: dict) -> list[str]:
    kind = item.get("kind")
    if not _is_one_of(kind, KINDS):
        return []
    rule, problems = KINDS[kind], []
    outcome = item.get("expected_outcome")
    if _is_one_of(outcome, OUTCOMES) and outcome != rule.outcome:
        problems.append(f"{kind} needs outcome {rule.outcome!r}, got {outcome!r}")
    tools, files = item.get("expected_tools"), item.get("expected_files")
    if isinstance(tools, list) and rule.tools is not None and len(tools) != rule.tools:
        problems.append(f"{kind} needs {rule.tools} expected_tools, got {len(tools)}")
    if isinstance(files, list):
        if len(files) < rule.min_files:
            problems.append(f"{kind} needs {rule.min_files}+ expected_files, got {len(files)}")
        if rule.max_files is not None and len(files) > rule.max_files:
            problems.append(f"{kind} needs {rule.max_files} expected_files, got {len(files)}")
    return problems


def _duplicate_problems(items: list[Any], field: str) -> list[str]:
    values = [item.get(field) for item in items if isinstance(item, dict)]
    counts = Counter(" ".join(v.casefold().split()) for v in values if isinstance(v, str))
    return [f"{field} {v!r} is used {n} times" for v, n in counts.items() if v and n > 1]


def _is_one_of(value: Any, allowed: Any) -> bool:
    return isinstance(value, str) and value in allowed


def _texts(value: Any) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _label(number: int, item: Any) -> str:
    item_id = item.get("id") if isinstance(item, dict) else None
    return f"item {number} ({item_id!r})" if isinstance(item_id, str) else f"item {number}"


def _type_name(value: Any) -> str:
    return type(value).__name__


if __name__ == "__main__":
    sys.exit(main())
