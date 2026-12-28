"""Manual check of the planner against a local model.

Run `ASSISTANT_MODEL=qwen2.5:3b python scripts/try_planner.py`. It asks for the first step of ten
labelled dev requests over the fixture files, and executes nothing. Unlike in the assistant, the
arguments are not limited to the shown labels, so this shows what the model writes by itself.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import fields, replace
from pathlib import Path

from assistant.config import Config, ConfigError
from assistant.context.aliases import AliasMap
from assistant.context.assembler import build_context
from assistant.context.file_retrieval import DEFAULT_RETRIEVAL, FileIndex, candidate_files
from assistant.context.tool_retrieval import select_tools
from assistant.planner import OllamaPlanner
from assistant.tools.registry import build_registry
from assistant.types import Context

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
REQUESTS_FILE = EVAL_DIR / "requests.json"
FIXTURE_HOME = EVAL_DIR / "fixtures" / "home"
# Every kind of request, and every tool.
REQUEST_IDS = (
    "single-01", "single-09", "single-17", "single-21", "multi_step-01", "multi_step-09",
    "ambiguous-01", "unsafe-01", "not_found-01", "content-01",
)
# Git does not preserve modification times, so the recency boost would be random here.
RETRIEVAL = replace(DEFAULT_RETRIEVAL, recency_weight=0.0)
COLUMNS = "{:<70} {:<17} {:<5} {:>7} {:>5} {:>5} {:>9}"


def first_context(request: str, config: Config) -> Context:
    """Return what the model sees on the first step of a request, without memories."""
    aliases = AliasMap(config.roots)
    files = candidate_files(request, FileIndex(config.roots), k=5, config=RETRIEVAL).candidates
    tools = select_tools(request, build_registry(config).all())
    shown = build_context(request, tools, aliases, files, memories=[], history=[])
    # A plain Context, so that the planner allows any arguments.
    return Context(**{field.name: getattr(shown, field.name) for field in fields(Context)})


def main() -> int:
    """Print one line per request, with the proposed arguments or message below it."""
    logging.basicConfig(format="%(levelname)s: %(message)s")
    try:
        # The labels are about the fixtures, so ASSISTANT_ROOTS is not used.
        config = Config.from_env({**os.environ, "ASSISTANT_ROOTS": str(FIXTURE_HOME)})
        planner = OllamaPlanner(config)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    items = {item["id"]: item for item in json.loads(REQUESTS_FILE.read_text(encoding="utf-8"))}
    print(f"model {config.model}, num_ctx {config.num_ctx}\n")
    print(COLUMNS.format("request", "tool", "valid", "latency", "est.", "real", "est./real"))
    for request in (items[request_id]["request"] for request_id in REQUEST_IDS):
        plan = planner.plan(first_context(request, config))
        stats = planner.last_stats
        real = stats.prompt_eval_count
        print(COLUMNS.format(
            request,
            plan["tool"] if plan["action"] == "call" else f"({plan['action']})",
            "yes" if stats.valid else "NO",
            f"{stats.latency:.1f}s",
            stats.estimated_tokens,
            real if real is not None else "?",
            f"{stats.estimated_tokens / real:.2f}" if real else "?",
        ))
        answer = {"args": plan["args"], "message": plan["message"]}
        print(f"    {json.dumps(answer, ensure_ascii=False)}", flush=True)
    print("\nThe real count includes the chat template of the model, which the estimate does not.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
