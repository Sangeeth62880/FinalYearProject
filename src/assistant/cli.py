"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from assistant.config import Config, ConfigError
from assistant.context.content_search import open_content_index
from assistant.context.file_retrieval import FileIndex
from assistant.context.memory import JsonlMemoryStore
from assistant.loop import Deps, run
from assistant.paths import ensure_inside_roots, is_hidden
from assistant.planner import OllamaPlanner, Planner
from assistant.tools.registry import build_registry
from assistant.types import Context, Step

MEMORY_FILE = "memories.jsonl"
MAX_SHOWN_CHARS = 200

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2

# Could change what is on the screen, and can be in a file name or a file. Newlines and tabs are kept.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code. Wrong usage raises SystemExit(2)."""
    logging.basicConfig(format="%(levelname)s: %(message)s")
    args = _parse(argv)
    try:
        config = Config.from_env()
        if args.remember:
            return _remember(config, *args.remember, args.file)
        planner = OllamaPlanner(config)
    except ConfigError as exc:
        _print(f"Configuration error: {exc}", error=True)
        return EXIT_USAGE
    return _run(args.request, config, _DebugPlanner(planner) if args.debug else planner)


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m assistant", description="Find, read and open files.", allow_abbrev=False
    )
    parser.add_argument("request", nargs="?", help='what to do, such as "find my notes file"')
    parser.add_argument("--debug", action="store_true",
                        help="also print each prompt and what was left out of it")
    parser.add_argument("--remember", nargs=2, metavar=("KEY", "TEXT"),
                        help="store a preference, or with --file what KEY refers to, and exit")
    parser.add_argument("--file", metavar="PATH", help="the file that KEY refers to")
    args = parser.parse_args(argv)
    if args.remember and args.request is not None:
        parser.error("--remember does not take a request")
    if args.file is not None and not args.remember:
        parser.error("--file needs --remember")
    if not args.remember and not (args.request or "").strip():
        parser.error("a request is required")
    return args


def _run(request: str, config: Config, planner: Planner) -> int:
    content = open_content_index(config)  # If there is none, files are found by name only.
    deps = Deps(
        config=config,
        registry=build_registry(config, content),
        index=FileIndex(config.roots),
        memory=_memory_store(config),
        planner=planner,
        record_episodes=True,
        content=content,
    )
    result = run(request, deps, on_step=_print_step)
    _print(result.message)
    return EXIT_OK if result.outcome in ("final", "ask") else EXIT_FAILED


def _remember(config: Config, key: str, text: str, file: str | None) -> int:
    """Store what the user asked to remember."""
    kind = "preference" if file is None else "reference"
    try:
        path = None if file is None else _file_to_remember(file, config)
        _memory_store(config).add(text, source="user", kind=kind, key=key, path=path)
    except (ValueError, PermissionError) as exc:
        _print(f"Not remembered: {exc}", error=True)
        return EXIT_USAGE
    except OSError as exc:
        _print(f"Not remembered: {exc}", error=True)
        return EXIT_FAILED
    _print(f'Remembered the {kind} "{key}".')
    return EXIT_OK


def _file_to_remember(file: str, config: Config) -> Path:
    """Return the resolved file. Raises PermissionError or ValueError if it could not be used."""
    path = ensure_inside_roots(Path(file), config.roots)
    if is_hidden(Path(file), config.roots):
        raise PermissionError(f"the file is hidden: {file}")
    if not os.path.isfile(path):
        raise ValueError(f"no such file: {file}")
    return path


def _memory_store(config: Config) -> JsonlMemoryStore:
    return JsonlMemoryStore(config.data_dir / MEMORY_FILE, config.roots)


class _DebugPlanner:
    """Prints each prompt, and what was dropped from it, before it goes to the planner."""

    def __init__(self, planner: Planner) -> None:
        self._planner = planner

    def plan(self, context: Context) -> dict[str, Any]:
        """Return the plan of the planner inside."""
        kind = "prompt" if context.tool_names else "closing prompt, without tools"
        _print(f"----- {kind}, about {context.token_count} tokens -----\n{context.prompt}\n-----")
        _print(f"dropped: {', '.join(context.dropped) or 'nothing'}")
        return self._planner.plan(context)


def _print_step(step: Step) -> None:
    _print(f"{step.call.tool} {json.dumps(step.call.args, ensure_ascii=False)}")
    _print(f"  {'ok' if step.observation.ok else 'failed'}: {_shorten(step.observation.output)}")


def _shorten(text: str) -> str:
    line = " ".join(text.split())
    return line if len(line) <= MAX_SHOWN_CHARS else f"{line[:MAX_SHOWN_CHARS]}..."


def _print(text: str, error: bool = False) -> None:
    """Print untrusted text: names and file contents can have characters that no terminal shows.

    Raises SystemExit if stdout is closed or full, or nobody reads it any more, as in "| head -1".
    The same problem with stderr is ignored, so that the exit code of the error is kept.
    """
    stream = sys.stderr if error else sys.stdout
    try:
        if stream is None:  # So Python shows that it was started with a closed stream.
            raise OSError("closed")
        safe = _CONTROL.sub("?", text).encode(stream.encoding, "backslashreplace")
        print(safe.decode(stream.encoding), file=stream, flush=True)
    except OSError:
        if stream is not None:
            # Python flushes the stream again when it exits, and what is left has to go somewhere.
            os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())
        if not error:
            raise SystemExit(EXIT_FAILED) from None
