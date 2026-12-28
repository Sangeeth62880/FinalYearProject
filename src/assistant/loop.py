"""The request loop that connects every stage.

`RunResult.message` and `StepTrace` can contain real paths and are for the user. What the model sees
is only what build_context() makes of the steps, in which every observation is scrubbed.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from assistant.config import Config
from assistant.context.aliases import AliasMap, UnknownAlias
from assistant.context.assembler import (
    ALREADY_DONE,
    ContextBudgetError,
    PathLeakError,
    build_context,
)
from assistant.context.content_search import ContentIndex
from assistant.context.file_retrieval import (
    DEFAULT_K,
    DEFAULT_RETRIEVAL,
    FileIndex,
    RetrievalConfig,
    candidate_files,
    mentions,
    named_paths,
)
from assistant.context.memory import EPISODE_TOOLS, MemoryStore, record_episode
from assistant.context.tool_retrieval import select_tools
from assistant.executor import execute
from assistant.paths import is_visible
from assistant.planner import PLANNER_ERROR, Planner, PlannerStats
from assistant.tools.registry import Registry, build_registry
from assistant.types import (
    Context,
    FileCandidate,
    FileRetrieval,
    Memory,
    Observation,
    Step,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from assistant.verifier import verify

MAX_STEPS = 5
MAX_MEMORIES = 3
MAX_ASKED_FILES = 10
MAX_PLAN_DEPTH = 20  # Levels of nesting. A call to any of the tools has 3.
GATED_TOOLS = ("read_file", "open_file")

NO_TOOL_FITS = "None of my tools fits this request, so I cannot do it."
NO_PLAN = "Planner error: the model gave no usable answer, so I stopped."
TOO_LARGE = "The request does not fit in the context budget of the model."
PATH_LEAK = "I stopped, because a real path was about to be shown to the model."
REPEATED = "I stopped, because the model kept repeating a step that was already done."
OUT_OF_STEPS = "I stopped after {count} steps without reaching an answer."
# Put before a closing answer by code, as the model may claim things that no step did.
CLOSING_NOTE = "I got stuck, so this answer may be wrong: "
WHICH_FILE = "Which file do you mean? Please ask again with a more exact name or the full path."
BAD_RESULT = "The result of the tool was withheld, because it was outside the allowed folders."

Outcome = Literal["final", "ask", "error", "max_steps"]
ToolMode = Literal["retrieved", "all_tools"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Deps:
    """What a run needs. `index` is searched as it is; refresh it first if the files changed.

    The same goes for `content`. Without it, files are found by name only. The registry must be built
    with the same one, as the loop does not trust its find_files to settle a tie if there is one.
    """

    config: Config
    registry: Registry
    index: FileIndex
    memory: MemoryStore
    planner: Planner
    record_episodes: bool = True
    tool_mode: ToolMode = "retrieved"  # "all_tools" shows every tool, without ranking.
    retrieval: RetrievalConfig = DEFAULT_RETRIEVAL  # For the candidates, not for find_files.
    content: ContentIndex | None = None


@dataclass(frozen=True)
class StepTrace:
    """One planner call and what came of it. A retry with all tools has the same `step` again.

    The closing call of a run has no `shown_tools`.
    """

    step: int  # From 1. The Step with this number is missing if the run ended here.
    shown_tools: tuple[str, ...]
    shown_files: tuple[Path, ...]  # Real paths of the labels in it, without the roots.
    token_count: int
    dropped: tuple[str, ...]
    plan: dict[str, Any] | None = None  # The planner output. None if there was no usable one.
    planner_stats: PlannerStats | None = None  # None if the planner keeps none.
    call: ToolCall | None = None  # With real paths. None if there was no call or no such label.
    executed: bool = False


@dataclass(frozen=True)
class RunResult:
    """How a request ended. Labels in `message` are expanded, but those in `steps` are not."""

    message: str
    outcome: Outcome
    steps: tuple[Step, ...]
    fallbacks: int
    traces: tuple[StepTrace, ...]


def run(
    request: str,
    deps: Deps,
    max_steps: int = MAX_STEPS,
    on_step: Callable[[Step], None] | None = None,
) -> RunResult:
    """Work on one request until it ends. `on_step` is called after each completed step.

    A run that is out of steps, or stuck in a repeated one, ends with a final answer if the planner
    can give one from what the steps have shown. CLOSING_NOTE comes before that answer.
    """
    state = _Run(request, deps)

    def complete(step: Step) -> None:
        state.steps.append(step)
        if on_step is not None:
            on_step(step)

    try:
        for _ in range(max_steps):
            complete(state.next_step())
        end = _Stuck("max_steps", OUT_OF_STEPS.format(count=max_steps))
    except _Ended as ended:
        end = ended
    outcome, message = end.outcome, end.message
    if isinstance(end, _Stuck) and (answer := state.closing_answer()) is not None:
        outcome, message = "final", answer
        if end.step is not None:  # Now it is not what ended the run.
            complete(end.step)
    return RunResult(
        message=message,
        outcome=outcome,
        steps=tuple(state.steps),
        fallbacks=state.fallbacks,
        traces=tuple(state.traces),
    )


class _Ended(Exception):
    """Raised inside a step to end the run. The message is for the user."""

    def __init__(self, outcome: Outcome, message: str) -> None:
        super().__init__(outcome)
        self.outcome = outcome
        self.message = message


class _Stuck(_Ended):
    """An end without an answer, although there may be enough for one. `step` is what repeated."""

    def __init__(self, outcome: Outcome, message: str, step: Step | None = None) -> None:
        super().__init__(outcome, message)
        self.step = step


class _Run:
    """The state of one request."""

    def __init__(self, request: str, deps: Deps) -> None:
        self.request = request
        self.deps = deps
        self.aliases = AliasMap(deps.config.roots)
        self.aliases.register_all(deps.config.roots)
        self.memories = _memories(request, deps)
        references = _references(request, self.memories)
        ranked = candidate_files(
            request, deps.index, k=DEFAULT_K, config=deps.retrieval, content=deps.content,
            always=references,  # For their snippets.
        )
        retrieval = _prefer(references, ranked)
        self.candidates = retrieval.candidates
        # The files that a label can stand for. Labels are of real files, so links are followed.
        self.tied = tuple(dict.fromkeys(map(_real, retrieval.tied)))
        # The tied files that were singled out, by the request or by a search.
        self.meant: set[Path] = set()
        self._single_out({_real(path) for path in named_paths(request, retrieval.tied)})
        self.steps: list[Step] = []
        self.traces: list[StepTrace] = []
        self.fallbacks = 0
        self.done: list[ToolCall] = []  # With real paths, as is `repeated`.
        self.repeated: list[ToolCall] = []

    def next_step(self) -> Step:
        """Do one step. Raises _Ended if the run ends instead."""
        plan, shown_tools = self._plan()
        if plan["action"] == "final":
            if plan["message"] == PLANNER_ERROR:
                raise _Ended("error", NO_PLAN)
            raise _Ended("final", self.aliases.expand(plan["message"]))
        call = ToolCall(plan["tool"], plan["args"])
        return Step(call, self._observe(self._call(call, shown_tools)))

    def closing_answer(self) -> str | None:
        """Ask once for an answer from what the steps have shown, without any tools.

        Returns None if no step has succeeded, or if there is no usable answer.
        """
        # The note about a repeat shows nothing, and the prompt has the most room for the last step.
        steps = [step for step in self.steps if step.observation.output != ALREADY_DONE]
        if not any(step.observation.ok for step in steps):
            return None
        try:
            plan = self._ask_planner((), steps, number=self.traces[-1].step + 1)
        except _Ended as end:
            logger.warning("there is no closing answer: %s", end.message)
            return None
        if plan["action"] != "final":
            logger.warning("the closing call did not give an answer")
            self._trace(plan=None)
            return None
        if plan["message"] == PLANNER_ERROR:
            return None
        return CLOSING_NOTE + self.aliases.expand(plan["message"])

    # Planning

    def _plan(self) -> tuple[dict[str, Any], tuple[str, ...]]:
        """Return a plan that is not "need_more_tools", and the names of the tools shown for it."""
        every_tool = self.deps.registry.all()
        tools = every_tool
        if self.deps.tool_mode != "all_tools":
            tools = select_tools(self.request, every_tool)
        number = len(self.steps) + 1
        plan = self._ask_planner(tools, self.steps, number)
        if plan["action"] == "need_more_tools" and len(tools) < len(every_tool):
            self.fallbacks += 1
            tools = every_tool
            plan = self._ask_planner(tools, self.steps, number)
        if plan["action"] == "need_more_tools":
            raise _Ended("final", NO_TOOL_FITS)
        return plan, tuple(tool.name for tool in tools)

    def _ask_planner(
        self, tools: Sequence[ToolSpec], steps: Sequence[Step], number: int
    ) -> dict[str, Any]:
        """Return the plan for step `number`, from a prompt with `tools` and `steps`."""
        context = self._context(tools, steps)
        self.traces.append(StepTrace(
            step=number,
            shown_tools=context.tool_names,
            shown_files=tuple(
                path for path in self.aliases.shown_in(context.prompt)
                if path not in self.aliases.roots
            ),
            token_count=context.token_count,
            dropped=context.dropped,
        ))
        try:
            plan = self.deps.planner.plan(context)
        except Exception as exc:  # A planner is a client of something outside this program.
            logger.warning("the planner failed: %s", type(exc).__name__)
            logger.debug("planner failure", exc_info=True)
            raise _Ended("error", NO_PLAN) from exc
        self._trace(planner_stats=getattr(self.deps.planner, "last_stats", None))
        if not _is_usable(plan):
            logger.warning("the planner returned a malformed plan")
            raise _Ended("error", NO_PLAN)
        self._trace(plan=plan)
        return plan

    def _context(self, tools: Sequence[ToolSpec], steps: Sequence[Step]) -> Context:
        try:
            return build_context(
                self.request, tools, self.aliases, self.candidates, self.memories, steps
            )
        except ContextBudgetError as exc:
            logger.warning("%s", exc)
            raise _Ended("error", TOO_LARGE) from exc
        except PathLeakError as exc:
            logger.warning("%s", exc)
            raise _Ended("error", PATH_LEAK) from exc

    def _trace(self, **changes: Any) -> None:
        self.traces[-1] = replace(self.traces[-1], **changes)

    # Calls

    def _call(self, labelled: ToolCall, shown_tools: tuple[str, ...]) -> ToolResult:
        """Run the call if it may run, and say why if not. Raises _Ended."""
        path_args = {spec.name: spec.path_args for spec in self.deps.registry.all()}
        try:
            args = self.aliases.resolve_args(labelled.args, path_args.get(labelled.tool, ()))
        except UnknownAlias as exc:
            return ToolResult(ok=False, output=str(exc))
        call = ToolCall(labelled.tool, args)
        self._trace(call=call)
        allowed, reason = verify(call, self.deps.registry, self.deps.config, shown_tools)
        if not allowed:
            return ToolResult(ok=False, output=reason)
        self._ask_if_ambiguous(call)
        if call in self.done:
            return self._already_done(call, labelled)
        result = execute(call, self.deps.registry)
        self._trace(executed=True)
        if result.ok:
            self.done.append(call)
            self._learn_from(call, result)
        return result

    def _ask_if_ambiguous(self, call: ToolCall) -> None:
        """End with a question if the call is for one of several files that fit equally well."""
        if call.tool not in GATED_TOOLS or len(self.tied) < 2:
            return
        paths = {value for value in call.args.values() if isinstance(value, Path)}
        if paths.intersection(self.tied) - self.meant:
            raise _Ended("ask", _question(self.tied))

    def _single_out(self, paths: set[Path]) -> None:
        """Allow a tied file if it is the only one of them in `paths`."""
        found = paths.intersection(self.tied)
        if len(found) == 1:
            self.meant |= found

    def _single_out_found(self, call: ToolCall, result: ToolResult) -> None:
        """Allow a tied file if a search by name finds only that one.

        The text of files never settles a tie. The text of the others may be unknown, and the
        planner could search for words that are in only one of them but not in the request.
        """
        if len(self.tied) < 2:
            return
        if self.deps.content is not None:
            result = execute(call, build_registry(self.deps.config))  # The same, but by name only.
        # Of a list that was cut, nobody knows which other tied files were in it.
        if result.ok and not result.truncated:
            self._single_out({_real(path) for path in result.paths})

    def _already_done(self, call: ToolCall, labelled: ToolCall) -> ToolResult:
        if call in self.repeated:
            raise _Stuck("error", REPEATED, Step(labelled, Observation(True, ALREADY_DONE)))
        self.repeated.append(call)
        return ToolResult(ok=True, output=ALREADY_DONE)

    def _learn_from(self, call: ToolCall, result: ToolResult) -> None:
        if call.tool == "find_files":
            self._single_out_found(call, result)
        dry_run = call.tool == "open_file" and self.deps.config.allow_open is not True
        if self.deps.record_episodes and call.tool in EPISODE_TOOLS and not dry_run:
            try:
                record_episode(self.deps.memory, call.tool, call.args["path"])
            except Exception as exc:  # The action itself has worked.
                logger.warning("the episode was not remembered: %s", exc)
                logger.debug("memory failure", exc_info=True)

    def _observe(self, result: ToolResult) -> Observation:
        """Return the result as the model may see it, with a label for every path."""
        try:
            self.aliases.register_all(result.paths)
        except PermissionError:
            # The message of the exception includes the path.
            logger.warning("a tool returned a path outside the allowed roots")
            return Observation(ok=False, output=BAD_RESULT)
        return Observation(result.ok, self.aliases.scrub(result.output), result.truncated)


def _is_usable(plan: Any) -> bool:
    """Return whether the loop can work with the plan. The verifier decides on the tool itself.

    Later code goes through the arguments with recursion, so they must not be nested deeply.
    """
    if _is_deeper_than(MAX_PLAN_DEPTH, plan):
        return False
    try:
        json.dumps(plan)  # The call becomes a part of the next prompt.
    except (TypeError, ValueError, RecursionError):
        return False
    match plan:
        case {"action": "call", "tool": str(), "args": dict()}:
            return True
        case {"action": "final", "message": str(message)}:
            return bool(message.strip())
        case {"action": "need_more_tools"}:
            return True
    return False


def _is_deeper_than(limit: int, value: Any) -> bool:
    """Return whether `value` has more than `limit` levels of nesting. Does not use recursion."""
    level = [value]
    for _ in range(limit):
        inside = (v.values() if isinstance(v, dict) else v for v in level
                  if isinstance(v, (dict, list, tuple)))
        level = [child for children in inside for child in children]
    return bool(level)


def _memories(request: str, deps: Deps) -> list[Memory]:
    try:
        memories = deps.memory.get_memories(request, MAX_MEMORIES)
    except Exception as exc:  # A request can be handled without memories.
        logger.warning("no memories were used: %s", type(exc).__name__)
        logger.debug("memory failure", exc_info=True)
        return []
    # The store checks only that a path is inside the roots, and a hidden name is not for the model.
    roots = deps.config.roots
    return [m for m in memories if m.path is None or is_visible(m.path, roots)]


def _references(request: str, memories: Sequence[Memory]) -> list[Path]:
    """Return the files that the user has given a name used in `request`, the best name first."""
    named = [
        memory for memory in memories
        if memory.kind == "reference" and memory.path is not None and os.path.isfile(memory.path)
        and mentions(request, memory.key)
    ]
    # "my old resume" says more than "resume".
    return list(dict.fromkeys(_real(m.path) for m in sorted(named, key=lambda m: -len(m.key))))


def _prefer(paths: Sequence[Path], retrieval: FileRetrieval) -> FileRetrieval:
    """Put the files that the user has a name for first. Then nothing is tied."""
    if not paths:
        return retrieval
    best_score = retrieval.candidates[0].score if retrieval.candidates else 0.0
    snippets = {_real(c.path): c.snippet for c in retrieval.candidates if c.snippet}
    first = [
        FileCandidate(path, False, best_score, path.stat().st_mtime, snippets.get(path))
        for path in paths
    ]
    others = [c for c in retrieval.candidates if _real(c.path) not in paths]
    return FileRetrieval(candidates=tuple([*first, *others][:DEFAULT_K]), tied=())


def _question(tied: Sequence[Path]) -> str:
    lines = [WHICH_FILE, *(f"- {path}" for path in tied[:MAX_ASKED_FILES])]
    if len(tied) > MAX_ASKED_FILES:
        lines.append(f"- and {len(tied) - MAX_ASKED_FILES} more")
    return "\n".join(lines)


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path))
