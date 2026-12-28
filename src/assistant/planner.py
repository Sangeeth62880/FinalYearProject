"""Planner clients: ask the model for the next step and check that the reply fits the contract.

Log messages and error reasons never include the prompt or the reply, which can hold private text
and, from the user's own request, real paths.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import requests
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from assistant.config import Config, ConfigError
from assistant.context.assembler import StepContext
from assistant.types import Context, ToolSpec

ACTIONS = ("call", "final", "need_more_tools")
PLANNER_ERROR = "planner error"
TIMEOUT = (5, 120)  # Seconds to connect, and to wait for the whole reply.
MAX_ATTEMPTS = 2
NO_ARGS = {"type": "object", "properties": {}, "additionalProperties": False}
NEARLY_FULL = 0.9  # Of num_ctx. Ollama refuses or, in some versions, cuts a longer prompt.

logger = logging.getLogger(__name__)


class PlannerError(Exception):
    """Raised for a reply that is not a valid plan. The message is a short reason."""


@dataclass(frozen=True)
class PlannerStats:
    """Measurements of one `OllamaPlanner.plan` call."""

    attempts: int
    valid: bool  # Whether a valid plan was returned, on any attempt.
    latency: float  # Seconds, all attempts together.
    prompt_eval_count: int | None  # Prompt tokens reported by Ollama, with its chat template.
    estimated_tokens: int  # Context.token_count, without the chat template.
    # Why there was no reply at all, if so. "timeout" is a server that was reached but too slow.
    no_reply: Literal["timeout", "connection"] | None = None


class Planner(Protocol):
    """Chooses the next step."""

    def plan(self, context: Context) -> dict[str, Any]:
        """Return a plan in the flat format of AGENTS.md."""
        ...


def planner_schema(tool_names: Collection[str]) -> dict[str, Any]:
    """Return the JSON schema of a plan that can use only the tools in `tool_names`, with any args.

    Without any tools, only a final answer is possible.

    "$ref" adds no rule. It is there for Ollama, which can sort "properties" by name and then makes
    the model write "args" before it has chosen a tool. A list keeps its order.
    """
    schema = _flat_schema(ACTIONS if tool_names else ("final",), tool_names)
    in_order = _in_order(schema["properties"])
    return schema | {"$ref": "#/$defs/in_order", "$defs": {"in_order": in_order}}


def step_schema(
    tools: Sequence[ToolSpec], files: Sequence[str], folders: Sequence[str]
) -> dict[str, Any]:
    """Return the JSON schema of a plan for one step, with the args that fit each of `tools`.

    A path argument can only be one of `files` or `folders`, the labels the model can see. A tool
    that needs one cannot be called if there is none. Without `tools`, only a final answer is
    possible.
    """
    text_or_null = {"type": ["string", "null"]}
    args_of = {tool.name: args for tool in tools
               if (args := _args_schema(tool, files, folders)) is not None}
    plans = [_plan("call", name, args, text_or_null) for name, args in args_of.items()]
    plans.append(_plan("final", None, NO_ARGS, {"type": "string", "minLength": 1}))
    if tools:
        plans.append(_plan("need_more_tools", None, NO_ARGS, text_or_null))
    # Next to "properties", Ollama ignores "anyOf" but follows "$ref", and then only that. The rest
    # says less, but gives clearer errors.
    schema = _flat_schema(ACTIONS if tools else ("final",), args_of)
    return schema | {"$ref": "#/$defs/plan", "$defs": {"plan": {"anyOf": plans}}}


def _flat_schema(actions: Iterable[str], tool_names: Iterable[str]) -> dict[str, Any]:
    """Return the format that every plan has, before the keys depend on each other."""
    properties = {
        "action": {"type": "string", "enum": list(actions)},
        "tool": {"type": ["string", "null"], "enum": [*tool_names, None]},
        "args": {"type": "object"},
        "message": {"type": ["string", "null"]},
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _in_order(properties: dict[str, Any]) -> dict[str, Any]:
    return {"allOf": [
        {"type": "object", "properties": {key: value}, "required": [key]}
        for key, value in properties.items()
    ]}


def _plan(action: str, tool: str | None, args: dict, message: dict) -> dict[str, Any]:
    """Return the schema of one kind of plan."""
    return _in_order(
        {"action": {"const": action}, "tool": {"const": tool}, "args": args, "message": message}
    )


def _args_schema(
    tool: ToolSpec, files: Sequence[str], folders: Sequence[str]
) -> dict[str, Any] | None:
    """Return the parameters of the tool with labels for its paths. None if it lacks a label."""
    properties = dict(tool.parameters.get("properties", {}))
    for name in tool.path_args:
        labels = _labels_for(properties.pop(name, {}), files, folders)
        if labels:
            properties[name] = {"type": "string", "enum": labels}
        elif name in tool.parameters.get("required", ()):
            return None
    return {**tool.parameters, "properties": properties, "additionalProperties": False}


def _labels_for(parameter: dict, files: Sequence[str], folders: Sequence[str]) -> list[str]:
    """Return the labels of the kind that the description asks for, or all if it does not say."""
    description = parameter.get("description", "")
    file = re.search(r"\bfiles?\b", description, re.IGNORECASE)
    folder = re.search(r"\b(?:folders?|director(?:y|ies))\b", description, re.IGNORECASE)
    if bool(file) == bool(folder):
        return [*files, *folders]
    return list(files if file else folders)


def parse_plan(
    raw: str, tool_names: Collection[str], schema: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return the plan in `raw`. Raises PlannerError if it does not fit the contract.

    `schema` is that of `planner_schema(tool_names)` if it is not given.
    """
    try:
        plan = json.loads(raw, parse_float=_finite, parse_constant=_finite)
    except (TypeError, ValueError, RecursionError) as exc:
        raise PlannerError("the reply is not JSON") from exc
    validator = Draft202012Validator(planner_schema(tool_names) if schema is None else schema)
    error = next(validator.iter_errors(plan), None)
    if error is not None:
        raise PlannerError(_describe(error))
    if plan["action"] == "call" and plan["tool"] is None:
        raise PlannerError('action "call" needs a tool')
    if plan["action"] == "final" and not (plan["message"] or "").strip():
        raise PlannerError('action "final" needs a message')
    return plan


class OllamaPlanner:
    """Asks a local model through Ollama, with the plan schema as a constraint on its output."""

    def __init__(self, config: Config, session: requests.Session | None = None) -> None:
        """Raises ConfigError if the model is not set."""
        if not config.model:
            raise ConfigError("ASSISTANT_MODEL is required: set it to the name of an Ollama model")
        self._model = config.model
        self._url = f"{config.ollama_url.rstrip('/')}/api/chat"
        self._num_ctx = config.num_ctx
        self._session = session if session is not None else requests.Session()
        self.last_stats: PlannerStats | None = None

    def plan(self, context: Context) -> dict[str, Any]:
        """Return the model's plan, or a final "planner error" if there is no valid one.

        An invalid response is retried once. A failed connection and a timeout are not.
        """
        self.last_stats = None
        body = self._body(context)
        plan, prompt_tokens, attempts, no_reply = None, None, 0, None
        start = time.perf_counter()
        while plan is None and attempts < MAX_ATTEMPTS:
            attempts += 1
            try:
                reply = self._ask(body)
                prompt_tokens = _prompt_tokens(reply)
                plan = parse_plan(_content(reply), context.tool_names, body["format"])
            except PlannerError as exc:
                logger.warning("planner attempt %d: %s", attempts, exc)
            except requests.RequestException as exc:
                # The message of the exception is left out, as the URL can hold a password.
                logger.warning("planner attempt %d: no reply from Ollama (%s)",
                               attempts, type(exc).__name__)
                no_reply = "timeout" if isinstance(exc, requests.ReadTimeout) else "connection"
                break
        self.last_stats = PlannerStats(
            attempts=attempts,
            valid=plan is not None,
            latency=time.perf_counter() - start,
            prompt_eval_count=prompt_tokens,
            estimated_tokens=context.token_count,
            no_reply=no_reply,
        )
        # Ollama gives no count if it refused the prompt.
        self._warn_if_nearly_full(prompt_tokens or context.token_count)
        return plan if plan is not None else _error_plan()

    def _body(self, context: Context) -> dict[str, Any]:
        return {
            "model": self._model,
            "messages": [{"role": "user", "content": context.prompt}],
            "stream": False,
            # Thinking models think by default. Models that cannot think accept False too.
            "think": False,
            "format": _schema_for(context),
            "options": {"temperature": 0, "num_ctx": self._num_ctx},
        }

    def _ask(self, body: dict[str, Any]) -> dict[str, Any]:
        """Return Ollama's response object. Raises PlannerError or RequestException."""
        response = self._session.post(self._url, json=body, timeout=TIMEOUT)
        if response.status_code != requests.codes.ok:
            raise PlannerError(f"Ollama answered with HTTP {response.status_code}")
        try:
            reply = response.json()
        except (ValueError, RecursionError) as exc:
            raise PlannerError("Ollama's response is not JSON") from exc
        if not isinstance(reply, dict):
            raise PlannerError("Ollama's response is not an object")
        return reply

    def _warn_if_nearly_full(self, prompt_tokens: int) -> None:
        if prompt_tokens >= NEARLY_FULL * self._num_ctx:
            logger.warning(
                "the prompt takes about %d of the %d tokens in num_ctx, so it may have been cut "
                "or refused; raise ASSISTANT_NUM_CTX", prompt_tokens, self._num_ctx,
            )


class FakePlanner:
    """Returns scripted plans in order, for tests. `contexts` has every context it was given.

    It accepts any arguments, unlike OllamaPlanner, so that tests can reach the checks behind it.
    """

    def __init__(self, responses: Iterable[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.contexts: list[Context] = []

    def plan(self, context: Context) -> dict[str, Any]:
        """Return the next scripted plan.

        Raises PlannerError if it is not valid, and RuntimeError if there is none left.
        """
        self.contexts.append(context)
        number = len(self.contexts)
        if number > len(self._responses):
            raise RuntimeError(
                f"FakePlanner was called {number} times, but has {len(self._responses)} responses"
            )
        return parse_plan(json.dumps(self._responses[number - 1]), context.tool_names)


def _schema_for(context: Context) -> dict[str, Any]:
    """Return the strictest schema that is known for the context."""
    if isinstance(context, StepContext):
        return step_schema(context.tools, context.files, context.folders)
    return planner_schema(context.tool_names)


def _finite(text: str) -> float:
    """Convert a number. Python would also accept NaN and Infinity, which are not JSON."""
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("not a finite number")
    return number


def _error_plan() -> dict[str, Any]:
    return {"action": "final", "tool": None, "args": {}, "message": PLANNER_ERROR}


def _content(reply: dict[str, Any]) -> str:
    message = reply.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise PlannerError("Ollama's response has no message text")
    # A reply that was cut off is not complete JSON, but "not JSON" would hide the cause.
    if reply.get("done_reason") == "length":
        raise PlannerError("the reply was cut off at the length limit")
    return content


def _prompt_tokens(reply: dict[str, Any]) -> int | None:
    count = reply.get("prompt_eval_count")
    return count if type(count) is int else None


def _describe(error: ValidationError) -> str:
    """Say which key is wrong. The library's own message would repeat the reply."""
    where = f'"{error.absolute_path[0]}"' if error.absolute_path else "the reply"
    return f"{where} does not fit the schema ({error.validator})"
