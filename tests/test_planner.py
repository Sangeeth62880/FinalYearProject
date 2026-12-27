import json
import logging
import runpy
from pathlib import Path

import pytest
import requests
from jsonschema import Draft202012Validator

from assistant.config import Config, ConfigError
from assistant.context.aliases import AliasMap
from assistant.planner import (
    FakePlanner,
    OllamaPlanner,
    PlannerError,
    parse_plan,
    planner_schema,
)
from assistant.types import Context

TOOLS = ("find_files", "open_file")
CALL = {"action": "call", "tool": "open_file", "args": {"path": "File 1"}, "message": None}
FINAL = {"action": "final", "tool": None, "args": {}, "message": "It is in File 1."}
MORE = {"action": "need_more_tools", "tool": None, "args": {}, "message": None}
FAILED = {"action": "final", "tool": None, "args": {}, "message": "planner error"}
SECRET = "/home/someone/private"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "try_planner.py"


class FakeSession:
    """Answers each post with the next reply: a response, or an exception to raise."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.posts = []

    def post(self, url, **options):
        self.posts.append((url, options))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def response(body, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return result


def reply(content, prompt_eval_count=100, done_reason="stop"):
    """What Ollama answers. `content` is a plan, or the exact text of the model."""
    text = content if isinstance(content, str) else json.dumps(content)
    return response({
        "model": "some-model", "message": {"role": "assistant", "content": text}, "done": True,
        "done_reason": done_reason, "prompt_eval_count": prompt_eval_count,
    })


def config(tmp_path, **env):
    settings = {"ASSISTANT_ROOTS": str(tmp_path), "ASSISTANT_MODEL": "some-model"}
    return Config.from_env(settings | env)


@pytest.fixture
def context(tmp_path):
    prompt = f"The whole prompt.\nopen {SECRET}/a.txt"
    return Context(prompt, TOOLS, AliasMap([tmp_path]), (), 42, ())


@pytest.fixture
def plan_with(tmp_path, context):
    """Run one plan() on the given replies. Returns the plan, the planner and the session."""
    def run(*replies, **env):
        session = FakeSession(*replies)
        planner = OllamaPlanner(config(tmp_path, **env), session)
        return planner.plan(context), planner, session

    return run


# Schema


def test_schema_is_the_flat_contract():
    schema = planner_schema(TOOLS)
    Draft202012Validator.check_schema(schema)
    assert list(schema["properties"]) == ["action", "tool", "args", "message"]
    assert schema["required"] == ["action", "tool", "args", "message"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["action"]["enum"] == ["call", "final", "need_more_tools"]
    assert schema["properties"]["tool"]["enum"] == ["find_files", "open_file", None]


def test_schema_has_the_tool_before_the_args_even_if_ollama_sorts_the_keys():
    schema = json.loads(json.dumps(planner_schema(TOOLS), sort_keys=True))
    [definition] = schema["$defs"]
    assert schema["$ref"] == f"#/$defs/{definition}"
    parts = schema["$defs"][definition]["allOf"]
    assert [part["required"] for part in parts] == [["action"], ["tool"], ["args"], ["message"]]
    assert {key: value for part in parts for key, value in part["properties"].items()} == (
        schema["properties"]
    )


# parse_plan


@pytest.mark.parametrize("plan", [
    CALL, FINAL, MORE, CALL | {"message": "Opening it."}, FINAL | {"tool": "open_file"},
    CALL | {"args": {}}, MORE | {"tool": "find_files", "args": {"query": "x"}},
])
def test_valid_plans(plan):
    assert parse_plan(f"\n {json.dumps(plan)} ", TOOLS) == plan


@pytest.mark.parametrize("raw", [
    "", " ", "Sure! I will open it.", json.dumps(CALL)[:-1], f"```json\n{json.dumps(CALL)}\n```",
    json.dumps(CALL) * 2, "{'action': 'call'}", "[" * 100_000, None,
])
def test_text_that_is_not_json(raw):
    with pytest.raises(PlannerError, match="not JSON"):
        parse_plan(raw, TOOLS)


@pytest.mark.parametrize(("plan", "reason"), [
    ([CALL], "the reply"),
    (None, "the reply"),
    ("call", "the reply"),
    ({key: value for key, value in CALL.items() if key != "message"}, "the reply"),
    ({key: value for key, value in CALL.items() if key != "args"}, "the reply"),
    (CALL | {SECRET: 1}, "the reply"),
    (CALL | {"action": "stop"}, '"action"'),
    (CALL | {"action": None}, '"action"'),
    (CALL | {"tool": "run_shell"}, '"tool"'),
    (CALL | {"tool": "read_file"}, '"tool"'),  # A real tool, but not shown on this step.
    (CALL | {"tool": "OPEN_FILE"}, '"tool"'),
    (CALL | {"tool": ""}, '"tool"'),
    (CALL | {"args": None}, '"args"'),
    (CALL | {"args": [SECRET]}, '"args"'),
    (CALL | {"args": f'{{"path": "{SECRET}"}}'}, '"args"'),
    (FINAL | {"message": 5}, '"message"'),
    (CALL | {"tool": None}, "needs a tool"),
    (FINAL | {"message": None}, "needs a message"),
    (FINAL | {"message": ""}, "needs a message"),
    (FINAL | {"message": " \n"}, "needs a message"),
])
def test_invalid_plans_have_a_short_reason_without_the_reply(plan, reason):
    with pytest.raises(PlannerError, match=reason) as error:
        parse_plan(json.dumps(plan), TOOLS)
    assert len(str(error.value)) < 80
    assert SECRET not in str(error.value)


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_numbers_that_are_not_finite(number):
    raw = json.dumps(CALL | {"args": {"n": [0.5]}})
    assert parse_plan(raw, TOOLS)["args"] == {"n": [0.5]}
    with pytest.raises(PlannerError, match="not JSON"):
        parse_plan(raw.replace("0.5", number), TOOLS)


def test_no_tool_can_be_called_if_none_was_shown():
    assert parse_plan(json.dumps(FINAL), ()) == FINAL
    with pytest.raises(PlannerError):
        parse_plan(json.dumps(CALL), ())


# OllamaPlanner


def test_the_model_is_required(tmp_path):
    with pytest.raises(ConfigError, match="ASSISTANT_MODEL"):
        OllamaPlanner(config(tmp_path, ASSISTANT_MODEL=""))


def test_request_body(plan_with, context):
    plan, _, session = plan_with(reply(CALL), ASSISTANT_NUM_CTX="2048")
    assert plan == CALL
    [(url, options)] = session.posts
    assert url == "http://localhost:11434/api/chat"
    assert options == {
        "json": {
            "model": "some-model",
            "messages": [{"role": "user", "content": context.prompt}],
            "stream": False,
            "think": False,
            "format": planner_schema(TOOLS),
            "options": {"temperature": 0, "num_ctx": 2048},
        },
        "timeout": (5, 120),
    }


def test_another_server(plan_with):
    _, _, session = plan_with(reply(CALL), ASSISTANT_OLLAMA_URL="http://127.0.0.1:9/")
    assert session.posts[0][0] == "http://127.0.0.1:9/api/chat"


@pytest.mark.parametrize("valid", [CALL, FINAL, MORE])
def test_valid_reply(plan_with, valid, caplog):
    plan, planner, session = plan_with(reply(valid, prompt_eval_count=55))
    assert plan == valid
    assert len(session.posts) == 1
    stats = planner.last_stats
    assert (stats.attempts, stats.valid) == (1, True)
    assert (stats.prompt_eval_count, stats.estimated_tokens) == (55, 42)
    assert 0 <= stats.latency < 5
    assert caplog.records == []


def test_the_thinking_of_a_model_is_not_part_of_the_plan(plan_with):
    body = {"message": {"content": json.dumps(CALL), "thinking": json.dumps(FINAL)}}
    assert plan_with(response(body))[0] == CALL


INVALID = {
    "text": reply("I will open it."),
    "unknown tool": reply(CALL | {"tool": "run_shell"}),
    "call without a tool": reply(CALL | {"tool": None}),
    "final without a message": reply(FINAL | {"message": None}),
    "cut off": reply(json.dumps(CALL)[:30], done_reason="length"),
    "empty": reply(""),
    "HTTP 500": response({"error": f"cannot load {SECRET}"}, 500),
    "HTTP 404": response({"error": "model not found"}, 404),
    "HTTP 500 with a plan": response({"message": {"content": json.dumps(CALL)}}, 500),
    "not JSON": response(b"<html>"),
    "nested too deeply": response(b"[" * 100_000),
    "a list": response([]),
    "no message": response({"done": True}),
    "message is text": response({"message": "hi"}),
    "content is an object": response({"message": {"content": CALL}}),
}


@pytest.mark.parametrize("invalid", INVALID.values(), ids=INVALID)
def test_invalid_then_valid(plan_with, invalid, caplog):
    plan, planner, session = plan_with(invalid, reply(CALL, prompt_eval_count=77))
    assert plan == CALL
    assert len(session.posts) == 2
    assert session.posts[0] == session.posts[1]
    stats = planner.last_stats
    assert (stats.attempts, stats.valid, stats.prompt_eval_count) == (2, True, 77)
    assert len(caplog.records) == 1


@pytest.mark.parametrize("invalid", INVALID.values(), ids=INVALID)
def test_invalid_twice(plan_with, context, invalid, caplog):
    plan, planner, session = plan_with(invalid, invalid)
    assert plan == FAILED
    assert len(session.posts) == 2
    assert (planner.last_stats.attempts, planner.last_stats.valid) == (2, False)
    assert planner.last_stats.estimated_tokens == 42
    assert len(caplog.records) == 2
    for private in (SECRET, "The whole prompt", "File 1", "open it"):
        assert private not in caplog.text


@pytest.mark.parametrize(("invalid", "reason"), [
    ("text", "not JSON"), ("unknown tool", '"tool"'), ("cut off", "cut off"), ("HTTP 500", "500"),
])
def test_the_reason_is_logged(plan_with, invalid, reason, caplog):
    plan_with(INVALID[invalid], INVALID[invalid])
    assert all(reason in record.message for record in caplog.records)


@pytest.mark.parametrize("error", [
    requests.ConnectTimeout, requests.ReadTimeout, requests.ConnectionError,
    requests.exceptions.ChunkedEncodingError, requests.exceptions.InvalidURL,
])
def test_no_reply_is_not_retried(plan_with, error, caplog):
    plan, planner, session = plan_with(error(f"http://me:password@host {SECRET}"), reply(CALL))
    assert plan == FAILED
    assert len(session.posts) == 1
    stats = planner.last_stats
    assert (stats.attempts, stats.valid, stats.prompt_eval_count) == (1, False, None)
    assert error.__name__ in caplog.text
    assert "password" not in caplog.text and SECRET not in caplog.text


def test_timeout_on_the_second_attempt(plan_with):
    plan, planner, _ = plan_with(reply("no"), requests.ReadTimeout())
    assert plan == FAILED
    assert (planner.last_stats.attempts, planner.last_stats.valid) == (2, False)


def test_a_bug_is_not_reported_as_a_planner_error(plan_with):
    with pytest.raises(ZeroDivisionError):
        plan_with(ZeroDivisionError())


def test_the_returned_error_plan_is_not_shared(plan_with):
    plan_with(requests.ConnectionError())[0]["args"]["path"] = "x"
    assert plan_with(requests.ConnectionError())[0] == FAILED


def test_stats_are_of_the_last_plan(tmp_path, context):
    session = FakeSession(reply(CALL), requests.ConnectionError())
    planner = OllamaPlanner(config(tmp_path), session)
    assert planner.last_stats is None
    planner.plan(context)
    planner.plan(context)
    assert (planner.last_stats.valid, planner.last_stats.prompt_eval_count) == (False, None)


def test_no_stats_are_left_from_an_earlier_plan(tmp_path, context):
    planner = OllamaPlanner(config(tmp_path), FakeSession(reply(CALL), ZeroDivisionError()))
    planner.plan(context)
    with pytest.raises(ZeroDivisionError):
        planner.plan(context)
    assert planner.last_stats is None


@pytest.mark.parametrize(("count", "warns"), [
    (100, False), (899, False), (900, True), (1000, True), (None, False), ("999", False),
])
def test_warning_when_the_prompt_nearly_fills_num_ctx(plan_with, caplog, count, warns):
    plan, planner, _ = plan_with(reply(CALL, prompt_eval_count=count), ASSISTANT_NUM_CTX="1000")
    assert plan == CALL
    assert ["num_ctx" in record.message for record in caplog.records] == [True] * warns
    assert all(record.levelno == logging.WARNING for record in caplog.records)
    assert planner.last_stats.prompt_eval_count == (count if isinstance(count, int) else None)


def test_warning_when_ollama_refuses_a_prompt_that_is_too_long(tmp_path, context, caplog):
    refused = response({"error": "request exceeds the available context size"}, 400)
    # The estimate is 42 tokens.
    OllamaPlanner(config(tmp_path, ASSISTANT_NUM_CTX="40"), FakeSession(refused, refused)).plan(
        context
    )
    assert "num_ctx" in caplog.records[-1].message


# FakePlanner


def test_fake_planner_returns_its_responses_in_order_and_then_fails(tmp_path):
    contexts = [Context(f"prompt {n}", TOOLS, AliasMap([tmp_path]), (), 1, ()) for n in range(4)]
    planner = FakePlanner([CALL, MORE, FINAL])
    assert [planner.plan(context) for context in contexts[:3]] == [CALL, MORE, FINAL]
    with pytest.raises(RuntimeError, match="called 4 times, but has 3 responses"):
        planner.plan(contexts[3])
    assert planner.contexts == contexts


@pytest.mark.parametrize("scripted", [
    CALL | {"tool": "read_file"}, CALL | {"tool": None}, FINAL | {"message": ""}, {}, None,
])
def test_fake_planner_checks_its_responses(context, scripted):
    with pytest.raises(PlannerError):
        FakePlanner([scripted]).plan(context)


def test_fake_planner_gives_every_caller_its_own_plan(context):
    planner = FakePlanner([CALL, CALL])
    planner.plan(context)["args"]["path"] = "changed"
    assert planner.plan(context) == CALL


# scripts/try_planner.py


@pytest.fixture
def script(monkeypatch):
    monkeypatch.setenv("ASSISTANT_MODEL", "some-model")
    monkeypatch.setenv("ASSISTANT_ROOTS", "/does/not/exist")
    return runpy.run_path(str(SCRIPT), run_name="script")


def test_script_prints_one_step_of_ten_dev_requests(script, monkeypatch, capsys):
    prompts = []

    def post(session, url, json, timeout):
        prompts.append(json["messages"][0]["content"])
        return reply(CALL if len(prompts) > 1 else "not a plan", prompt_eval_count=500)

    monkeypatch.setattr(requests.Session, "post", post)
    assert script["main"]() == 0
    assert len(prompts) == 11  # One invalid reply was retried.
    items = json.loads(script["REQUESTS_FILE"].read_text(encoding="utf-8"))
    dev = {item["request"] for item in items if item["split"] == "dev"}
    asked = [prompt.splitlines()[-1] for prompt in prompts[1:]]
    assert len(set(asked)) == 10 and set(asked) <= dev
    lines = capsys.readouterr().out.splitlines()
    for request in asked:
        [line] = [line for line in lines if line.startswith(request + " ")]
        assert "open_file" in line and "yes" in line and " 500 " in line


def test_script_needs_a_model(script, monkeypatch, capsys):
    monkeypatch.delenv("ASSISTANT_MODEL")
    assert script["main"]() == 2
    assert "ASSISTANT_MODEL" in capsys.readouterr().err


@pytest.mark.parametrize(("replies", "no_reply"), [
    ([requests.ReadTimeout()], "timeout"),
    ([requests.ConnectTimeout()], "connection"),
    ([requests.ConnectionError()], "connection"),
    ([reply("no"), requests.ConnectionError()], "connection"),
    ([reply("no"), reply("no")], None),
    ([reply(CALL)], None),
])
def test_stats_say_why_there_was_no_reply(plan_with, replies, no_reply):
    assert plan_with(*replies)[1].last_stats.no_reply == no_reply
