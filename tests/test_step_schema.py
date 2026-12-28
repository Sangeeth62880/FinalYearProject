"""The schema that holds the model to the tools and labels shown on a step."""

import json
import os

import pytest
import requests
from jsonschema import Draft202012Validator

from assistant.config import Config
from assistant.context.aliases import AliasMap
from assistant.context.assembler import build_context
from assistant.planner import OllamaPlanner, PlannerError, parse_plan, step_schema
from assistant.tools.builtin import FIND_FILES, LIST_FILES, OPEN_FILE, READ_FILE
from assistant.types import FileCandidate, Memory, Observation, Step, ToolCall, ToolSpec

TOOLS = (LIST_FILES, FIND_FILES, READ_FILE, OPEN_FILE)
FILES = ("File 1", "File 1 (a.txt)", "File 12", "File 12 (b.txt)")
FOLDERS = ("Folder 1", "Folder 1 (home)")
FINAL = {"action": "final", "tool": None, "args": {}, "message": "It is in File 1."}
MORE = {"action": "need_more_tools", "tool": None, "args": {}, "message": None}


def call(tool, message=None, **args):
    return {"action": "call", "tool": tool, "args": args, "message": message}


def fits(plan, schema):
    try:
        assert parse_plan(json.dumps(plan), (), schema) == plan
    except PlannerError:
        return False
    return True


def fits_for_ollama(plan, schema):
    """Whether the part that Ollama makes a grammar from allows the plan. It follows only "$ref"."""
    [name] = schema["$defs"]
    assert schema["$ref"] == f"#/$defs/{name}"
    return Draft202012Validator(schema["$defs"][name]).is_valid(plan)


@pytest.mark.parametrize("plan", [
    call("list_files", path="Folder 1"), call("list_files", path="Folder 1 (home)"),
    call("find_files", query="x"), call("find_files", query="x", folder="Folder 1"),
    call("read_file", path="File 12 (b.txt)"), call("read_file", path="File 1", max_chars=4000),
    call("open_file", "Opening it.", path="File 12"), FINAL, MORE, MORE | {"message": "No tool."},
])
def test_plans_that_fit_the_step(plan):
    schema = step_schema(TOOLS, FILES, FOLDERS)
    Draft202012Validator.check_schema(schema)
    assert fits(plan, schema)
    assert fits_for_ollama(plan, schema)


@pytest.mark.parametrize("plan", [
    # Paths that are no label.
    *(call("open_file", path=path) for path in (
        "File 2", "File 1 (b.txt)", "a.txt", "file 1", "File 1/a.txt", "/etc/passwd", "", None, 1,
        ["File 1"], "File 1 ",
    )),
    call("list_files", path="Folder 1/downloads"),
    call("find_files", query="x", folder="docs"), call("find_files", query="x", folder=None),
    # The wrong kind of label.
    call("read_file", path="Folder 1"), call("read_file", path="Folder 1 (home)"),
    call("list_files", path="File 1"), call("find_files", query="x", folder="File 1"),
    # Arguments that are not those of the tool.
    call("open_file"), call("find_files"), call("find_files", folder="Folder 1"),
    call("open_file") | {"args": {"path": "File 1", "message": "hi"}}, call("open_file", path="File 1", max_chars=5),
    call("list_files", path="Folder 1", query="x"), call("find_files", query=5),
    *(call("read_file", path="File 1", max_chars=n) for n in (0, 4001, "5", 1.5)),
    call("read_file", path="File 1", args={"path": "File 1"}),
    # Keys that do not go together.
    call(None), call("run_shell"), FINAL | {"tool": "open_file"}, FINAL | {"args": {"a": 1}},
    FINAL | {"message": None}, FINAL | {"message": ""}, MORE | {"tool": "open_file"},
])
def test_plans_that_do_not_fit_the_step(plan):
    schema = step_schema(TOOLS, FILES, FOLDERS)
    assert not fits(plan, schema)
    assert not fits_for_ollama(plan, schema)


def test_only_shown_tools():
    schema = step_schema([OPEN_FILE], FILES, FOLDERS)
    assert fits(call("open_file", path="File 1"), schema)
    assert not fits(call("read_file", path="File 1"), schema)


def test_a_tool_that_lacks_a_label_cannot_be_called():
    schema = step_schema(TOOLS, (), FOLDERS)
    for path in ("File 1", "Folder 1", None):
        assert not fits(call("read_file", path=path), schema)
    assert "read_file" not in json.dumps(schema)
    assert not fits(call("open_file", path="File 1"), schema)
    for plan in (call("list_files", path="Folder 1"), call("find_files", query="x"),
                 call("open_file", path="Folder 1"), FINAL, MORE):
        assert fits(plan, schema)
    # An argument that can be left out has to be.
    schema = step_schema(TOOLS, FILES, ())
    assert fits(call("find_files", query="x"), schema)
    for folder in ("Folder 1", "File 1", None):
        assert not fits(call("find_files", query="x", folder=folder), schema)
    assert not fits(call("list_files", path="Folder 1"), schema)


def test_no_tool_can_be_called_but_other_tools_can_be_asked_for():
    schema = step_schema([OPEN_FILE], (), ())
    assert fits(FINAL, schema) and fits(MORE, schema)
    assert not fits(call("open_file", path="File 1"), schema)


def test_without_tools_only_a_final_answer_is_possible():
    schema = step_schema((), FILES, FOLDERS)
    assert fits(FINAL, schema) and fits_for_ollama(FINAL, schema)
    for plan in (MORE, call("open_file", path="File 1"), call(None), FINAL | {"message": ""}):
        assert not fits(plan, schema) and not fits_for_ollama(plan, schema)
    assert parse_plan(json.dumps(FINAL), ()) == FINAL
    with pytest.raises(PlannerError):
        parse_plan(json.dumps(MORE), ())


@pytest.mark.parametrize(("description", "files", "folders"), [
    ("The file to open.", True, False), ("Files to join.", True, False),
    ("The folder to list.", False, True), ("A directory.", False, True),
    ("The file or folder to open.", True, True), ("The directory of the file.", True, True),
    ("What to open.", True, True), ("The profile to use.", True, True), (None, True, True),
])
def test_the_kind_of_label_follows_from_the_description(description, files, folders):
    parameter = {"type": "string"} | ({"description": description} if description else {})
    tool = ToolSpec("t", "A tool.", (), {
        "type": "object", "properties": {"p": parameter}, "required": ["p"],
    }, "low", ("p",))
    schema = step_schema([tool], FILES, FOLDERS)
    assert fits(call("t", p="File 1"), schema) is files
    assert fits(call("t", p="Folder 1"), schema) is folders


def test_other_tools():
    """Tools without parameters, and tools whose own schema is less strict or says less."""
    bare = ToolSpec("bare", "A tool.", (), {"type": "object"}, "low", ())
    loose = ToolSpec("loose", "A tool.", (), {"type": "object", "required": ["p"]}, "low", ("p",))
    schema = step_schema([bare, loose], FILES, FOLDERS)
    assert fits(call("bare"), schema) and not fits(call("bare", x=1), schema)
    assert fits(call("loose", p="File 1"), schema)
    assert not fits(call("loose", p="x"), schema) and not fits(call("loose"), schema)
    assert bare.parameters == {"type": "object"}
    assert OPEN_FILE.parameters["properties"]["path"].keys() == {"type", "description"}


def test_the_tool_comes_before_the_args_even_if_ollama_sorts_the_keys():
    schema = json.loads(json.dumps(step_schema(TOOLS, FILES, FOLDERS), sort_keys=True))
    plans = schema["$defs"]["plan"]["anyOf"]
    assert len(plans) == 6
    for plan in plans:
        assert [part["required"] for part in plan["allOf"]] == [
            ["action"], ["tool"], ["args"], ["message"]
        ]


# What the model can see


@pytest.fixture
def home(tmp_path):
    home = tmp_path.resolve() / "home"
    home.mkdir()
    return home


@pytest.fixture
def aliases(home):
    return AliasMap([home])


@pytest.fixture
def build(aliases):
    def run(request="open it", tools=TOOLS, files=(), memories=(), history=(), **options):
        return build_context(request, tools, aliases, files, memories, history, **options)

    return run


def make(home, name):
    path = home / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def candidate(path):
    return FileCandidate(path, os.path.isdir(path), 1.0, 0.0)


def step(tool, output, **args):
    return Step(ToolCall(tool, args), Observation(True, output))


def test_labels_of_candidates_roots_and_memories(home, build):
    found, remembered = make(home, "docs/a.txt"), make(home, "b.txt")
    memory = Memory("1", "reference", "k", "The one.", remembered, "user", "2026-01-01")
    context = build(files=[candidate(found)], memories=[memory])
    assert context.files == ("File 1", "File 1 (a.txt)", "File 2", "File 2 (b.txt)")
    assert context.folders == ("Folder 1", "Folder 1 (home)", "Folder 2", "Folder 2 (docs)")
    assert context.tools == TOOLS


def test_a_label_that_is_not_in_the_prompt_is_left_out(home, aliases, build):
    files = [make(home, f"{'long name ' * 20}{n}.txt") for n in range(5)]
    candidates = [candidate(file) for file in files]
    room = build(files=candidates).token_count
    context = build(files=candidates, budget=room - 50)
    assert context.dropped == ("file candidate File 5", "file candidate File 4")
    assert [form for form in context.files if "(" not in form] == ["File 1", "File 2", "File 3"]


def test_labels_in_the_rules_and_the_request_are_not_shown_labels(home, aliases, build):
    for name in ("a.txt", "b.txt"):
        aliases.alias_for(make(home, name))
    context = build(request='open "File 1" or File 2 (b.txt)')
    assert '"File 1"' in context.prompt
    assert context.files == ()


def test_labels_of_the_steps(home, aliases, build):
    for name in ("a.txt", "b.txt", "c.txt"):
        aliases.alias_for(make(home, name))
    find = step("find_files", "File 1 (a.txt)\nFile 2 (b.txt)", query="x")
    read = step("read_file", 'See "File 3", "File 1" and File 3 (other.txt).', path="File 2")
    assert [f for f in build(history=[find, read]).files if "(" not in f] == ["File 1", "File 2"]
    # A label that is only in the call of a step can be used again. One that is only mentioned in
    # the text of a file is not a label.
    assert build(history=[read]).files == ("File 2", "File 2 (b.txt)")
    # The first step is only shown as "find_files -> ok, 2 results", or as "read_file -> ok".
    long = step("read_file", "word " * 500, path="File 2")
    for first in (find, step("read_file", "x", path="File 1")):
        context = build(history=[first, long])
        assert "history: step 1 compressed" in context.dropped
        assert context.files == ("File 2", "File 2 (b.txt)")


def test_file_12_is_not_file_1(home, aliases, build):
    for number in range(12):
        aliases.alias_for(make(home, f"{number}.txt"))
    context = build(history=[step("read_file", "x", path="File 12")])
    assert context.files == ("File 12", "File 12 (11.txt)")


@pytest.mark.parametrize("name", [
    'q"uote.txt', "back\\slash\\n.txt", "ünï 日本.txt", "x" * 200 + ".txt", "new\nline.txt",
    "a (1).txt", "{}[]|.txt",
])
def test_odd_names(home, aliases, build, name):
    """Every form that is offered means the file, and nothing more of the path is in the schema."""
    file = make(home, f"secret folder/{name}")
    context = build(files=[candidate(file)])
    assert len(context.files) == 2
    schema = step_schema(context.tools, context.files, context.folders)
    for form in context.files:
        assert aliases.resolve(form) == file
        assert fits(call("open_file", path=form), schema)
    assert not aliases.contains_root(json.dumps(schema))


@pytest.mark.parametrize("name", [
    'say "hi".txt', "b\\c.txt", '\\"', "\\u0041.txt", "ünï 日本 😀.txt", 'ünï "日本".txt', 'x"' * 100 + ".txt",
    "new\nline\t.txt", "a  b.txt", "it's {}.txt", "plain.txt",
])
@pytest.mark.parametrize("is_folder", [False, True])
def test_a_label_that_is_only_in_the_call_of_a_step(home, aliases, build, name, is_folder):
    """The call is shown as JSON, in which quotes and backslashes are escaped."""
    path = home / name
    path.mkdir() if is_folder else path.touch()
    label, display = aliases.alias_for(path), aliases.describe(path)
    other = step("find_files", "No matching files.", query="x")
    for form in (label, display):
        call_step = step("open_file", "text", path=form)
        for history in ([call_step], [call_step, other]):  # As the latest step, and before it.
            context = build(history=history)
            assert {label, display} <= {*context.files, *context.folders}
            schema = step_schema(context.tools, context.files, context.folders)
            assert fits(call("open_file", path=display), schema)
        long = step("read_file", "word " * 500, query="x")
        compressed = build(history=[call_step, long])
        assert "history: step 1 compressed" in compressed.dropped
        assert label not in {*compressed.files, *compressed.folders}


def test_the_built_in_tools_take_the_labels_they_can_use():
    schema = step_schema(TOOLS, FILES, FOLDERS)
    kinds = {tool: (fits(call(tool, path="File 1"), schema), fits(call(tool, path="Folder 1"), schema))
             for tool in ("list_files", "read_file", "open_file")}
    assert kinds == {"list_files": (False, True), "read_file": (True, False),
                     "open_file": (True, True)}


# The client


class Session:
    def __init__(self, *plans):
        self.plans = list(plans)
        self.bodies = []

    def post(self, url, json, timeout):
        self.bodies.append(json)
        response = requests.Response()
        response.status_code = 200
        response._content = _dumps({"message": {"content": _dumps(self.plans.pop(0))}})
        return response


def _dumps(value):
    text = json.dumps(value)
    return text if isinstance(value, dict) and "action" in value else text.encode()


def test_the_planner_sends_and_checks_the_schema_of_the_step(home, build):
    good, bad = call("open_file", path="File 1"), call("open_file", path="File 1/x")
    session = Session(bad, good)
    config = Config.from_env({"ASSISTANT_ROOTS": str(home), "ASSISTANT_MODEL": "m"})
    planner = OllamaPlanner(config, session)
    context = build(files=[candidate(make(home, "a.txt"))])
    assert planner.plan(context) == good
    assert planner.last_stats.attempts == 2
    assert session.bodies[0]["format"] == step_schema(TOOLS, context.files, context.folders)
    assert str(home) not in json.dumps(session.bodies)
