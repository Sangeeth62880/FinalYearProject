import json
import os
import subprocess
import sys

import pytest

from assistant import cli
from assistant.planner import FakePlanner


@pytest.fixture
def home(tmp_path, monkeypatch):
    for name in ("ALLOW_OPEN", "MODEL", "OLLAMA_URL", "NUM_CTX"):
        monkeypatch.delenv(f"ASSISTANT_{name}", raising=False)
    home = tmp_path.resolve() / "home"
    home.mkdir()
    (home / "notes.txt").write_text("line one\r\nline\ttwo \x1b[31m" + "x" * 500)
    monkeypatch.setenv("ASSISTANT_ROOTS", str(home))
    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(tmp_path / "data"))
    return home


@pytest.fixture
def plan(home, monkeypatch):
    """Use a scripted planner instead of the model."""
    monkeypatch.setenv("ASSISTANT_MODEL", "fake")

    def script(*plans):
        monkeypatch.setattr(cli, "OllamaPlanner", lambda config: FakePlanner(plans))

    return script


def call(tool, **args):
    return {"action": "call", "tool": tool, "args": args, "message": None}


def final(message):
    return {"action": "final", "tool": None, "args": {}, "message": message}


def records(tmp_path):
    file = tmp_path / "data" / "memories.jsonl"
    return [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []


def test_steps_and_message(home, tmp_path, plan, capsys):
    plan(call("read_file", path="File 1"), call("open_file", path="File 7"), final("See File 1."))
    assert cli.main(["read my notes"]) == 0
    lines = capsys.readouterr().out.split("\n")
    assert lines[0] == 'read_file {"path": "File 1"}'
    assert lines[1].startswith("  ok: line one line two ?[31mxxx")
    assert lines[1].endswith("xxx...") and len(lines[1]) < 220
    assert lines[2] == 'open_file {"path": "File 7"}'
    assert lines[3].startswith("  failed: Not a label from this request.")
    assert lines[4:] == [f"See {home}/notes.txt.", ""]
    assert [r["kind"] for r in records(tmp_path)] == ["episode"]


def test_debug_prints_prompts_and_what_was_dropped(home, plan, capsys):
    plan(call("read_file", path="File 1"), final("Done."))
    assert cli.main(["read my notes"]) == 0
    assert "# Tools" not in capsys.readouterr().out
    plan(call("read_file", path="File 1"), call("read_file", path="File 1"), final("Done."))
    (home / "notes.txt").write_text("word " * 1000)
    assert cli.main(["--debug", "read my notes"]) == 0
    out = capsys.readouterr().out
    assert out.count("# Tools") == 3
    assert "dropped: nothing" in out
    assert "dropped: history: latest observation shortened" in out


def test_exit_codes(home, plan, capsys):
    plan({"action": "need_more_tools", "tool": None, "args": {}, "message": None})
    assert cli.main(["fly to the moon"]) == 0
    (home / "notes.md").touch()
    plan(call("read_file", path="File 1"))
    assert cli.main(["read my notes"]) == 0
    assert f"- {home}/notes.md\n- {home}/notes.txt\n" in capsys.readouterr().out
    plan(final("planner error"))
    assert cli.main(["read my notes"]) == 1
    plan(*(call("find_files", query=f"q{n}") for n in range(5)))
    assert cli.main(["read my notes"]) == 1


def test_bad_configuration(home, monkeypatch, capsys):
    assert cli.main(["read my notes"]) == 2
    assert "ASSISTANT_MODEL is required" in capsys.readouterr().err
    monkeypatch.delenv("ASSISTANT_ROOTS")
    assert cli.main(["read my notes"]) == 2
    assert cli.main(["--remember", "a", "b"]) == 2
    assert "ASSISTANT_ROOTS is required" in capsys.readouterr().err


@pytest.mark.parametrize("args", [
    [], ["  "], ["a", "b"], ["--file", "x", "a"], ["--remember", "key"], ["--nope", "a"],
    ["a", "--remember", "key", "text"],
])
def test_wrong_usage(home, tmp_path, args, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert "usage:" in capsys.readouterr().err
    assert records(tmp_path) == []


def test_remember(home, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(home)
    assert cli.main(["--remember", "units", "Prefers metric."]) == 0
    assert cli.main(["--remember", "my notes", "The ones.", "--file", "notes.txt"]) == 0
    assert capsys.readouterr().out == (
        'Remembered the preference "units".\nRemembered the reference "my notes".\n'
    )
    assert [(r["kind"], r["key"], r["text"], r["path"], r["source"]) for r in records(tmp_path)] == [
        ("preference", "units", "Prefers metric.", None, "user"),
        ("reference", "my notes", "The ones.", str(home / "notes.txt"), "user"),
    ]


@pytest.mark.parametrize(("file", "reason"), [
    ("missing.txt", "no such file"), ("", "no such file"), (".", "no such file"),
    ("../outside.txt", "outside the allowed roots"), ("link.txt", "outside the allowed roots"),
    (".secret", "hidden"),
])
def test_remember_refuses_a_file_it_could_not_use(home, tmp_path, monkeypatch, capsys, file, reason):
    (tmp_path / "outside.txt").touch()
    (home / "link.txt").symlink_to(tmp_path / "outside.txt")
    (home / ".secret").touch()
    monkeypatch.chdir(home)
    assert cli.main(["--remember", "key", "text", "--file", file]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Not remembered: ") and reason in captured.err
    assert records(tmp_path) == []


def test_remember_that_cannot_be_stored(home, tmp_path, monkeypatch, capsys):
    assert cli.main(["--remember", "key", ""]) == 2
    assert cli.main(["--remember", "key", f"see {home}/notes.txt"]) == 2
    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(home / "data"))
    assert cli.main(["--remember", "key", "text"]) == 2
    assert "set ASSISTANT_DATA_DIR to a folder outside" in capsys.readouterr().err
    assert not (home / "data").exists()
    (tmp_path / "file").touch()
    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(tmp_path / "file"))
    assert cli.main(["--remember", "key", "text"]) == 1
    assert "Not remembered: " in capsys.readouterr().err


def test_a_request_still_works_when_nothing_can_be_remembered(home, plan, monkeypatch):
    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(home / "data"))
    plan(call("read_file", path="File 1"), final("Done."))
    assert cli.main(["read my notes"]) == 0
    assert not (home / "data").exists()


def test_a_memory_file_that_is_a_link(home, plan, tmp_path, monkeypatch, capsys, caplog):
    """--remember says why it failed, and a request works without remembering anything."""
    other, data = tmp_path / "other.txt", tmp_path / "linked"
    other.write_bytes(b"mine")
    data.mkdir()
    (data / "memories.jsonl").symlink_to(other)
    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(data))
    assert cli.main(["--remember", "key", "text"]) == 2
    assert "Not remembered: the memory store is a link" in capsys.readouterr().err
    plan(call("read_file", path="File 1"), final("Done."))
    assert cli.main(["read my notes"]) == 0
    assert "the episode was not remembered: the memory store is a link" in caplog.text
    assert other.read_bytes() == b"mine"


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_text_that_cannot_be_printed_does_not_crash(home, encoding):
    code = (
        "import sys; from assistant import cli; from assistant.planner import FakePlanner\n"
        "cli.OllamaPlanner = lambda config: FakePlanner(["
        "{'action': 'call', 'tool': 'find_files', 'args': {'query': 'zebra \\ud800'}, 'message': None},"
        "{'action': 'final', 'tool': None, 'args': {}, 'message': 'It is \\u00e9 \\ud800 File 1.'}])\n"
        "sys.exit(cli.main(['--debug', 'find zebra']))"
    )
    try:
        (home / "zebra \udcff\x1b.txt").touch()
    except (OSError, UnicodeEncodeError):
        pytest.skip("the file system refuses such names")
    env = {**os.environ, "ASSISTANT_MODEL": "fake", "PYTHONIOENCODING": encoding}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, check=False)
    assert (done.returncode, done.stderr) == (0, b"")
    assert b"\\udcff?.txt." in done.stdout and b"\x1b" not in done.stdout


@pytest.mark.parametrize("args", ["--debug 'read my notes'", "'read my notes'"])
@pytest.mark.parametrize("target", [">&-", "> /dev/full", "| true"])
def test_an_output_that_cannot_be_written_ends_quietly(home, tmp_path, args, target):
    code = tmp_path / "run.py"
    code.write_text(
        "import sys, time; from assistant import cli; from assistant.planner import FakePlanner\n"
        "cli.OllamaPlanner = lambda config: FakePlanner(["
        "{'action': 'final', 'tool': None, 'args': {}, 'message': 'Done.'}])\n"
        "time.sleep(0.2)\n"  # So that "true" has ended.
        "sys.exit(cli.main())"
    )
    command = f"{{ '{sys.executable}' '{code}' {args}; echo $? >&2; }} {target}"
    env = {**os.environ, "ASSISTANT_MODEL": "fake"}
    done = subprocess.run(["sh", "-c", command], env=env, capture_output=True, check=False)
    assert done.stderr == b"1\n"


def test_an_error_message_that_cannot_be_written_keeps_the_exit_code(home):
    env = {**os.environ, "ASSISTANT_ROOTS": ""}
    for target in ("2>&-", "2> /dev/full"):
        command = f"'{sys.executable}' -m assistant x {target}"
        assert subprocess.run(["sh", "-c", command], env=env, check=False).returncode == 2
