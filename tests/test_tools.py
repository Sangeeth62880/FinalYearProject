import os
import subprocess

import pytest

from assistant.config import Config
from assistant.tools import builtin
from assistant.tools.registry import Registry, build_registry
from assistant.types import ToolSpec


@pytest.fixture
def root(tmp_path):
    root = tmp_path.resolve() / "home"
    root.mkdir()
    return root


@pytest.fixture
def popen(monkeypatch):
    """Record Popen calls instead of starting anything."""
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: calls.append((args, kwargs)))
    return calls


def make_config(*roots, **env):
    return Config.from_env({"ASSISTANT_ROOTS": ":".join(map(str, roots)), **env})


def make_file(path, content=b""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def run(config, name, **args):
    """Validate the arguments and call the tool through the registry, with string paths."""
    registry = build_registry(config)
    args = {key: str(v) if isinstance(v, os.PathLike) else v for key, v in args.items()}
    assert registry.validate_args(name, args) == []
    return registry.get(name)[1](**args)


def assert_lists(result, paths, truncated=False):
    assert result.ok
    assert result.output.split("\n") == [str(path) for path in paths]
    assert result.paths == tuple(paths)
    assert result.truncated is truncated


# Registry


def make_spec(name):
    return ToolSpec(name, "d", (), {"type": "object"}, "low", ())


def test_register_get_and_order():
    registry = Registry()
    specs = [make_spec(name) for name in ("b", "a", "c")]
    for spec in specs:
        registry.register(spec, print)
    assert registry.all() == specs
    assert registry.get("a") == (specs[1], print)


def test_duplicate_name():
    registry = Registry()
    registry.register(make_spec("a"), print)
    with pytest.raises(ValueError, match="a"):
        registry.register(make_spec("a"), len)
    assert registry.get("a")[1] is print


def test_unknown_name():
    with pytest.raises(KeyError):
        Registry().get("nope")
    with pytest.raises(KeyError):
        Registry().validate_args("nope", {})


def test_builtin_specs(root):
    specs = build_registry(make_config(root)).all()
    assert {spec.name: spec.path_args for spec in specs} == {
        "list_files": ("path",), "find_files": ("folder",),
        "read_file": ("path",), "open_file": ("path",),
    }
    for spec in specs:
        assert spec.risk == "low"
        assert len(set(spec.examples)) == 3
        assert spec.parameters["type"] == "object"
        assert spec.parameters["additionalProperties"] is False
        descriptions = [p["description"] for p in spec.parameters["properties"].values()]
        for text in [spec.description, *descriptions]:
            assert text and "\n" not in text


@pytest.mark.parametrize(("name", "args", "mentions"), [
    ("list_files", {}, "path"),
    ("find_files", {"folder": "/x"}, "query"),
    ("list_files", {"path": 5}, "path"),
    ("find_files", {"query": ["a"]}, "query"),
    ("read_file", {"path": "/x", "max_chars": "5"}, "max_chars"),
    ("read_file", {"path": "/x", "max_chars": True}, "max_chars"),
    ("read_file", {"path": "/x", "max_chars": 0}, "max_chars"),
    ("read_file", {"path": "/x", "max_chars": 4001}, "max_chars"),
    ("open_file", {"path": "/x", "force": True}, "force"),
])
def test_invalid_args(root, name, args, mentions):
    errors = build_registry(make_config(root)).validate_args(name, args)
    assert len(errors) == 1
    assert mentions in errors[0]


def test_args_that_are_not_an_object(root):
    assert build_registry(make_config(root)).validate_args("list_files", ["/x"])


@pytest.mark.parametrize("max_chars", [1, 4000])
def test_max_chars_limits_are_valid(root, max_chars):
    args = {"path": "/x", "max_chars": max_chars}
    assert build_registry(make_config(root)).validate_args("read_file", args) == []


# All tools


@pytest.mark.parametrize(("name", "arg"), [
    ("list_files", "path"), ("find_files", "folder"), ("read_file", "path"), ("open_file", "path"),
])
def test_escapes_raise(root, popen, name, arg):
    config = make_config(root, ASSISTANT_ALLOW_OPEN="1")
    outside = make_file(root.parent / "outside" / "secret.txt", b"secret")
    (root / "file_link").symlink_to(outside)
    (root / "folder_link").symlink_to(outside.parent)
    extra = {"query": "secret"} if name == "find_files" else {}
    for path in (outside, outside.parent, root / ".." / "outside" / "secret.txt",
                 root / "file_link", root / "folder_link", root / "folder_link" / "secret.txt"):
        with pytest.raises(PermissionError):
            run(config, name, **{arg: path}, **extra)
    assert popen == []


@pytest.mark.parametrize(("name", "arg"), [
    ("list_files", "path"), ("find_files", "folder"), ("read_file", "path"), ("open_file", "path"),
])
def test_missing_path(root, name, arg):
    extra = {"query": "x"} if name == "find_files" else {}
    result = run(make_config(root), name, **{arg: root / "nope"}, **extra)
    assert (result.ok, result.output, result.paths) == (False, "No such file or folder.", ())


# list_files


def test_list_folders_first_then_files_by_name(root):
    files = [make_file(root / name) for name in ("b.txt", "a file.txt")]
    folders = [make_file(root / name / "inner.txt").parent for name in ("z", "c")]
    result = run(make_config(root), "list_files", path=root)
    assert_lists(result, [*reversed(folders), *reversed(files)])


def test_list_skips_hidden_escaping_and_broken_entries(root):
    config = make_config(root)
    visible = make_file(root / "notes.txt")
    hidden = make_file(root / ".env")
    make_file(root / ".git" / "config")
    (root / "to_hidden").symlink_to(hidden)
    (root / "to_outside").symlink_to(make_file(root.parent / "secret.txt"))
    (root / "to_outside_folder").symlink_to(root.parent)
    (root / "dangling").symlink_to(root / "nope")
    (root / "loop").symlink_to(root / "loop")
    (root / "to_visible").symlink_to(visible)
    os.mkfifo(root / "pipe")
    result = run(config, "list_files", path=root)
    assert_lists(result, [visible, root / "to_visible"])


def test_list_inside_a_hidden_folder_shows_nothing(root):
    make_file(root / ".git" / "docs" / "config")
    result = run(make_config(root), "list_files", path=root / ".git" / "docs")
    assert (result.ok, result.paths) == (True, ())


def test_list_empty_folder(root):
    result = run(make_config(root), "list_files", path=root)
    assert (result.ok, result.output) == (True, "No visible files or folders.")
    assert (result.truncated, result.paths) == (False, ())


def test_list_a_file(root):
    result = run(make_config(root), "list_files", path=make_file(root / "a.txt"))
    assert (result.ok, result.output) == (False, "Not a folder.")


@pytest.mark.parametrize(("count", "truncated"), [(30, False), (31, True)])
def test_list_cap(root, count, truncated):
    files = [make_file(root / f"{i:02}.txt") for i in range(count)]
    make_file(root / ".hidden")
    assert_lists(run(make_config(root), "list_files", path=root), files[:30], truncated)


def test_list_os_error_is_a_failure_without_the_path(root, monkeypatch):
    def deny(self):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(builtin.Path, "iterdir", deny)
    result = run(make_config(root), "list_files", path=root)
    assert (result.ok, result.output) == (False, "Cannot list the folder: Permission denied.")


# find_files


def test_find_every_word_in_name_or_parent_folder(root):
    match = make_file(root / "Work Stuff" / "deep" / "My Report.TXT")
    make_file(root / "Work Stuff" / "other.txt")
    make_file(root / "report.txt")
    assert_lists(run(make_config(root), "find_files", query="REPORT work"), [match])


def test_find_ignores_names_at_or_above_the_root(root):
    make_file(root / "notes.txt")
    result = run(make_config(root), "find_files", query=root.name)
    assert (result.ok, result.output, result.paths) == (True, "No matching files.", ())


def test_find_inside_a_folder_still_matches_folders_above_it(root):
    match = make_file(root / "work" / "2023" / "report.txt")
    make_file(root / "work" / "2024" / "report.txt")
    result = run(make_config(root), "find_files", query="work report", folder=root / "work/2023")
    assert_lists(result, [match])


def test_find_returns_files_only(root):
    match = make_file(root / "notes" / "a.txt")
    (root / "notes" / "notes_empty").mkdir()
    assert_lists(run(make_config(root), "find_files", query="notes"), [match])


def test_find_skips_hidden_escaping_and_broken_entries(root):
    visible = make_file(root / "note.txt")
    hidden = make_file(root / ".git" / "docs" / "note.txt")
    make_file(root / ".note")
    make_file(root.parent / "outside" / "note.txt")
    (root / "note_hidden").symlink_to(hidden)
    (root / "note_outside").symlink_to(root.parent / "outside" / "note.txt")
    (root / "note_folder").symlink_to(root.parent / "outside")
    (root / "note_dangling").symlink_to(root / "nope")
    (root / "note_loop").symlink_to(root / "note_loop")
    (root / "parent_loop").symlink_to(root)
    config = make_config(root)
    assert_lists(run(config, "find_files", query="note"), [visible])
    assert run(config, "find_files", query="note", folder=hidden.parent).paths == ()


@pytest.mark.parametrize("query", ["", "  "])
def test_find_blank_query_matches_nothing(root, query):
    make_file(root / "notes.txt")
    assert run(make_config(root), "find_files", query=query).output == "No matching files."


def test_find_in_a_file(root):
    file = make_file(root / "a.txt")
    result = run(make_config(root), "find_files", query="a", folder=file)
    assert (result.ok, result.output) == (False, "Not a folder.")


@pytest.mark.parametrize(("count", "truncated"), [(10, False), (11, True)])
def test_find_cap(root, count, truncated):
    files = [make_file(root / f"note {i:02}.txt") for i in range(count)]
    assert_lists(run(make_config(root), "find_files", query="note"), files[:10], truncated)


def test_find_in_several_roots(root):
    other = root.parent / "other"
    files = [make_file(root / "note_b.txt"), make_file(other / "note_a.txt")]
    config = make_config(root, other)
    assert_lists(run(config, "find_files", query="note"), files[::-1])
    assert_lists(run(config, "find_files", query="note", folder=other), files[1:])


@pytest.mark.parametrize("inner_first", [True, False])
def test_find_in_overlapping_roots_has_no_duplicates(root, inner_first):
    file = make_file(root / "docs" / "note.txt")
    roots = [file.parent, root] if inner_first else [root, file.parent]
    assert_lists(run(make_config(*roots), "find_files", query="docs note"), [file])


def test_find_logs_unreadable_folders(root, monkeypatch, caplog):
    file = make_file(root / "note.txt")
    make_file(root / "locked" / "note.txt")
    scandir = os.scandir

    def deny_locked(path):
        if os.path.basename(path) == "locked":
            raise PermissionError(13, "Permission denied", path)
        return scandir(path)

    monkeypatch.setattr(os, "scandir", deny_locked)
    assert_lists(run(make_config(root), "find_files", query="note"), [file])
    assert "Permission denied" in caplog.text


# read_file


def test_read_file_with_spaces_in_its_name(root):
    file = make_file(root / "my notes.txt", "see /etc/passwd\r\ncafé".encode())
    result = run(make_config(root), "read_file", path=file)
    assert (result.ok, result.output) == (True, "see /etc/passwd\r\ncafé")
    assert (result.truncated, result.paths) == (False, ())


@pytest.mark.parametrize("char", ["a", "é", "😀"])
@pytest.mark.parametrize("extra", [0, 1])
def test_read_truncation_counts_characters(root, char, extra):
    file = make_file(root / "a.txt", (char * (4000 + extra)).encode())
    result = run(make_config(root), "read_file", path=file, max_chars=4000)
    assert (result.output, result.truncated) == (char * 4000, extra == 1)


@pytest.mark.parametrize(("size", "truncated"), [(2000, False), (2001, True)])
def test_read_default_limit(root, size, truncated):
    result = run(make_config(root), "read_file", path=make_file(root / "a.txt", b"a" * size))
    assert (len(result.output), result.truncated) == (2000, truncated)


def test_read_accepts_a_whole_float(root):
    file = make_file(root / "a.txt", b"abc")
    assert run(make_config(root), "read_file", path=file, max_chars=2.0).output == "ab"


@pytest.mark.parametrize("max_chars", [-2, -1, 0, 4001])
def test_read_rejects_a_bad_limit_without_schema_validation(root, max_chars):
    file = make_file(root / "a.txt", b"abc")
    result = builtin.read_file(file, max_chars, config=make_config(root))
    assert (result.ok, result.output) == (False, "max_chars must be from 1 to 4000.")


def test_read_does_not_load_the_whole_file(root, monkeypatch):
    file = make_file(root / "big.txt", b"a" * 1_000_000)
    positions = []
    real_open = builtin.Path.open

    def spy(self, *args, **kwargs):
        raw = real_open(self, *args, **kwargs)
        real_close = raw.close

        def close():
            if not raw.closed:
                positions.append(raw.tell())
            real_close()

        raw.close = close
        return raw

    monkeypatch.setattr(builtin.Path, "open", spy)
    assert run(make_config(root), "read_file", path=file, max_chars=10).truncated
    assert positions and max(positions) < 100_000


def test_read_empty_file(root):
    result = run(make_config(root), "read_file", path=make_file(root / "a.txt"))
    assert (result.ok, result.output, result.truncated) == (True, "", False)


def test_read_replaces_invalid_utf8(root):
    file = make_file(root / "a.txt", b"a\xffb")
    assert run(make_config(root), "read_file", path=file).output == "a\ufffdb"


def test_read_binary_check_covers_the_first_1024_bytes(root):
    config = make_config(root)
    binary = make_file(root / "a.bin", b"a" * 1023 + b"\0")
    result = run(config, "read_file", path=binary)
    assert (result.ok, result.output) == (False, "Not a text file.")
    later = make_file(root / "b.txt", b"a" * 1024 + b"\0")
    assert run(config, "read_file", path=later).ok


def test_read_folder_or_pipe(root):
    os.mkfifo(root / "pipe")
    for path in (root, root / "pipe"):
        result = run(make_config(root), "read_file", path=path)
        assert (result.ok, result.output) == (False, "Not a regular file.")


def test_read_os_error_is_a_failure_without_the_path(root, monkeypatch):
    def deny(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    file = make_file(root / "a.txt")
    monkeypatch.setattr(builtin.Path, "open", deny)
    result = run(make_config(root), "read_file", path=file)
    assert (result.ok, result.output) == (False, "Cannot read the file: Permission denied.")


# open_file


@pytest.mark.parametrize("env", [{}, {"ASSISTANT_ALLOW_OPEN": "true"}])
def test_open_is_a_dry_run_by_default(root, popen, env):
    file = make_file(root / "my notes.txt")
    result = run(make_config(root, **env), "open_file", path=file)
    assert (result.ok, result.output, result.paths) == (True, f"would open: {file}", (file,))
    assert popen == []


def test_open_when_allowed(root, popen):
    file = make_file(root / "my notes; rm -rf.txt")
    result = run(make_config(root, ASSISTANT_ALLOW_OPEN="1"), "open_file", path=file)
    assert (result.ok, result.output, result.paths) == (True, f"opening: {file}", (file,))
    [(args, kwargs)] = popen
    assert args == (["xdg-open", str(file)],)
    assert not kwargs.get("shell")


def test_open_without_xdg_open_installed(root, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "xdg-open")

    monkeypatch.setattr(subprocess, "Popen", missing)
    file = make_file(root / "a.txt")
    result = run(make_config(root, ASSISTANT_ALLOW_OPEN="1"), "open_file", path=file)
    assert result.ok is False
    assert result.output == "Cannot start xdg-open: No such file or directory."
