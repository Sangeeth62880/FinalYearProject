import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from assistant.config import Config
from assistant.tools import builtin
from assistant.tools.registry import Registry, build_registry

TOOL_NAMES = ["list_files", "find_files", "read_file", "open_file"]


@pytest.fixture
def root(tmp_path):
    root = tmp_path.resolve() / "home"
    root.mkdir()
    return root


@pytest.fixture
def config(root):
    return Config.from_env({"ASSISTANT_ROOTS": str(root)})


@pytest.fixture
def run(config):
    registry = build_registry(config)
    return lambda name, **args: registry.get(name)[1](**args)


@pytest.fixture
def popen_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: calls.append((args, kwargs)))
    return calls


def make_file(path, content=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def assert_lists(result, paths, truncated=False):
    assert result.ok
    assert result.paths == tuple(paths)
    assert result.output == "\n".join(map(str, paths))
    assert result.truncated is truncated


# Registry


def test_built_in_specs(config):
    specs = build_registry(config).all()
    assert [spec.name for spec in specs] == TOOL_NAMES
    assert [spec.path_args for spec in specs] == [("path",), ("folder",), ("path",), ("path",)]
    for spec in specs:
        assert spec.risk == "low"
        assert spec.description and "\n" not in spec.description
        assert len(set(spec.examples)) == 3
        assert spec.parameters["type"] == "object"
        assert spec.parameters["additionalProperties"] is False
        assert set(spec.path_args) <= set(spec.parameters["properties"])
        for schema in spec.parameters["properties"].values():
            assert schema["description"] and "\n" not in schema["description"]


def test_register_get_and_order():
    registry = Registry()
    registry.register(builtin.READ_FILE, builtin.read_file)
    registry.register(builtin.LIST_FILES, builtin.list_files)
    assert registry.get("read_file") == (builtin.READ_FILE, builtin.read_file)
    assert registry.all() == [builtin.READ_FILE, builtin.LIST_FILES]


def test_duplicate_name(config):
    with pytest.raises(ValueError, match="read_file"):
        build_registry(config).register(builtin.READ_FILE, builtin.read_file)


def test_unknown_name(config):
    registry = build_registry(config)
    with pytest.raises(KeyError):
        registry.get("delete_file")
    with pytest.raises(KeyError):
        registry.validate_args("delete_file", {})


@pytest.mark.parametrize(("name", "args"), [
    ("list_files", {"path": "Folder 1"}),
    ("find_files", {"query": "notes"}),
    ("find_files", {"query": "notes", "folder": "Folder 1"}),
    ("read_file", {"path": "File 1"}),
    ("read_file", {"path": "File 1", "max_chars": 1}),
    ("read_file", {"path": "File 1", "max_chars": 4000}),
    ("open_file", {"path": "File 1"}),
])
def test_valid_args(config, name, args):
    assert build_registry(config).validate_args(name, args) == []


@pytest.mark.parametrize(("name", "args", "expected"), [
    ("list_files", {}, "'path' is a required property"),
    ("find_files", {}, "'query' is a required property"),
    ("read_file", {}, "'path' is a required property"),
    ("open_file", {}, "'path' is a required property"),
    ("list_files", {"path": 5}, "path: 5 is not of type 'string'"),
    ("find_files", {"query": "a", "folder": 5}, "folder: 5 is not of type 'string'"),
    ("read_file", {"path": "a", "max_chars": "9"}, "max_chars: '9' is not of type 'integer'"),
    ("read_file", {"path": "a", "max_chars": 0}, "max_chars: 0 is less than the minimum of 1"),
    ("read_file", {"path": "a", "max_chars": 4001}, "4001 is greater than the maximum of 4000"),
    ("open_file", {"path": "a", "app": "vim"}, "'app' was unexpected"),
])
def test_invalid_args(config, name, args, expected):
    errors = build_registry(config).validate_args(name, args)
    assert len(errors) == 1
    assert expected in errors[0]


def test_every_error_is_reported(config):
    errors = build_registry(config).validate_args("read_file", {"max_chars": 0, "x": 1})
    assert len(errors) == 3


# Path safety, for every path argument


PATH_CALLS = [
    ("list_files", "path", {}),
    ("find_files", "folder", {"query": "secret"}),
    ("read_file", "path", {}),
    ("open_file", "path", {}),
]


@pytest.mark.parametrize(("name", "arg", "extra"), PATH_CALLS)
def test_escapes_raise(run, root, popen_calls, name, arg, extra):
    outside = root.parent / "outside"
    make_file(outside / "secret.txt", "secret")
    (root / "folder_link").symlink_to(outside)
    (root / "file_link").symlink_to(outside / "secret.txt")
    for path in (
        outside / "secret.txt",
        root / ".." / "outside",
        f"{root}/../outside/secret.txt",
        root / "folder_link",
        root / "folder_link" / "secret.txt",
        root / "file_link",
    ):
        with pytest.raises(PermissionError):
            run(name, **{arg: path}, **extra)
    assert popen_calls == []


@pytest.mark.parametrize(("name", "arg", "extra"), PATH_CALLS)
def test_missing_path(run, root, name, arg, extra):
    result = run(name, **{arg: root / "missing"}, **extra)
    assert not result.ok
    assert "not found" in result.output
    assert result.paths == ()


# list_files


def test_list_files_folders_first_then_by_name(run, root):
    b, a = make_file(root / "b.txt"), make_file(root / "a.txt")
    nested = make_file(root / "z" / "nested.txt")
    (root / "y").mkdir()
    assert_lists(run("list_files", path=str(root)), [root / "y", nested.parent, a, b])


def test_list_files_skips_hidden_and_escaping_entries(run, root):
    secret = make_file(root.parent / "outside" / "secret.txt")
    visible = make_file(root / "my notes.txt")
    hidden = make_file(root / ".env")
    make_file(root / ".git" / "config")
    (root / "file_link").symlink_to(secret)
    (root / "folder_link").symlink_to(secret.parent)
    (root / "link_to_hidden").symlink_to(hidden)
    (root / "good_link").symlink_to(visible)
    assert_lists(run("list_files", path=root), [root / "good_link", visible])


def test_list_files_empty_folder(run, root):
    result = run("list_files", path=root)
    assert (result.ok, result.output, result.paths) == (True, "No visible files.", ())


def test_list_files_on_a_file(run, root):
    assert not run("list_files", path=make_file(root / "a.txt")).ok


@pytest.mark.parametrize(("count", "truncated"), [(30, False), (31, True)])
def test_list_files_cap(run, root, count, truncated):
    files = [make_file(root / f"{i:02}.txt") for i in range(count)]
    assert_lists(run("list_files", path=root), files[:30], truncated)


# find_files


def test_find_files_matches_every_word_in_name_or_parents(run, root):
    report = make_file(root / "Work" / "2024" / "Tax Report.pdf")
    make_file(root / "Work" / "notes.txt")
    make_file(root / "report.txt")
    assert_lists(run("find_files", query="tax REPORT work"), [report])
    assert_lists(run("find_files", query="report"), [root / "report.txt", report])


def test_find_files_ignores_names_above_the_root(run, root):
    make_file(root / "notes.txt")
    assert run("find_files", query=root.name).output == "No matching files."


def test_find_files_in_folder(run, root):
    inside = make_file(root / "work" / "deep" / "notes.txt")
    make_file(root / "notes.txt")
    assert_lists(run("find_files", query="notes", folder=str(root / "work")), [inside])
    # Folder names between the root and the searched folder count too.
    assert_lists(run("find_files", query="work notes", folder=inside.parent), [inside])


@pytest.mark.parametrize("query", ["nothing", "notes nothing", "", "  "])
def test_find_files_no_match(run, root, query):
    make_file(root / "notes.txt")
    result = run("find_files", query=query)
    assert (result.ok, result.output, result.paths) == (True, "No matching files.", ())


def test_find_files_skips_hidden_and_escaping_entries(run, root):
    secret = make_file(root.parent / "outside" / "notes.txt")
    make_file(root / ".notes.txt")
    make_file(root / ".cache" / "notes.txt")
    (root / "notes_link").symlink_to(secret)
    (root / "notes_folder").symlink_to(secret.parent)
    assert run("find_files", query="notes").output == "No matching files."


def test_find_files_folder_is_a_file(run, root):
    assert not run("find_files", query="a", folder=make_file(root / "a.txt")).ok


@pytest.mark.parametrize(("count", "truncated"), [(10, False), (11, True)])
def test_find_files_cap(run, root, count, truncated):
    files = [make_file(root / f"note{i:02}.txt") for i in range(count)]
    assert_lists(run("find_files", query="note"), files[:10], truncated)


def test_find_files_nested_roots_give_no_duplicates(root, config):
    file = make_file(root / "work" / "notes.txt")
    config = replace(config, roots=(root, root / "work"))
    assert_lists(builtin.find_files(config, "notes"), [file])


# read_file


def test_read_file(run, root):
    file = make_file(root / "my notes.txt", f"héllo\nsee {root}/other.txt\n")
    result = run("read_file", path=str(file))
    assert result.ok
    assert result.output == f"héllo\nsee {root}/other.txt\n"
    assert not result.truncated
    assert result.paths == ()  # paths inside the content are not the tool's own


@pytest.mark.parametrize("char", ["a", "é", "€", "😀"])
@pytest.mark.parametrize("max_chars", [1, 2000, 4000])
def test_read_file_truncation_boundary(run, root, char, max_chars):
    exact = make_file(root / "exact.txt", char * max_chars)
    longer = make_file(root / "longer.txt", char * (max_chars + 1))
    result = run("read_file", path=exact, max_chars=max_chars)
    assert (result.output, result.truncated) == (char * max_chars, False)
    result = run("read_file", path=longer, max_chars=max_chars)
    assert (result.output, result.truncated) == (char * max_chars, True)


def test_read_file_default_limit(run, root):
    result = run("read_file", path=make_file(root / "a.txt", "a" * 2001))
    assert (len(result.output), result.truncated) == (2000, True)


def test_read_file_accepts_integral_float(run, root, config):
    args = {"path": str(make_file(root / "a.txt", "abc")), "max_chars": 2.0}
    assert build_registry(config).validate_args("read_file", args) == []
    assert run("read_file", **args).output == "ab"


def test_read_file_does_not_read_the_whole_file(run, root, monkeypatch):
    file = make_file(root / "big.txt", "a" * 1_000_000)
    sizes = []
    real_open = Path.open

    def spying_open(self, *args, **kwargs):
        stream = real_open(self, *args, **kwargs)
        real_read = stream.read

        class Spy:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                stream.close()

            def read(self, size=-1):
                sizes.append(size)
                return real_read(size)

        return Spy()

    monkeypatch.setattr(Path, "open", spying_open)
    assert run("read_file", path=file, max_chars=2000).truncated
    assert len(sizes) == 1 and 0 < sizes[0] < 10_000


def test_read_file_binary(run, root):
    for content in (b"\x7fELF\0\0", b"a" * 1023 + b"\0"):
        result = run("read_file", path=make_file(root / "a.bin", content), max_chars=1)
        assert (result.ok, result.output) == (False, "Not a text file.")


def test_read_file_null_byte_after_the_first_1024(run, root):
    assert run("read_file", path=make_file(root / "a.txt", b"a" * 1024 + b"\0")).ok


def test_read_file_replaces_invalid_utf8(run, root):
    assert run("read_file", path=make_file(root / "a.txt", b"a\xffb")).output == "a\ufffdb"


def test_read_file_on_a_folder(run, root):
    assert not run("read_file", path=root).ok


def test_read_file_on_a_named_pipe_does_not_block(run, root):
    os.mkfifo(root / "pipe")
    assert not run("read_file", path=root / "pipe").ok


def test_read_file_os_error_is_reported_without_the_path(run, root, monkeypatch):
    file = make_file(root / "a.txt")

    def denied(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "open", denied)
    result = run("read_file", path=file)
    assert (result.ok, result.output) == (False, "Could not read the file: Permission denied.")


# open_file


def test_open_file_is_dry_run_by_default(run, root, popen_calls):
    file = make_file(root / "my notes.txt")
    result = run("open_file", path=str(file))
    assert (result.ok, result.output, result.paths) == (True, f"would open: {file}", (file,))
    assert popen_calls == []


def test_open_file_allowed(root, config, popen_calls):
    file = make_file(root / "my notes; rm x.txt")
    result = builtin.open_file(replace(config, allow_open=True), file)
    assert result.ok
    assert result.paths == (file,)
    [(args, kwargs)] = popen_calls
    assert args == (["xdg-open", str(file)],)
    assert not kwargs.get("shell")


def test_open_file_allowed_still_blocks_escapes(root, config, popen_calls):
    (root / "link").symlink_to(make_file(root.parent / "secret.txt"))
    with pytest.raises(PermissionError):
        builtin.open_file(replace(config, allow_open=True), root / "link")
    assert popen_calls == []


def test_open_file_without_xdg_open(root, config, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "xdg-open")

    monkeypatch.setattr(subprocess, "Popen", missing)
    result = builtin.open_file(replace(config, allow_open=True), make_file(root / "a.txt"))
    assert not result.ok
    assert "xdg-open" in result.output
