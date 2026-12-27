import json
import logging
import os
import runpy
import shutil
from dataclasses import asdict
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from assistant.context.memory import JsonlMemoryStore, record_episode

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
run_eval = runpy.run_path(str(EVAL_DIR / "run_eval.py"), run_name="run_eval")

START = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
RECORD = {
    "id": "1", "kind": "preference", "key": "tea", "text": "Likes green tea", "path": None,
    "source": "user", "created_at": START.isoformat(), "trust": "untrusted",
}


@pytest.fixture
def root(tmp_path):
    root = tmp_path.resolve() / "home"
    root.mkdir()
    for name in ("notes.txt", "resume.pdf"):
        (root / name).write_text("secret contents", encoding="utf-8")
    return root


@pytest.fixture
def file(tmp_path):
    return tmp_path / "data" / "deep" / "memories.jsonl"


class Clock:
    """Moves on by one second per call, unless `step` is changed."""

    def __init__(self):
        self.now, self.step = START, timedelta(seconds=1)

    def __call__(self):
        self.now += self.step
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(file, root, clock):
    return JsonlMemoryStore(file, [root], clock)


def write_lines(file, *lines):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"\n".join(
        line if isinstance(line, bytes) else json.dumps(line).encode() for line in lines
    ) + b"\n")


def texts(memories):
    return [memory.text for memory in memories]


# Storing


def test_a_missing_file_is_an_empty_store_and_reading_creates_nothing(store, tmp_path, root):
    assert store.get_memories("tea", 3) == []
    assert not (tmp_path / "data").exists()
    store.add("Likes green tea", "user", "preference", "tea")
    assert texts(store.get_memories("tea", 3)) == ["Likes green tea"]


def test_an_empty_file_is_an_empty_store(store, file, caplog):
    file.parent.mkdir(parents=True)
    file.touch()
    assert store.get_memories("tea", 3) == []
    assert not caplog.records


def test_add_writes_one_json_object_with_every_field(store, file, root):
    memory = store.add("The café one\nis newest", "user", "reference", "resume",
                       root / "resume.pdf")
    store.add("Likes tea", "user", "preference", "tea")
    lines = file.read_text(encoding="utf-8").split("\n")
    assert len(lines) == 3 and lines[-1] == ""
    assert json.loads(lines[0]) == asdict(memory) | {"path": str(root / "resume.pdf")}
    assert json.loads(lines[0]) == {
        "id": memory.id, "kind": "reference", "key": "resume", "text": "The café one\nis newest",
        "path": str(root / "resume.pdf"), "source": "user",
        "created_at": "2026-05-01T12:00:01+00:00", "trust": "untrusted",
    }
    assert json.loads(lines[1])["path"] is None
    assert json.loads(lines[1])["id"] != memory.id


def test_created_at_is_converted_to_utc(file, root):
    local = datetime(2026, 5, 1, 1, 30, tzinfo=timezone(timedelta(hours=2)))
    store = JsonlMemoryStore(file, [root], clock=lambda: local)
    memory = store.add("Likes tea", "user", "preference", "tea")
    assert memory.created_at == "2026-04-30T23:30:00+00:00"


def test_the_default_clock_is_the_current_time(file, root):
    before = datetime.now(UTC)
    memory = JsonlMemoryStore(file, [root]).add("Likes tea", "user", "preference", "tea")
    assert before <= datetime.fromisoformat(memory.created_at) <= datetime.now(UTC)


def test_a_record_is_complete_on_disk_when_it_is_synced(store, file, monkeypatch):
    synced = []
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(file.read_bytes()))
    store.add("Likes tea", "user", "preference", "tea")
    assert synced == [file.read_bytes()]


def test_data_survives_a_new_store_instance(store, file, root):
    added = store.add("The short one", "user", "reference", "resume", root / "resume.pdf")
    assert JsonlMemoryStore(file, [root]).get_memories("resume", 3) == [added]


def test_a_file_name_that_is_not_utf8_survives(store, root):
    path = root / os.fsdecode(b"plan\xff.txt")
    path.touch()
    added = record_episode(store, "read_file", path)
    assert store.get_memories("plan", 1) == [added]
    assert added.path == path


# Rejected records


@pytest.mark.parametrize("change", [
    {"text": ""}, {"text": " \n"}, {"key": ""}, {"key": " "}, {"text": None}, {"key": 5},
    {"source": None}, {"kind": "fact"}, {"kind": ""}, {"kind": None}, {"kind": ["episode"]},
    {"text": "x" * 301},
])
def test_add_rejects_invalid_fields_and_writes_nothing(store, tmp_path, change):
    fields = {"text": "Likes tea", "source": "user", "kind": "preference", "key": "tea"}
    with pytest.raises((TypeError, ValueError)):
        store.add(**fields | change)
    assert not (tmp_path / "data").exists()


def test_text_of_exactly_300_characters_is_accepted(store):
    assert store.add("é" * 300, "user", "preference", "tea").text == "é" * 300


@pytest.mark.parametrize("template", [
    "{}", "It is {}/resume.pdf", "It is file://{}/resume.pdf", "Not {}-old either",
])
@pytest.mark.parametrize("field", ["text", "key"])
def test_a_root_path_in_text_or_key_is_rejected(store, file, root, template, field):
    fields = {"text": "The short one", "key": "resume"} | {field: template.format(root)}
    with pytest.raises(ValueError, match="`path`") as caught:
        store.add(source="user", kind="reference", **fields)
    assert str(root) not in str(caught.value)
    assert not file.exists()


def test_a_root_is_recognised_as_given_and_resolved(tmp_path, file, root):
    link = tmp_path / "link"
    link.symlink_to(root)
    store = JsonlMemoryStore(file, [link])
    for spelling in (link, root):
        with pytest.raises(ValueError):
            store.add(f"It is in {spelling}", "user", "preference", "resume")


def test_an_escaping_path_is_rejected(store, file, root, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.touch()
    (root / "link.txt").symlink_to(outside)
    for path in (outside, root / ".." / "outside.txt", root / "link.txt", Path("/etc/passwd"),
                 Path(f"{root}-other"), root / "a\0b"):
        with pytest.raises(PermissionError) as caught:
            store.add("The short one", "user", "reference", "resume", path)
        assert str(tmp_path) not in str(caught.value) and "etc" not in str(caught.value)
    assert not file.exists()


def test_the_stored_path_is_resolved(store, root, monkeypatch):
    (root / "current.pdf").symlink_to(root / "resume.pdf")
    monkeypatch.chdir(root)
    for spelling in (root / "current.pdf", root / "x" / ".." / "resume.pdf", Path("resume.pdf")):
        added = store.add("The short one", "user", "reference", "cv", spelling)
        assert added.path == root / "resume.pdf"


def test_add_refuses_a_store_inside_a_root(root, tmp_path):
    (tmp_path / "data").symlink_to(root / "sub")
    (tmp_path / "file.jsonl").symlink_to(root / "file.jsonl")
    before = sorted(root.rglob("*"))
    for file in (root / "sub" / "m.jsonl", tmp_path / "data" / "m.jsonl",
                 tmp_path / "file.jsonl", tmp_path / "x" / ".." / "home" / "m.jsonl"):
        store = JsonlMemoryStore(file, [root])
        assert store.get_memories("tea", 3) == []
        with pytest.raises(PermissionError, match="ASSISTANT_DATA_DIR") as caught:
            store.add("Likes tea", "user", "preference", "tea")
        assert str(tmp_path) not in str(caught.value)
    assert sorted(root.rglob("*")) == before


def test_a_store_that_cannot_be_used_does_not_show_its_path(store, file, tmp_path, caplog):
    file.mkdir(parents=True)
    assert store.get_memories("tea", 3) == []
    assert "cannot read the memory store" in caplog.text
    with pytest.raises(OSError) as caught:
        store.add("Likes tea", "user", "preference", "tea")
    assert str(tmp_path) not in str(caught.value) + caplog.text


# Links and special files


@pytest.fixture
def other(tmp_path):
    """A file of another program."""
    other = tmp_path / "other" / "notes.jsonl"
    other.parent.mkdir()
    other.write_bytes(b"not yours, and without a newline at the end")
    return other


@pytest.mark.parametrize("link", ["symlink", "hard link", "symlink to our records", "dangling"])
def test_nothing_is_written_through_a_link(store, file, root, other, link, caplog):
    if link == "symlink to our records":
        other.write_text(json.dumps(RECORD) + "\n", encoding="utf-8")
    before = other.read_bytes()
    file.parent.mkdir(parents=True)
    if link == "hard link":
        file.hardlink_to(other)
    else:
        file.symlink_to(other.with_name("missing") if link == "dangling" else other)
    with pytest.raises(PermissionError, match="link or not a regular file") as caught:
        store.add("Likes tea", "user", "preference", "tea")
    assert str(root.parent) not in str(caught.value)
    with pytest.raises(PermissionError, match="link or not a regular file"):
        record_episode(store, "read_file", root / "notes.txt")
    assert other.read_bytes() == before
    assert os.listdir(other.parent) == [other.name]
    assert file.is_symlink() == (link != "hard link")
    # Reading changes nothing, so it still follows a symlink.
    expected = ["tea"] if link == "symlink to our records" else []
    assert [memory.key for memory in store.get_memories("tea", 3)] == expected


@pytest.mark.parametrize("link", ["symlink", "hard link"])
def test_a_link_that_appears_after_the_check_is_not_followed(
    store, file, other, link, monkeypatch, tmp_path
):
    before, check = other.read_bytes(), store._writable_file

    def replace_after_check():
        checked = check()
        file.parent.mkdir(parents=True)
        file.symlink_to(other) if link == "symlink" else file.hardlink_to(other)
        return checked

    monkeypatch.setattr(store, "_writable_file", replace_after_check)
    with pytest.raises(OSError, match="cannot write the memory store") as caught:
        store.add("Likes tea", "user", "preference", "tea")
    assert str(tmp_path) not in str(caught.value)
    assert other.read_bytes() == before


def test_a_pipe_does_not_block(store, file, caplog):
    file.parent.mkdir(parents=True)
    os.mkfifo(file)
    assert store.get_memories("tea", 3) == []
    assert "cannot read the memory store: Not a regular file" in caplog.text
    with pytest.raises(PermissionError, match="not a regular file"):
        store.add("Likes tea", "user", "preference", "tea")
    assert file.is_fifo()


def test_the_data_folder_can_be_a_link(root, tmp_path):
    (tmp_path / "disk").mkdir()
    (tmp_path / "data").symlink_to(tmp_path / "disk")
    store = JsonlMemoryStore(tmp_path / "data" / "memories.jsonl", [root])
    for key in ("tea", "coffee"):
        store.add(f"Likes {key}", "user", "preference", key)
    assert len(store.get_memories("tea coffee", 3)) == 2
    assert (tmp_path / "disk" / "memories.jsonl").is_file()


# Newest record per key


def test_the_newer_record_for_a_key_wins(store, file):
    store.add("Likes green tea", "user", "preference", "tea")
    newer = store.add("Likes black tea", "user", "preference", "tea")
    assert store.get_memories("green black tea", 5) == [newer]
    assert file.read_bytes().count(b"\n") == 2  # Append-only: the old one is still in the file.


def test_the_time_decides_and_not_the_line(store, file):
    # Compared as times: as text, "12:00:00.5+00:00" sorts before "12:00:00Z".
    for newer, older in (("2026-05-01T12:00:00.5+00:00", "2026-05-01T12:00:00Z"),
                         ("2026-05-02T00:00:00Z", "2026-05-01T12:00:00Z")):
        write_lines(file, RECORD | {"text": "new tea", "created_at": newer},
                    RECORD | {"text": "old tea", "created_at": older})
        assert texts(store.get_memories("tea", 5)) == ["new tea"]


def test_for_equal_times_the_later_line_wins(store, clock):
    clock.step = timedelta(0)
    for text in ("first tea", "second tea", "third tea"):
        store.add(text, "user", "preference", "tea")
    assert texts(store.get_memories("tea", 5)) == ["third tea"]


def test_the_same_key_in_another_kind_is_another_record(store):
    store.add("Likes tea", "user", "preference", "tea")
    store.add("The tea list", "user", "reference", "tea")
    assert len(store.get_memories("tea", 5)) == 2


# Damaged files


NAIVE_TIME = "2026-05-01T12:00:00"
MALFORMED = [
    b"", b"  ", b"not json", b'{"id": "1", "kind"', b"\xff\xfe", b"[]", b"null", b'"tea"', b"{}",
    b"[" * 100_000,
    json.dumps(RECORD).encode().replace(b"green", b"gr\xe9en"),
    {k: v for k, v in RECORD.items() if k != "text"},
    RECORD | {"extra": 1},
    *(RECORD | {name: value} for name in ("id", "kind", "key", "text", "source", "created_at")
      for value in (None, 5, ["tea"], {})),
    RECORD | {"kind": "fact"}, RECORD | {"key": " "}, RECORD | {"text": ""},
    RECORD | {"text": "tea" * 101},
    RECORD | {"path": 5}, RECORD | {"path": ""}, RECORD | {"path": "notes.txt"},
    RECORD | {"path": ["/tmp"]},
    *(RECORD | {"created_at": value}
      for value in ("", "yesterday", "2026-13-01T00:00:00Z", "2026-05-01", NAIVE_TIME,
                    NAIVE_TIME + "+02:00")),
]


@pytest.mark.parametrize("line", MALFORMED, ids=range(len(MALFORMED)))
def test_a_malformed_line_is_logged_with_its_number_and_skipped(store, file, caplog, line):
    good = RECORD | {"key": "good"}
    write_lines(file, good | {"text": "tea one"}, line,
                good | {"text": "tea two", "key": "better"})
    assert sorted(texts(store.get_memories("tea", 5))) == ["tea one", "tea two"]
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert "line 2 " in caplog.text


def test_a_root_path_in_the_text_of_a_stored_record_is_never_returned(store, file, root, caplog):
    write_lines(file, RECORD | {"text": f"tea is in {root}/notes.txt"})
    assert store.get_memories("tea", 5) == []
    assert "line 1 " in caplog.text
    assert str(root) not in caplog.text


@pytest.mark.parametrize("cut", [1, 40, 5000])
def test_add_after_a_cut_off_last_line_keeps_the_new_record(store, file, cut):
    store.add("First tea", "user", "preference", "first")
    first = file.read_bytes()
    store.add("Lost tea", "user", "preference", "lost")
    second = file.read_bytes().removeprefix(first)
    file.write_bytes(first + second[:min(cut, len(second) - 2)])
    store.add("New tea", "user", "preference", "new")
    assert sorted(texts(store.get_memories("tea", 5))) == ["First tea", "New tea"]


def test_a_complete_last_line_without_a_newline_is_kept(store, file, caplog):
    write_lines(file, RECORD)
    file.write_bytes(file.read_bytes().removesuffix(b"\n"))
    assert texts(store.get_memories("tea", 5)) == ["Likes green tea"]
    store.add("New tea", "user", "preference", "new")
    assert len(store.get_memories("tea", 5)) == 2
    assert not caplog.records


@pytest.mark.parametrize("trust", ["trusted", "system", True, None, {"level": 1}])
def test_a_trust_override_in_the_file_is_ignored(store, file, trust):
    write_lines(file, RECORD | {"trust": trust})
    assert [memory.trust for memory in store.get_memories("tea", 5)] == ["untrusted"]


# Retrieval


def test_k_limits_the_result_and_can_be_larger_than_the_store(store):
    for number in range(3):
        store.add("Likes tea", "user", "preference", f"key {number}")
    assert [len(store.get_memories("tea", k)) for k in (-1, 0, 1, 2, 3, 50)] == [0, 0, 1, 2, 3, 3]


def test_no_overlap_returns_nothing(store):
    store.add("This is for the one with the tea", "user", "preference", "drinks")
    for query in ("coffee beans", "", "what is this for", "the", "!?", "te"):
        assert store.get_memories(query, 5) == []


def test_key_text_and_file_name_are_searched_but_not_folders(store, root):
    (root / "folder").mkdir()
    (root / "folder" / "guide.pdf").touch()
    added = store.add("How to set it up", "user", "reference", "printer",
                      root / "folder" / "guide.pdf")
    for query in ("PRINTERS", "set", "the guide", "pdf"):
        assert store.get_memories(query, 5) == [added]
    for query in ("folder", "home", "reference", "user"):
        assert store.get_memories(query, 5) == []


def test_the_best_match_comes_first_and_equal_ones_newest_first(store):
    store.add("green tea", "user", "preference", "best")
    for key in ("older", "newer", "newest"):
        store.add("black tea", "user", "preference", key)
    found = store.get_memories("green tea", 5)
    assert [memory.key for memory in found] == ["best", "newest", "newer", "older"]
    # A replaced record counts as new.
    store.add("black tea", "user", "preference", "older")
    found = store.get_memories("green tea", 5)
    assert [memory.key for memory in found] == ["best", "older", "newest", "newer"]


def test_a_deleted_path_is_left_out(store, root):
    store.add("The old one", "user", "reference", "resume", root / "notes.txt")
    store.add("The short one", "user", "reference", "resume", root / "resume.pdf")
    store.add("Prefers a short resume", "user", "preference", "resume")
    assert len(store.get_memories("resume", 5)) == 2
    (root / "resume.pdf").unlink()
    # The older record with the same key does not come back.
    assert texts(store.get_memories("resume", 5)) == ["Prefers a short resume"]
    assert store.get_memories("resume", 1)[0].kind == "preference"


def test_a_stored_path_that_leaves_the_roots_is_left_out(store, file, root, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.touch()
    write_lines(file, *(RECORD | {"key": f"tea {i}", "path": path} for i, path in enumerate((
        str(outside), f"{root}/../outside.txt", "/etc/passwd", f"{root}/a\0b"))))
    assert store.get_memories("tea", 9) == []
    store.add("The short one", "user", "reference", "resume", root / "resume.pdf")
    (root / "resume.pdf").unlink()
    (root / "resume.pdf").symlink_to(outside)
    assert store.get_memories("resume", 5) == []


def test_a_stored_path_is_returned_resolved(store, file, root):
    write_lines(file, RECORD | {"path": f"{root}/x/../notes.txt"})
    assert store.get_memories("tea", 1)[0].path == root / "notes.txt"


# Episodes


@pytest.mark.parametrize("tool", ["read_file", "open_file"])
def test_an_episode_names_the_file_and_nothing_else(store, file, root, tool):
    episode = record_episode(store, tool, root / "notes.txt")
    assert store.get_memories("notes", 5) == [episode]
    assert (episode.kind, episode.text) == ("episode", "Recently opened notes.txt")
    assert (episode.path, episode.source) == (root / "notes.txt", tool)
    assert len(episode.key) <= 16
    assert "secret" not in file.read_text(encoding="utf-8")


def test_a_repeated_episode_replaces_the_older_one(store, root):
    (root / "link.txt").symlink_to(root / "notes.txt")
    (root / "sub").mkdir()
    (root / "sub" / "notes.txt").touch()
    other = record_episode(store, "read_file", root / "sub" / "notes.txt")
    for path in (root / "notes.txt", root / "sub" / ".." / "notes.txt", root / "link.txt"):
        last = record_episode(store, "open_file", path)
        assert store.get_memories("notes", 5) == [last, other]


def test_the_key_of_an_episode_does_not_match_a_request(store, root):
    for number in range(20):
        (root / f"file{'x' * number}").touch()
        record_episode(store, "read_file", root / f"file{'x' * number}")
    assert store.get_memories("0 1 2 3 4 5 6 7 8 9 a b c d e f v2 v3 2026", 5) == []


def test_an_episode_with_the_longest_file_name_fits(store, root):
    (root / ("n" * 255)).touch()
    assert record_episode(store, "read_file", root / ("n" * 255)).text.endswith("n" * 255)


def test_other_tools_and_outside_files_give_no_episode(store, file, root, tmp_path):
    for tool in ("list_files", "find_files", ""):
        with pytest.raises(ValueError):
            record_episode(store, tool, root / "notes.txt")
    with pytest.raises(PermissionError):
        record_episode(store, "read_file", tmp_path / "outside.txt")
    assert not file.exists()


# Seed memories


@pytest.fixture
def seeded(tmp_path):
    """A store with the seed memories over a copy of the fixture home."""
    home = tmp_path.resolve() / "copy"
    shutil.copytree(EVAL_DIR / "fixtures" / "home", home)
    file = tmp_path / "eval-data" / "memories.jsonl"
    run_eval["copy_memories"](home, file)
    return JsonlMemoryStore(file, [home]), home


def test_the_seed_memories_all_load(seeded, caplog):
    store, home = seeded
    lines = (EVAL_DIR / "fixtures" / "memories.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert len(records) == 8
    assert {record["kind"] for record in records} == {"preference", "reference", "episode"}
    for record in records:
        found = [m for m in store.get_memories(record["text"], 8) if m.id == record["id"]]
        expected = record["path"] and home / record["path"]
        assert [(m.text, m.path) for m in found] == [(record["text"], expected)]
    assert not caplog.records


def test_no_seed_memory_settles_an_ambiguous_request(seeded):
    store, _ = seeded
    for item in json.loads((EVAL_DIR / "requests.json").read_text(encoding="utf-8")):
        if item["expected_outcome"] == "ask":
            found = store.get_memories(item["request"], 8)
            assert [memory.key for memory in found if memory.path] == [], item["id"]


def test_copy_memories_never_writes_to_the_fixtures(tmp_path):
    target = EVAL_DIR / "fixtures" / "written-by-test.jsonl"
    with pytest.raises(PermissionError):
        run_eval["copy_memories"](tmp_path, target)
    assert not target.exists()


def test_copy_memories_rejects_a_path_that_leaves_the_home(tmp_path):
    source, target = tmp_path / "source.jsonl", tmp_path / "target.jsonl"
    write_lines(source, RECORD | {"path": "../other.txt"})
    with pytest.raises(PermissionError):
        run_eval["copy_memories"](tmp_path / "home", target, source)
    assert not target.exists()
