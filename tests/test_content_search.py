import logging
import os
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import pairwise
from pathlib import Path

import pytest

from assistant.config import Config
from assistant.context import content_search
from assistant.context.content_search import (
    MAX_FILE_BYTES,
    SNIPPET_CHARS,
    ContentIndex,
    open_content_index,
)
from assistant.context.file_retrieval import FileIndex, candidate_files, search_files


@pytest.fixture
def base(tmp_path):
    base = tmp_path.resolve()
    (base / "home").mkdir()
    return base


@pytest.fixture
def root(base):
    return base / "home"


@pytest.fixture
def index(base, root):
    return ContentIndex(base / "data" / "content.db", [root])


def write(path, text, mtime_ns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def found(index, query, k=10, **options):
    return [hit.path for hit in index.search(query, k, **options)]


def everything_in(folder):
    return {path: path.read_bytes() if path.is_file() else None for path in folder.rglob("*")}


# Updating


def test_new_changed_and_deleted_files(index, root):
    a = write(root / "a.txt", "wifi password")
    assert index.update() is True
    assert found(index, "wifi") == [a]
    b = write(root / "docs" / "b.md", "the wifi of the office")
    write(a, "nothing about networks")
    index.update()
    assert found(index, "wifi") == [b]
    assert found(index, "networks") == [a]
    b.unlink()
    index.update()
    assert found(index, "wifi") == []
    assert found(index, "networks") == [a]


def test_an_edit_of_the_same_size_in_the_same_second_is_seen(index, root):
    file = write(root / "a.txt", "apple", 1_700_000_000_000_000_001)
    index.update()
    write(file, "peach", 1_700_000_000_000_000_002)
    index.update()
    assert (found(index, "apple"), found(index, "peach")) == ([], [file])


def test_unchanged_files_are_not_read_again(index, root, monkeypatch):
    write(root / "a.txt", "apple")
    write(root / "binary.txt", b"\0")
    same = write(root / "b.txt", "apple")
    read, opened = content_search._read, []
    monkeypatch.setattr(content_search, "_read", lambda p: opened.append(p) or read(p))
    index.update()
    index.update()
    assert len(opened) == 3
    write(same, "apple pie")
    index.update()
    assert opened[3:] == [same]


def test_the_index_is_kept_for_the_next_process(index, base, root, monkeypatch):
    file = write(root / "a.txt", "apple")
    index.update()
    monkeypatch.setattr(content_search, "_read", lambda path: pytest.fail("read again"))
    again = ContentIndex(base / "data" / "content.db", [root])
    assert again.update() is True
    assert found(again, "apple") == [file]


def test_a_failure_in_one_file_keeps_the_others(index, root, monkeypatch):
    a, b = (write(root / name, "apple") for name in ("a.txt", "b.txt"))
    index.update()
    write(a, "apple one")
    write(b, "apple two")
    add = content_search._add

    def fail_for_b(db, path, version, chunks):
        add(db, path, version, chunks)
        if path == b:
            exc = sqlite3.OperationalError("disk full")
            exc.sqlite_errorcode = sqlite3.SQLITE_FULL
            raise exc

    monkeypatch.setattr(content_search, "_add", fail_for_b)
    assert index.update() is False
    # The transaction of b was rolled back, so it still has the old version, which is not shown.
    assert found(index, "one") == [a]
    assert found(index, "two") == []


def test_which_files_are_indexed(index, base, root, caplog):
    for suffix in (".txt", ".md", ".py", ".json", ".csv", ".log", ".rst", ".TXT"):
        write(root / f"yes{suffix}", "apple")
    write(root / "exact.txt", b"apple" + b" " * (MAX_FILE_BYTES - 5))
    kept = set(FileIndex([root]).entries)
    for name in ("no.pdf", "no", "no.docx", ".no.txt", ".git/no.txt"):
        write(root / name, "apple")
    write(root / "big.txt", b"apple" + b" " * (MAX_FILE_BYTES - 4))
    write(root / "binary.txt", b"apple" + b" " * 5000 + b"\0")
    write(base / "outside.txt", "apple")
    (root / "escape.txt").symlink_to(base / "outside.txt")
    (root / "to_hidden.txt").symlink_to(root / ".no.txt")
    (root / "to_visible.txt").symlink_to(root / "yes.txt")
    (root / "folder").symlink_to(base)
    os.mkfifo(root / "pipe.txt")
    (root / "folder.txt").mkdir()
    index.update()
    assert set(found(index, "apple", 100)) == {entry.path for entry in kept}
    assert caplog.records == []


def test_other_file_types_only_when_asked_for(base, root):
    pdf = write(root / "a.pdf", "apple")
    file = base / "data" / "content.db"
    with_pdf, without = ContentIndex(file, [root], [".pdf"]), ContentIndex(file, [root])
    with_pdf.update()
    assert found(with_pdf, "apple") == [pdf]
    without.update()
    assert found(without, "apple") == []


def test_an_unreadable_file(index, root, monkeypatch, caplog):
    write(root / "locked.txt", "apple")
    other = write(root / "open.txt", "apple")
    real = os.open

    def deny(path, *args, **kwargs):
        if str(path).endswith("locked.txt"):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny)
    assert index.update() is True
    assert found(index, "apple") == [other]
    assert "1 files could not be read" in caplog.text


def test_text_that_is_not_utf8_and_names_that_are_not_text(index, root):
    latin = write(root / "latin.txt", "caf\xe9 apple".encode("latin-1"))
    marked = write(root / "bom.txt", b"\xef\xbb\xbfapple\r\npear\rplum")
    try:
        odd = write(root / "odd \udcff\n.txt", "apple")
    except (OSError, UnicodeEncodeError):
        pytest.skip("the file system refuses such names")
    index.update()
    assert set(found(index, "apple")) == {latin, marked, odd}
    snippets = {hit.path: hit.snippet for hit in index.search("apple", 5)}
    assert snippets[marked] == "apple pear plum"


# Chunks


def test_chunks_end_at_line_ends_and_overlap():
    lines = [f"line {number:03} with some words\n" for number in range(200)]
    text = "".join(lines)
    chunks = list(content_search._chunks(text))
    assert len(chunks) > 5
    for chunk in chunks:
        assert 700 < len(chunk) <= 800 or chunk is chunks[-1]
        assert set(chunk.splitlines(keepends=True)) <= set(lines)
    for first, second in pairwise(chunks):
        overlap = next(n for n in range(100, -1, -1) if first.endswith(second[:n]))
        assert 70 < overlap <= 100


@pytest.mark.parametrize("words", [
    [], [1], [800], [801], [5000], [799, 799, 799], [4] * 900, [101, 3000, 3], [50, 120, 700, 30] * 9,
])
@pytest.mark.parametrize("separator", [" ", "\n"])
def test_no_text_is_lost_between_chunks(words, separator):
    """`words` are lengths. Every letter is different, so that the place of a chunk is known."""
    letters = iter(map(chr, range(0x4E00, 0x4E00 + 20_000)))
    text = separator.join("".join(next(letters) for _ in range(length)) for length in words)
    end = 0
    for chunk in content_search._chunks(text):
        assert 0 < len(chunk) <= 800
        start = text.index(chunk)
        assert max(0, end - 100) <= start <= end < start + len(chunk)
        # Only words that are too long are cut.
        if max(words) <= 100:
            assert start == 0 or text[start - 1] == separator
        end = start + len(chunk)
    assert end == len(text)


def test_a_phrase_at_the_end_of_a_chunk_is_not_split(index, root):
    file = write(root / "a.txt", "x" * 760 + "\n" + "garage door code\n" + "z " * 600)
    index.update()
    assert found(index, "garage code", match="all") == [file]


def test_each_file_is_found_once_with_its_best_chunk(index, root):
    filler = "nothing to see here\n" * 60
    a = write(root / "a.txt", f"wifi\n{filler}wifi password\n{filler}")
    b = write(root / "b.txt", f"{filler}wifi")
    index.update()
    hits = index.search("wifi password", 10)
    assert [hit.path for hit in hits] == [a, b]
    assert "wifi password" in hits[0].snippet
    assert hits[0].score > hits[1].score > 0
    assert found(index, "wifi password", k=1) == [a]
    assert found(index, "wifi password", k=0) == []


# Queries


@pytest.mark.parametrize("query", [
    'say "apple', '"', 'apple" OR "x', "apple AND", "AND", "NOT apple", "apple NEAR/2 pear",
    "NEAR(apple pear)", "app*", "*", "-apple", "- -- '", "body:apple", "^apple", "(apple", ")",
    "apple; DROP TABLE files", "{body} : apple", "apple + pear", "\\", "%_", "apple\0pear", "\ud800",
    "a" * 100_000, "apple " * 20_000, " ".join(f"w{n}" for n in range(20_000)), "caf\u00e9 \u0301",
])
def test_no_query_is_syntax(index, root, query, caplog):
    file = write(root / "a.txt", "apple")
    index.update()
    words = query.replace('"', " ").replace("-", " ").replace("(", " ").split()
    plain = "apple" in words or "apple;" in words or "body:apple" in words or "^apple" in words
    plain = plain or "apple\0pear" in words
    assert found(index, query) == ([file] if plain else [])
    assert caplog.records == []


def test_operators_are_ordinary_words(index, root):
    file = write(root / "a.txt", "near misses, or not")
    index.update()
    assert found(index, "NEAR") == [file]
    assert found(index, "NOT") == [file]


@pytest.mark.parametrize("query", ["", "   ", "\n", "what is the", "?!"])
def test_a_query_without_words_finds_nothing(index, root, query):
    write(root / "a.txt", "what is the ?!")
    index.update()
    assert index.search(query, 5) == []


def test_word_forms_case_and_accents(index, root):
    file = write(root / "a.txt", "How to BLEED a radiator in the Cafe\u0301")
    index.update()
    for query in ("radiators", "bleeding", "caf\u00e9", "cafe", "\uff32adiator"):
        assert found(index, query) == [file]


def test_how_many_words_must_match(index, root):
    one = write(root / "1.txt", "the wifi is slow")
    two = write(root / "2.txt", "wifi password")
    three = write(root / "3.txt", "guest wifi password")
    filler = "nothing to see here\n" * 60
    apart = write(root / "4.txt", f"wifi\n{filler}guest password")
    index.update()
    query = "guest wifi password upstairs"
    assert set(found(index, query)) == {one, two, three, apart}
    assert set(found(index, query, match="most")) == {two, three, apart}
    assert found(index, query, match="all") == []
    assert found(index, "guest wifi password", match="all") == [three]
    # One word is enough only if it is the only one.
    assert one in found(index, "wifi", match="most")
    assert one not in found(index, "wifi password", match="most")


def test_half_of_the_words_of_a_longer_query_must_match(index, root):
    write(root / "two.txt", "garage door")
    three = write(root / "three.txt", "garage door code")
    index.update()
    assert found(index, "tell me the code to the garage door of uncle", match="most") == [three]


def test_every_word_of_a_long_query_counts(index, root, caplog):
    file = write(root / "a.txt", "apple pie")
    index.update()
    query = " ".join(f"w{number}" for number in range(3000)) + " apple"
    assert found(index, query) == [file]
    assert found(index, query, match="most") == []
    assert found(index, "apple pie " * 50, match="all") == [file]
    assert caplog.records == []


def test_only_the_chosen_files_get_a_snippet(index, root, monkeypatch):
    files = [write(root / f"{number}.txt", "apple") for number in range(30)]
    index.update()
    made, snippet = [], content_search._snippet
    monkeypatch.setattr(content_search, "_snippet", lambda *a: made.append(1) or snippet(*a))
    scores, snippets = index.rank("apple", choose=lambda paths: [paths[-1], root / "other.txt"])
    assert sorted(scores) == sorted(files)
    assert snippets == {list(scores)[-1]: "apple"}
    assert len(made) == 1


def test_within(index, root):
    a, b = (write(root / name, "apple") for name in ("a.txt", "b.txt"))
    index.update()
    assert found(index, "apple", k=1, within={b}) == [b]
    assert found(index, "apple", within=set()) == []
    assert found(index, "apple") == [a, b]


# Results are checked again


def test_files_that_may_no_longer_be_shown(index, base, root):
    secret = write(base / "secret.txt", "apple")
    hidden = write(root / ".hidden.txt", "apple")
    names = ("deleted", "outside", "hidden", "edited", "renamed", "folder/moved", "kept")
    files = {name: write(root / f"{name}.txt", "apple") for name in names}
    index.update()
    assert len(found(index, "apple")) == len(files)
    for name, target in (("outside", secret), ("hidden", hidden)):
        files[name].unlink()
        files[name].symlink_to(target)
    files["deleted"].unlink()
    write(files["edited"], "a different text")
    files["renamed"].rename(root / ".renamed.txt")
    (root / "folder").rename(root / ".folder")
    assert found(index, "apple") == [files["kept"]]
    # They do not take the place of others.
    assert found(index, "apple", k=1) == [files["kept"]]


def test_a_file_that_became_unreadable(index, root, monkeypatch):
    write(root / "locked.txt", "apple")
    other = write(root / "open.txt", "apple")
    index.update()
    monkeypatch.setattr(os, "access", lambda path, mode: path == other)
    assert found(index, "apple") == [other]


def test_a_file_that_becomes_a_link_during_the_update(index, base, root, monkeypatch, caplog):
    secret = write(base / "secret.txt", "apple")
    file = write(root / "a.txt", "pear")
    read = content_search._read

    def replace_and_read(path):
        file.unlink()
        file.symlink_to(secret)
        return read(path)

    monkeypatch.setattr(content_search, "_read", replace_and_read)
    index.update()
    with sqlite3.connect(base / "data" / "content.db") as db:
        assert db.execute("SELECT count(*) FROM texts").fetchone() == (0,)
    assert "could not be read" in caplog.text


def test_a_hidden_file_that_is_in_the_database_is_not_shown(index, base, root):
    file = write(root / "a.txt", "apple")
    index.update()
    file.rename(root / ".a.txt")
    with closing(sqlite3.connect(base / "data" / "content.db")) as db:
        db.execute("UPDATE files SET path = ?", (os.fsencode(root / ".a.txt"),))
        db.commit()
    assert found(index, "apple") == []


def test_a_parent_folder_that_became_a_link_to_the_outside(index, base, root):
    file = write(root / "docs" / "a.txt", "apple", 5)
    write(base / "other" / "a.txt", "apple", 5)
    index.update()
    file.unlink()
    file.parent.rmdir()
    file.parent.symlink_to(base / "other")
    assert found(index, "apple") == []


# Snippets


def test_snippets_are_short_and_on_one_line(index, root):
    write(root / "a.txt", "intro\n\n# Heading\n" + "blah " * 100 + "\n\nwifi \t password:\r\n  plum\n"
          + "blah " * 100)
    write(root / "b.txt", "wifi " + "w" * 700)
    index.update()
    snippets = [hit.snippet for hit in index.search("wifi", 5)]
    assert len(snippets) == 2
    for snippet in snippets:
        assert "wifi" in snippet
        assert len(snippet) <= SNIPPET_CHARS
        assert "\n" not in snippet and "\t" not in snippet
    assert any("wifi password: plum" in snippet for snippet in snippets)


@pytest.mark.parametrize("before", range(0, 800, 7))
def test_no_part_of_a_root_is_in_a_snippet(tmp_path, before):
    """Also not if a chunk or snippet starts or ends in the middle of a path."""
    root = tmp_path.resolve() / "Zanzibar Quagga" / "home"
    index = ContentIndex(tmp_path / "content.db", [root])
    write(root / "a.txt", "y" * before + f" see {root}/docs/plan.txt and wifi " + "word " * 300
          + f"\n{root} wifi " + "z" * 200)
    index.update()
    for query in ("wifi", "see", "plan", "docs", "zanzibar", "quagga", "home"):
        for hit in index.search(query, 5):
            assert not {"Zanzibar", "Quagga", "home", "docs"} & set(
                hit.snippet.replace("/", " ").replace("...", " ").split())


# Where it writes


def test_nothing_is_written_inside_the_roots(base, root, monkeypatch):
    write(root / "docs" / "a.txt", "apple")
    monkeypatch.chdir(root)
    before = everything_in(root)
    config = Config.from_env({"ASSISTANT_ROOTS": str(root), "ASSISTANT_DATA_DIR": str(base / "data")})
    index = open_content_index(config)
    assert found(index, "apple") == [root / "docs" / "a.txt"]
    assert everything_in(root) == before
    assert [path.name for path in (base / "data").iterdir()] == ["content.db"]
    assert (base / "data" / "content.db").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("place", ["data", "link", "content.db", "content.db-wal", "nested root"])
def test_a_database_inside_a_root_is_refused(base, root, place, caplog):
    data, roots = base / "data", [root]
    if place == "data":
        data = root / "data"
    elif place == "link":
        data.symlink_to(root)
    elif place == "nested root":
        roots.append(base / "data")
        data.mkdir()
        data /= "deep"
    else:
        data.mkdir()
        (data / place).symlink_to(root / "new")
    write(root / "a.txt", "apple")
    before = everything_in(root)
    config = Config.from_env({"ASSISTANT_ROOTS": ":".join(map(str, roots)),
                              "ASSISTANT_DATA_DIR": str(data)})
    assert open_content_index(config) is None
    assert "searched by name only" in caplog.text
    assert everything_in(root) == before


def test_a_data_folder_that_moves_into_a_root_later(index, base, root, caplog):
    write(root / "a.txt", "apple")
    index.update()
    before = everything_in(root)
    (base / "data").rename(base / "old")
    (base / "data").symlink_to(root)
    assert (index.update(), index.search("apple", 5)) == (False, [])
    assert "inside an allowed root" in caplog.text
    assert everything_in(root) == before


def foreign_database(path, **pragmas):
    """Write a database as another program would, with a table of the same name as one of ours."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        for name, value in pragmas.items():
            db.execute(f"PRAGMA {name} = {value}")
        db.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, path TEXT)")
        db.executemany("INSERT INTO files (path) VALUES (?)", [("photo",)] * 1000)
        db.commit()
    return path


def snapshot(folder):
    """Everything below a folder, with the targets of links and not what is behind them."""
    return {
        path: os.readlink(path) if path.is_symlink() else path.read_bytes() if path.is_file()
        else path.lstat().st_mode for path in folder.rglob("*")
    }


@pytest.mark.parametrize("name", ["content.db", "content.db-wal", "content.db-shm",
                                  "content.db-journal"])
@pytest.mark.parametrize(("link", "target"), [
    *(("symlink", t) for t in ("database", "ours", "empty", "text", "missing", "folder")),
    *(("hard link", t) for t in ("database", "ours", "empty", "text")),
])
def test_nothing_is_done_through_a_link(base, root, name, target, link, caplog):
    write(root / "a.txt", "apple")
    other, data = base / "photos" / "catalog.db", base / "data"
    other.parent.mkdir()
    if target == "database":
        foreign_database(other)
    elif target == "ours":
        ContentIndex(other, [root]).update()
    elif target == "folder":
        other.mkdir()
    elif target != "missing":
        write(other, "" if target == "empty" else "my text\n" * 1000)
    if name != "content.db":
        ContentIndex(data / "content.db", [root]).update()
    data.mkdir(exist_ok=True)
    if link == "symlink":
        (data / name).symlink_to(Path("..") / "photos" / "catalog.db")
    else:
        (data / name).hardlink_to(other)
    before = snapshot(base)
    config = Config.from_env({"ASSISTANT_ROOTS": str(root), "ASSISTANT_DATA_DIR": str(data)})
    assert open_content_index(config) is None
    assert ContentIndex(data / "content.db", [root]).search("apple", 5) == []
    assert f"{name} is a link" in caplog.text
    assert snapshot(base) == before


def test_a_link_that_appears_before_a_rebuild(index, base, root, monkeypatch, caplog):
    write(root / "a.txt", "apple")
    index.update()
    other, file = foreign_database(base / "photos" / "catalog.db"), base / "data" / "content.db"
    before = other.read_bytes()

    def replace_and_fail(*_):
        file.unlink()
        file.symlink_to(other)
        raise sqlite3.DatabaseError("malformed")

    monkeypatch.setattr(index, "_update", replace_and_fail)
    assert index.update() is False
    assert file.is_symlink() and other.read_bytes() == before
    assert "is a link" in caplog.text


@pytest.mark.parametrize("name", ["content.db", "content.db-wal", "content.db-shm",
                                  "content.db-journal"])
def test_a_pipe_does_not_block(index, base, root, name, caplog):
    (base / "data").mkdir()
    os.mkfifo(base / "data" / name)
    before = snapshot(base)
    assert (index.update(), index.search("apple", 5)) == (False, [])
    assert "not a regular file" in caplog.text
    assert snapshot(base) == before


@pytest.mark.parametrize("pragmas", [
    {}, {"journal_mode": "WAL"}, {"application_id": 77}, {"user_version": 1}, {"page_size": 512},
])
@pytest.mark.parametrize("damaged", [False, True])
def test_the_database_of_another_program_is_left_alone(base, root, pragmas, damaged, caplog):
    write(root / "a.txt", "apple")
    file = foreign_database(base / "data" / "content.db", **pragmas)
    if damaged:
        file.write_bytes(file.read_bytes()[:3000] + b"\xff" * 5000)
    before = snapshot(base)
    config = Config.from_env({"ASSISTANT_ROOTS": str(root),
                              "ASSISTANT_DATA_DIR": str(base / "data")})
    assert open_content_index(config) is None
    assert ContentIndex(file, [root]).search("apple", 5) == []
    assert "another program" in caplog.text
    assert snapshot(base) == before


def test_tables_of_another_program_that_appear_after_the_check(index, base, root, monkeypatch):
    """The other program writes them between our look at the file and our transaction."""
    file, mark = base / "data" / "content.db", content_search._mark_as_ours

    def write_first(db):
        foreign_database(file)
        mark(db)

    monkeypatch.setattr(content_search, "_mark_as_ours", write_first)
    assert index.update() is False
    with closing(sqlite3.connect(file)) as db:
        assert db.execute("SELECT count(*) FROM files").fetchone() == (1000,)


def test_the_data_folder_can_be_a_link(base, root):
    file = write(root / "a.txt", "apple")
    (base / "disk").mkdir()
    (base / "data").symlink_to(base / "disk")
    index = ContentIndex(base / "data" / "content.db", [root])
    assert index.update() is True
    assert found(index, "apple") == [file]
    assert (base / "disk" / "content.db").is_file()


def test_an_interrupted_first_update_is_continued(base, root, monkeypatch, caplog):
    """The main file must have our mark even while everything else is only in the -wal file."""
    file, copy = base / "data" / "content.db", base / "copy"
    write(root / "a.txt", "apple")
    read = content_search._read

    def copy_first(path):
        shutil.copytree(file.parent, copy, dirs_exist_ok=True)
        return read(path)

    monkeypatch.setattr(content_search, "_read", copy_first)
    assert ContentIndex(file, [root]).update()
    assert (copy / "content.db-wal").stat().st_size > 0
    again = ContentIndex(copy / "content.db", [root])
    assert again.update() is True
    assert found(again, "apple") == [root / "a.txt"]
    assert caplog.records == []


# Problems


def test_silent_damage_is_found_when_the_database_is_opened(base, root, caplog):
    notes = [write(root / f"{n}.txt", f"apple {n}\n" * 50) for n in range(20)]
    file = base / "data" / "content.db"
    assert ContentIndex(file, [root]).update()
    with closing(sqlite3.connect(file)) as db:
        # The text no longer fits to the index. No query gives an error for that.
        db.execute("UPDATE texts_content SET c0 = 'pear'")
        db.commit()
    hits = ContentIndex(file, [root]).search("apple", 100)
    assert {hit.path for hit in hits} == set(notes)
    assert all("apple" in hit.snippet for hit in hits)
    assert "the check of the database failed" in caplog.text


def test_the_database_is_checked_once(index, root, monkeypatch):
    checks, verify = [], content_search._verify
    monkeypatch.setattr(content_search, "_verify", lambda db: checks.append(1) or verify(db))
    write(root / "a.txt", "apple")
    index.update()
    index.search("apple", 5)
    assert len(checks) == 1


def test_without_fts5(base, root, monkeypatch, caplog):
    connect = sqlite3.connect

    class NoFts5(sqlite3.Connection):
        def execute(self, sql, *args):
            if "fts5" in sql:
                raise sqlite3.OperationalError("no such module: fts5")
            return super().execute(sql, *args)

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, factory=NoFts5, **k))
    config = Config.from_env({"ASSISTANT_ROOTS": str(root), "ASSISTANT_DATA_DIR": str(base / "data")})
    assert open_content_index(config) is None
    assert "no FTS5" in caplog.text
    assert not (base / "data").exists()


GARBAGE = b"this is not a database\n" * 500


@pytest.mark.parametrize("when", ["update", "search"])
@pytest.mark.parametrize("damage", ["garbage", "pages", "short", "tables", "values"])
def test_a_damaged_database_is_rebuilt(base, root, when, damage, caplog):
    file = base / "data" / "content.db"
    notes = [write(root / f"{n}.txt", f"apple {n}\n" * 50) for n in range(20)]
    assert ContentIndex(file, [root]).update()
    if damage == "tables":
        with sqlite3.connect(file) as db:
            db.execute("DROP TABLE files")
    elif damage == "values":
        with sqlite3.connect(file) as db:
            db.execute("UPDATE files SET path = id")
    else:
        data = file.read_bytes()
        file.write_bytes({"garbage": GARBAGE, "short": data[: len(data) // 2],
                          "pages": data[:100] + b"\xff" * (len(data) - 100)}[damage])
    index = ContentIndex(file, [root])
    if when == "update":
        assert index.update() is True
    assert set(found(index, "apple", 100)) == set(notes)
    assert "damaged and will be rebuilt" in caplog.text


@pytest.mark.parametrize("fill", [b"\xff" * 512, b"\0" * 512, b"\x7f" * 16],
                         ids=["ff", "zero", "short"])
def test_no_damage_stops_the_search_by_name(base, root, fill):
    for number in range(6):
        write(root / f"apple{number}.txt", f"apple pear {number}\n" * (number * 40 + 1))
    file, files = base / "data" / "content.db", FileIndex([root])
    assert ContentIndex(file, [root]).update()
    good = file.read_bytes()
    for start in range(0, len(good), 512):
        file.write_bytes((good[:start] + fill + good[start + len(fill):])[: len(good)])
        for step in range(2):  # The second one is the next run of the program.
            index = ContentIndex(file, [root])
            assert index.update() or step == 0
            assert candidate_files("the apple pear", files, content=index).candidates
            assert len(search_files("apple", files, content=index)) == 6


@pytest.mark.parametrize("offset", range(100))
def test_a_damaged_header_is_repaired(index, base, root, offset):
    note = write(root / "a.txt", "apple")
    index.update()
    file = base / "data" / "content.db"
    good = file.read_bytes()
    for value in (0, 1, 3, 255):
        file.write_bytes(good[:offset] + bytes([value]) + good[offset + 1:])
        write(note, f"apple and {value}", value)  # So that something has to be written.
        again = ContentIndex(file, [root])
        assert again.update() is True
        assert found(again, f"apple {value}", match="all") == [note]


@pytest.mark.parametrize("change", [
    "UPDATE files SET path = NULL", "UPDATE files SET path = 'text'", "UPDATE files SET path = 1.5",
    "UPDATE files SET path = x'00'", "UPDATE files SET mtime_ns = 'text'",
    "UPDATE files SET size = NULL", "UPDATE files SET mtime_ns = 1e300",
    "UPDATE texts_content SET c0 = NULL", "UPDATE texts_content SET c0 = 5",
    "UPDATE texts_content SET c0 = CAST(x'ff61' AS TEXT)", "UPDATE texts_content SET c0 = x'ff'",
    "DELETE FROM texts_content", "DELETE FROM texts_docsize", "DELETE FROM texts_data",
    "UPDATE texts_docsize SET sz = x'ffffffffffffffff'", "UPDATE texts_data SET block = zeroblob(9)",
    "UPDATE texts_config SET v = 99", "UPDATE chunks SET file_id = 'text'",
])
def test_values_in_the_database_are_not_trusted(index, base, root, change, caplog):
    note = write(root / "a.txt", "apple pie")
    index.update()
    file = base / "data" / "content.db"
    with closing(sqlite3.connect(file)) as db:
        db.execute(change)
        db.commit()
    hits = ContentIndex(file, [root]).search("apple pie", 5, match="most")
    assert all(hit.path == note and type(hit.snippet) is str for hit in hits)
    if change.startswith("UPDATE files") and "x'00'" not in change:  # That is just another path.
        assert hits and "damaged and will be rebuilt" in caplog.text
    again = ContentIndex(file, [root])
    assert again.update() is True
    assert all(hit.path == note for hit in again.search("apple pie", 5))


@pytest.mark.parametrize("error", [
    MemoryError(), AttributeError("x"), OverflowError("x"), RecursionError("x"), IndexError("x"),
    UnicodeDecodeError("utf-8", b"x", 0, 1, "x"), sqlite3.OperationalError("Could not decode"),
    TypeError("x"), ValueError("x"), sqlite3.InterfaceError("x"),
], ids=lambda error: type(error).__name__)
def test_any_error_while_reading_is_damage(index, root, monkeypatch, caplog, error):
    file = write(root / "a.txt", "apple")
    index.update()
    snippet, errors = content_search._snippet, [error]

    def fail_first(*args):
        if errors:
            raise errors.pop()
        return snippet(*args)

    monkeypatch.setattr(content_search, "_snippet", fail_first)
    assert found(index, "apple") == [file]
    assert "damaged and will be rebuilt" in caplog.text
    # Only once.
    errors.append(error)
    assert found(index, "apple") == []
    assert (str(error) or type(error).__name__) in caplog.records[-1].getMessage()


def test_a_database_is_rebuilt_only_once(index, root, monkeypatch, caplog):
    write(root / "a.txt", "apple")
    tries = []

    def fail(db):
        tries.append(1)
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(index, "_update", fail)
    assert index.update() is False
    assert "could not be rebuilt" in caplog.text
    assert len(tries) == 2
    assert index.update() is False
    assert len(tries) == 3


def test_a_locked_database(index, base, root, monkeypatch, caplog):
    file = write(root / "a.txt", "apple")
    index.update()
    monkeypatch.setattr(content_search, "LOCK_TIMEOUT", 0.05)
    write(root / "b.txt", "apple")
    other = sqlite3.connect(base / "data" / "content.db", isolation_level=None)
    try:
        other.execute("BEGIN IMMEDIATE")
        assert index.update() is False
        assert "locked" in caplog.text
        assert "rebuilt" not in caplog.text
        assert found(index, "apple") == [file]  # Reading still works.
    finally:
        other.close()
    assert index.update() is True
    assert len(found(index, "apple")) == 2


def test_a_change_by_another_process_during_a_search(index, base, root, monkeypatch):
    """The words are counted for each chunk first, and then the numbers of the chunks change."""
    file = write(root / "a.txt", "apple pie")
    index.update()

    def count_and_change(chunks):
        counts = Counter(chunks)
        with sqlite3.connect(base / "data" / "content.db") as db:
            db.execute("UPDATE chunks SET id = 77")
            db.execute("UPDATE texts SET rowid = 77")
        return counts

    monkeypatch.setattr(content_search, "Counter", count_and_change)
    assert found(index, "apple pie", match="most") == [file]


@pytest.mark.parametrize("obstacle", ["file as data folder", "folder as database"])
def test_a_database_that_cannot_be_opened(base, root, obstacle, caplog):
    if obstacle == "file as data folder":
        (base / "data").touch()
    else:
        (base / "data" / "content.db").mkdir(parents=True)
    index = ContentIndex(base / "data" / "content.db", [root])
    assert (index.update(), index.search("apple", 5)) == (False, [])
    assert "the content search failed, but names are still searched: " in caplog.text


def test_a_read_only_database(index, root, monkeypatch, caplog):
    write(root / "a.txt", "apple")

    def fail(*_):
        exc = sqlite3.OperationalError("attempt to write a readonly database")
        exc.sqlite_errorcode = sqlite3.SQLITE_READONLY
        raise exc

    monkeypatch.setattr(content_search, "_remove", fail)
    assert index.update() is False
    assert "readonly" in caplog.text and "rebuilt" not in caplog.text


def test_searching_before_the_first_update(index, caplog):
    assert index.search("apple", 5) == []
    assert "not up to date" in caplog.text


def test_another_choice_of_roots_makes_a_new_index(base, root):
    """The text was stored without the paths of the old roots only."""
    inner = write(root / "docs" / "a.txt", f"apple {root}/top.txt")
    outer = write(root / "top.txt", "apple")
    file = base / "data" / "content.db"
    narrow, wide = ContentIndex(file, [root / "docs"]), ContentIndex(file, [root])
    narrow.update()
    assert found(narrow, "apple") == [inner]
    wide.update()
    assert set(found(wide, "apple")) == {inner, outer}
    assert str(root) not in "".join(hit.snippet for hit in wide.search("apple", 5))
    # The index of the other one is not used.
    assert narrow.search("apple", 5) == []


def test_an_index_that_is_replaced_during_an_update(base, root, monkeypatch, caplog):
    """Nothing may be added to the index of another process that has other roots."""
    for number in range(3):
        write(root / "docs" / f"{number}.txt", "apple")
    file = base / "data" / "content.db"
    narrow, wide = ContentIndex(file, [root / "docs"]), ContentIndex(file, [root])
    read, done = content_search._read, []

    def replace_first(path):
        if not done:
            done.append(True)
            (root / "docs" / "1.txt").rename(root / "docs" / "1.bin")
            assert wide.update()
            (root / "docs" / "1.bin").rename(root / "docs" / "1.txt")
        return read(path)

    monkeypatch.setattr(content_search, "_read", replace_first)
    assert narrow.update() is False
    assert "other folders" in caplog.text
    assert len(found(wide, "apple")) == 2


def test_logs_have_no_text_from_files(index, root, caplog):
    caplog.set_level(logging.DEBUG)
    write(root / "a.txt", "plum-tractor-49")
    index.update()
    index.search("tractor", 5)
    assert "plum" not in caplog.text


def test_paths_are_real_paths(index, root):
    write(root / "a.txt", "apple")
    index.update()
    [hit] = index.search("apple", 5)
    path, score, snippet = hit
    assert isinstance(path, Path) and path.is_absolute()
    assert score > 0 and snippet == "apple"
