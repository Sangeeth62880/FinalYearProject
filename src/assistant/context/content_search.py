"""Search in the text of files, with SQLite FTS5.

The database is a cache in the data folder. It can be deleted at any time, and no file inside the
roots is ever written. Every problem with it is logged and means that nothing is found by content.
Links and the databases of other programs in its place are left alone.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import stat
import unicodedata
import zlib
from collections import Counter
from collections.abc import Callable, Container, Iterable, Iterator
from contextlib import closing, contextmanager
from itertools import chain
from math import ceil, inf
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeVar

from assistant.config import Config
from assistant.context.aliases import ELLIPSIS, AliasMap
from assistant.context.file_retrieval import FileIndex
from assistant.context.ranking import STOPWORDS
from assistant.paths import is_visible

DB_FILE = "content.db"
TEXT_SUFFIXES = frozenset({".txt", ".md", ".py", ".json", ".csv", ".log", ".rst"})
MAX_FILE_BYTES = 1_000_000
CHUNK_CHARS = 800
OVERLAP_CHARS = 100
SNIPPET_CHARS = 120  # The most that is shown of the text of a file.
SNIPPET_TOKENS = (16, 8, 4)  # The first that fits in SNIPPET_CHARS is used.
LOCK_TIMEOUT = 5.0  # Seconds to wait for another process.

TOKENIZER = "porter unicode61"  # Porter finds "radiator" for "radiators".
FORMAT = 1  # Change it with TOKENIZER, the tables or the chunks, so that old databases are rebuilt.
_TABLES = f"""
CREATE TABLE files (id INTEGER PRIMARY KEY, path BLOB UNIQUE, mtime_ns INTEGER, size INTEGER);
CREATE TABLE chunks (id INTEGER PRIMARY KEY, file_id INTEGER);
CREATE INDEX chunks_of_file ON chunks (file_id);
CREATE VIRTUAL TABLE texts USING fts5(body, tokenize = '{TOKENIZER}');
"""
APPLICATION_ID = 0x61737374  # Marks the database as one of this program.
_ID_BYTES = slice(68, 72)  # Where the file has it.
_MAGIC = b"SQLite format 3\0"
# In the first page too, so that a database with a damaged id is still known to be ours.
_OUR_TABLE = f"CREATE VIRTUAL TABLE texts USING fts5(body, tokenize = '{TOKENIZER}')".encode()
_FIRST_PAGE = 4096
_SIDE_FILES = ("", "-journal", "-wal", "-shm")
# Not the fault of the database file, so deleting it would not help.
_OUTSIDE_PROBLEMS = frozenset({
    sqlite3.SQLITE_PERM, sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_READONLY,
    sqlite3.SQLITE_INTERRUPT, sqlite3.SQLITE_IOERR, sqlite3.SQLITE_FULL, sqlite3.SQLITE_CANTOPEN,
    sqlite3.SQLITE_AUTH,
})
# Never through a link, and never waiting for the other end of a pipe.
_NO_SURPRISES = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_WORD = re.compile(r"[^\W_]+")

logger = logging.getLogger(__name__)

T = TypeVar("T")
Match = Literal["any", "most", "all"]


class ContentRanking(NamedTuple):
    """Every file whose text matches with its score, best first, and some of their snippets."""

    scores: dict[Path, float]
    snippets: dict[Path, str]


class ContentHit(NamedTuple):
    """A file whose text matches. The snippet is untrusted text on one line, without real paths."""

    path: Path
    score: float
    snippet: str


def open_content_index(config: Config, extra_suffixes: Iterable[str] = ()) -> ContentIndex | None:
    """Return an up-to-date index of the roots, or None (logged) if there can be none."""
    if not has_fts5():
        logger.warning("SQLite has no FTS5, so files are searched by name only")
        return None
    try:
        index = ContentIndex(config.data_dir / DB_FILE, config.roots, extra_suffixes)
    except PermissionError as exc:
        logger.warning("files are searched by name only: %s", exc)
        return None
    return index if index.update() else None


def has_fts5() -> bool:
    """Return whether this SQLite can do full-text search."""
    try:
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
    except sqlite3.Error as exc:
        logger.debug("no FTS5: %s", exc)
        return False
    return True


def query_words(query: str) -> list[str]:
    """Return the different words to search for: letters and digits only, and no stopwords."""
    words = _WORD.findall(unicodedata.normalize("NFKC", query).lower())
    return list(dict.fromkeys(w for w in words if w not in STOPWORDS))


class ContentIndex:
    """The text of the visible text files below the roots, in chunks.

    Links are not indexed, as the file itself is too if it may be shown. Raises PermissionError if
    the database would be inside a root.
    """

    def __init__(
        self, db_file: Path, roots: Iterable[Path], extra_suffixes: Iterable[str] = ()
    ) -> None:
        given = [Path(root) for root in roots]
        self._file = Path(db_file)
        self._roots = tuple(root.resolve() for root in given)
        self._suffixes = TEXT_SUFFIXES.union(extra_suffixes)
        # It has no labels, so it hides every path. This is done before the text is stored, because
        # a chunk or a snippet could begin in the middle of a path, and then it is not recognised.
        self._paths = AliasMap(given)
        texts = sorted({os.fsencode(root) for root in (*given, *self._roots)})
        self._version = zlib.crc32(b"\0".join([str(FORMAT).encode(), *texts])) >> 1 or 1
        self._rebuilt = False
        self._verified = False
        self._check_location()

    def update(self) -> bool:
        """Index new and changed files and remove the others. Returns False if that failed."""
        return self._run(self._update, failed=False)

    def search(
        self,
        query: str,
        k: int,
        match: Match = "any",
        within: Container[Path] | None = None,
    ) -> list[ContentHit]:
        """Return the best `k` files of rank(), with their snippets."""
        scores, snippets = self.rank(query, match, within, lambda paths: paths[: max(k, 0)])
        return [ContentHit(path, scores[path], snippet) for path, snippet in snippets.items()]

    def rank(
        self,
        query: str,
        match: Match = "any",
        within: Container[Path] | None = None,
        choose: Callable[[list[Path]], Iterable[Path]] = lambda paths: (),
    ) -> ContentRanking:
        """Rank every file with any query word by its best chunk.

        `match` is how many different query words a chunk needs. "most" is half of them and at least
        two, or the only one: one word in common with a longer request is most often chance.
        With `within`, other files are left out. So are files that changed, or were hidden, since
        the last update.

        Snippets take much longer than ranks, so there are only those of the files that `choose`
        returns for the ranked files. It is called again if the index had to be rebuilt.
        """
        nothing = ContentRanking({}, {})
        words = query_words(query)
        if not words:
            return nothing
        most = min(max(2, ceil(len(words) / 2)), len(words))
        needed = {"any": 1, "most": most, "all": len(words)}[match]
        return self._run(lambda db: self._rank(db, words, needed, within, choose), failed=nothing)

    # Database

    def _run(self, work: Callable[[sqlite3.Connection], T], failed: T) -> T:
        """Return what `work` returns. A damaged database is deleted and filled again, but once.

        Every exception is caught and logged. A damaged database can cause many kinds, such as
        MemoryError for a wrong length, and none may stop the search by name.
        """
        try:
            return self._with_database(work)
        except Exception as exc:
            logger.debug("content search failure", exc_info=True)
            if self._rebuilt or not self._is_damaged(exc):
                logger.warning("the content search failed, but names are still searched: %s", _describe(exc))
                return failed
            logger.warning("the content index is damaged and will be rebuilt: %s", _describe(exc))
        self._rebuilt = True
        try:
            self._check_files()
            for file in self._side_files():
                file.unlink(missing_ok=True)
            self._with_database(self._update)
            return self._with_database(work)
        except Exception as exc:
            logger.debug("content search failure", exc_info=True)
            logger.warning("the content index could not be rebuilt, but names are still searched: %s", _describe(exc))
            return failed

    def _is_damaged(self, exc: Exception) -> bool:
        """Return whether the database file can be the cause, so that a new one could help."""
        if isinstance(exc, OSError):
            return False
        # The low byte is the primary code.
        code = getattr(exc, "sqlite_errorcode", sqlite3.SQLITE_CORRUPT) & 0xFF
        if code == sqlite3.SQLITE_READONLY:
            return self._has_unknown_version()
        return code not in _OUTSIDE_PROBLEMS

    def _has_unknown_version(self) -> bool:
        """Return whether the file says it is of a later SQLite, which makes it read-only."""
        try:
            with open(self._file, "rb") as file:
                return max(file.read(20)[18:], default=0) > 2
        except OSError as exc:
            logger.debug("cannot read the content index: %s", exc)
            return False

    def _with_database(self, work: Callable[[sqlite3.Connection], T]) -> T:
        self._check_location()
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._check_files()
        # SQLite would let others read it. Its other files get the same permissions.
        os.close(os.open(self._file, os.O_RDWR | os.O_CREAT | _NO_SURPRISES, 0o600))
        # isolation_level=None: transactions are only those of _transaction().
        with closing(sqlite3.connect(self._file, timeout=LOCK_TIMEOUT, isolation_level=None)) as db:
            db.execute("PRAGMA temp_store = MEMORY")  # Not in the current folder, as a last resort.
            _mark_as_ours(db)
            _use_wal(db)
            if not self._verified:
                _verify(db)
                self._verified = True
            db.execute("PRAGMA synchronous = NORMAL")  # Does not wait for the disk for every file.
            return work(db)

    def _side_files(self) -> list[Path]:
        return [self._file.with_name(self._file.name + suffix) for suffix in _SIDE_FILES]

    def _check_files(self) -> None:
        """Raise PermissionError if there is anything that is not a database of this program.

        SQLite would follow a link and then write to its target, and a second hard link means that
        the file is also in another place. A file that is no database at all counts as damaged.
        """
        for file in self._side_files():
            try:
                status = os.lstat(file)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(status.st_mode) or status.st_nlink > 1:
                raise PermissionError(f"{file.name} is a link or not a regular file; not touched")
        try:
            descriptor = os.open(self._file, os.O_RDONLY | _NO_SURPRISES)
        except FileNotFoundError:
            return
        with open(descriptor, "rb") as file:
            page = file.read(_FIRST_PAGE)
        # Read here and not with SQLite, which can change a database just by opening it.
        ours = page[_ID_BYTES] == APPLICATION_ID.to_bytes(4, "big") or _OUR_TABLE in page
        if page.startswith(_MAGIC) and not ours:
            raise PermissionError(
                f"{self._file.name} is a database of another program and is not touched; "
                "move it away to search by content"
            )

    def _check_location(self) -> None:
        """Raise PermissionError if SQLite would write inside a root."""
        try:
            files = [file.resolve() for file in self._side_files()]
        except (OSError, RuntimeError, ValueError) as exc:
            raise PermissionError("cannot resolve the location of the content index") from exc
        if any(file.is_relative_to(root) for file in files for root in self._roots):
            raise PermissionError(
                "the content index would be inside an allowed root, and those are read-only; "
                "set ASSISTANT_DATA_DIR to a folder outside ASSISTANT_ROOTS"
            )

    def _is_ours(self, db: sqlite3.Connection) -> bool:
        """Return whether the database has the current format and was made for the same roots."""
        [version] = _checked(db.execute("PRAGMA user_version").fetchone(), int)
        return version == self._version

    @contextmanager
    def _own_transaction(self, db: sqlite3.Connection) -> Iterator[None]:
        with _transaction(db):
            if not self._is_ours(db):
                raise InterruptedError("another process has made the index for other folders")
            yield

    # Update

    def _update(self, db: sqlite3.Connection) -> bool:
        if not self._is_ours(db):
            self._create_tables(db)
        known = {
            Path(os.fsdecode(path)): (mtime_ns, size)
            for path, mtime_ns, size in (
                _checked(row, bytes, int, int)
                for row in db.execute("SELECT path, mtime_ns, size FROM files")
            )
        }
        current = self._text_files()
        for path in known.keys() - current.keys():
            with self._own_transaction(db):
                _remove(db, path)
        unreadable = 0
        for path, version in current.items():
            if known.get(path) == version:
                continue
            try:
                text, version = _read(path)
            except OSError as exc:
                logger.debug("cannot index the text of a file: %s", exc)
                unreadable += 1
                text = None
            with self._own_transaction(db):
                _remove(db, path)  # Also if it was not known, as another process can have added it.
                if text is not None:
                    _add(db, path, version, _chunks(self._without_paths(text)))
        if unreadable:
            logger.warning("%d files could not be read for the content search", unreadable)
        return True

    def _create_tables(self, db: sqlite3.Connection) -> None:
        with _transaction(db):
            if self._is_ours(db):
                return  # Another process was faster.
            for table in ("texts", "chunks", "files"):
                db.execute(f"DROP TABLE IF EXISTS {table}")
            for statement in filter(str.strip, _TABLES.split(";")):
                db.execute(statement)
            db.execute(f"PRAGMA user_version = {self._version:d}")

    def _text_files(self) -> dict[Path, tuple[int, int]]:
        """Return the modification time and size of every file that should be in the index."""
        found = {}
        for entry in FileIndex(self._roots).entries:
            if entry.path.suffix.lower() in self._suffixes and not entry.is_dir:
                version = _version(entry.path)
                if version is not None and version[1] <= MAX_FILE_BYTES:
                    found[entry.path] = version
        return found

    def _without_paths(self, text: str) -> str:
        return self._paths.scrub(text) if self._paths.contains_root(text) else text

    # Search

    def _rank(
        self,
        db: sqlite3.Connection,
        words: list[str],
        min_words: int,
        within: Container[Path] | None,
        choose: Callable[[list[Path]], Iterable[Path]],
    ) -> ContentRanking:
        db.execute("BEGIN")  # So that no other process changes the index between these queries.
        if not self._is_ours(db):
            logger.warning("the content index is not up to date, so nothing is found by content")
            return ContentRanking({}, {})
        # Every word is quoted and has only letters and digits, so none can be FTS syntax.
        chunks = {
            word: [row[0] for row in db.execute("SELECT rowid FROM texts WHERE texts MATCH ?", (word,))]
            for word in (f'"{word}"' for word in words)
        }
        # Words that are nowhere do not change a score, but thousands of them would take long.
        query = " OR ".join(word for word, found in chunks.items() if found)
        if not query:
            return ContentRanking({}, {})
        counts = Counter(chain.from_iterable(chunks.values()))
        best: dict[int, tuple[float, int]] = {}  # The score and number of the best chunk per file.
        for row in db.execute(
            "SELECT file_id, chunks.id, bm25(texts) "
            "FROM texts JOIN chunks ON chunks.id = texts.rowid WHERE texts MATCH ?", (query,)
        ):
            file_id, chunk, score = _checked(row, int, int, float)
            if counts[chunk] >= min_words and (score, chunk) < best.get(file_id, (inf, 0)):
                best[file_id] = score, chunk
        ranked = []
        may_be_shown = _Checker(self._roots)
        for row in db.execute("SELECT id, path, mtime_ns, size FROM files"):
            file_id, name, mtime_ns, size = _checked(row, int, bytes, int, int)
            if file_id not in best:
                continue
            path = Path(os.fsdecode(name))
            # Checked before the ranks are given, so that a file that is gone does not have one.
            if (within is None or path in within) and may_be_shown(path, (mtime_ns, size)):
                score, chunk = best[file_id]
                ranked.append((score, name, path, chunk))
        ranked.sort(key=lambda item: item[:2])
        best_chunks = {path: chunk for _, _, path, chunk in ranked}
        return ContentRanking(
            {path: -score for score, _, path, _ in ranked},
            {path: _snippet(db, query, best_chunks[path])
             for path in choose(list(best_chunks)) if path in best_chunks},
        )


class _Checker:
    """Checks files again, because they can have changed since the last update.

    The result is that of is_visible(), but each folder is resolved only once, as that is slow.
    """

    def __init__(self, roots: tuple[Path, ...]) -> None:
        self._roots = roots
        self._folders: dict[Path, bool] = {}

    def __call__(self, path: Path, version: tuple[int, int]) -> bool:
        """Return whether it is a visible and readable regular file, not a link, of that version."""
        folder = path.parent
        if folder not in self._folders:
            self._folders[folder] = is_visible(folder, self._roots)  # Calls ensure_inside_roots().
        return (
            self._folders[folder]
            and not path.name.startswith(".")
            and _version(path) == version
            and os.access(path, os.R_OK)
        )


def _mark_as_ours(db: sqlite3.Connection) -> None:
    """Mark a new database, before anything else is in it. So there are never tables without it."""
    if _application_id(db) == APPLICATION_ID:
        return
    with _transaction(db):
        if _application_id(db) == APPLICATION_ID:
            return  # Another process was faster.
        [tables] = _checked(db.execute("SELECT count(*) FROM sqlite_master").fetchone(), int)
        if tables:
            raise sqlite3.DatabaseError("the database has tables but not our application id")
        db.execute(f"PRAGMA application_id = {APPLICATION_ID:d}")


def _application_id(db: sqlite3.Connection) -> int:
    return _checked(db.execute("PRAGMA application_id").fetchone(), int)[0]


def _verify(db: sqlite3.Connection) -> None:
    """Raise DatabaseError for damage that would else only make matches disappear."""
    [result] = _checked(db.execute("PRAGMA quick_check(1)").fetchone(), str)
    if result != "ok":
        raise sqlite3.DatabaseError(f"the check of the database failed: {result}")


def _use_wal(db: sqlite3.Connection) -> None:
    """Let others read while one process writes. The database file remembers this mode."""
    try:
        db.execute("PRAGMA journal_mode = WAL")
    except sqlite3.OperationalError as exc:
        # SQLite does not wait here. The other process sets the same mode, and any mode works.
        if exc.sqlite_errorcode & 0xFF != sqlite3.SQLITE_BUSY:
            raise
        logger.debug("the journal mode was not set: %s", exc)


@contextmanager
def _transaction(db: sqlite3.Connection) -> Iterator[None]:
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.execute("COMMIT")
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK")


def _remove(db: sqlite3.Connection, path: Path) -> None:
    row = db.execute("SELECT id FROM files WHERE path = ?", (os.fsencode(path),)).fetchone()
    if row is not None:
        db.execute("DELETE FROM texts WHERE rowid IN (SELECT id FROM chunks WHERE file_id = ?)", row)
        db.execute("DELETE FROM chunks WHERE file_id = ?", row)
        db.execute("DELETE FROM files WHERE id = ?", row)


def _add(
    db: sqlite3.Connection, path: Path, version: tuple[int, int], chunks: Iterable[str]
) -> None:
    file_id = db.execute(
        "INSERT INTO files (path, mtime_ns, size) VALUES (?, ?, ?)", (os.fsencode(path), *version)
    ).lastrowid
    for chunk in chunks:
        chunk_id = db.execute("INSERT INTO chunks (file_id) VALUES (?)", (file_id,)).lastrowid
        db.execute("INSERT INTO texts (rowid, body) VALUES (?, ?)", (chunk_id, chunk))


def _snippet(db: sqlite3.Connection, query: str, chunk: int) -> str:
    """Return the part of a chunk with the most query words, on one line."""
    line = ""
    for tokens in SNIPPET_TOKENS:
        [text] = _checked(db.execute(
            "SELECT snippet(texts, 0, '', '', ?, ?) FROM texts WHERE texts MATCH ? AND rowid = ?",
            (ELLIPSIS, tokens, query, chunk),
        ).fetchone(), str)
        line = " ".join(text.split())
        if len(line) <= SNIPPET_CHARS:
            return line
    return line[: SNIPPET_CHARS - len(ELLIPSIS)] + ELLIPSIS


def _checked(row: tuple[Any, ...] | None, *types: type) -> tuple[Any, ...]:
    """Return the row if its values have these types. SQLite itself does not check that."""
    if row is None or [type(value) for value in row] != list(types):
        raise sqlite3.DatabaseError("a value in the database is missing or has a wrong type")
    return row


def _describe(exc: Exception) -> str:
    return str(exc) or type(exc).__name__  # A MemoryError has no message.


def _version(path: Path) -> tuple[int, int] | None:
    """Return the modification time and size of a regular file, or None. Does not follow links."""
    try:
        status = os.lstat(path)
    except OSError as exc:
        logger.debug("a file is gone: %s", exc)
        return None
    return (status.st_mtime_ns, status.st_size) if stat.S_ISREG(status.st_mode) else None


def _read(path: Path) -> tuple[str, tuple[int, int]]:
    """Return the text of a file, "" if it is not text, and the version that was read."""
    # The file can have been replaced since it was found.
    descriptor = os.open(path, os.O_RDONLY | _NO_SURPRISES)
    with open(descriptor, "rb") as file:
        # Before reading, so that a change during it is seen by the next update.
        status = os.fstat(descriptor)
        data = file.read(MAX_FILE_BYTES + 1) if stat.S_ISREG(status.st_mode) else b""
    is_text = b"\0" not in data and len(data) <= MAX_FILE_BYTES
    text = data.decode("utf-8-sig", "replace") if is_text else ""
    return text.replace("\r\n", "\n").replace("\r", "\n"), (status.st_mtime_ns, status.st_size)


def _chunks(text: str) -> Iterator[str]:
    """Split text at line ends into parts of at most CHUNK_CHARS that overlap.

    A line that is too long is split between words, or anywhere if it has no spaces.
    """
    start = 0
    while start < len(text):
        end = start + CHUNK_CHARS
        if end >= len(text):
            yield text[start:]
            return
        # After the overlap, so that every chunk brings something new.
        end = _last_break(text, start + OVERLAP_CHARS, end)
        yield text[start:end]
        start = _first_break(text, end - OVERLAP_CHARS, end)


def _last_break(text: str, start: int, end: int) -> int:
    """Return the end of the last line, or else word, that ends after `start`, or else `end`."""
    for separator in ("\n", " "):
        found = text.rfind(separator, start, end)
        if found >= 0:
            return found + 1
    return end


def _first_break(text: str, start: int, end: int) -> int:
    """Return the start of the first line, or else word, from `start` on, or else `start`."""
    for separator in ("\n", " "):
        found = text.find(separator, start - 1, end - 1)
        if found >= 0:
            return found + 1
    return start
