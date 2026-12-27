"""File index and candidate retrieval over names, paths and metadata. File contents are not read."""

from __future__ import annotations

import logging
import os
import re
import time
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from assistant.context.ranking import BM25Ranker, tokenize, trigram_similarity
from assistant.paths import ensure_inside_roots, is_visible
from assistant.types import FileCandidate, FileRetrieval

DEFAULT_K = 5
TYPE_SUFFIXES = {
    "pdf": (".pdf",),
    "markdown": (".md", ".markdown"),
    "md": (".md", ".markdown"),
    "text": (".txt",),
    "txt": (".txt",),
}
RECENCY_WORDS = frozenset({"latest", "newest", "recent", "last"})
SECONDS_PER_DAY = 86_400

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalConfig:
    """Weights and limits for candidate_files(). Every signal is 0 to 1 before weighting."""

    name_weight: float = 1.0
    path_weight: float = 0.3
    trigram_weight: float = 0.3
    extension_weight: float = 0.3
    recency_weight: float = 0.5
    tie_margin: float = 0.10
    min_score: float = 0.1
    trigram_min_length: int = 4
    trigram_min_similarity: float = 0.4
    recency_half_days: float = 7.0  # A file this old gets half of the recency boost.


DEFAULT_RETRIEVAL = RetrievalConfig()


@dataclass(frozen=True)
class IndexEntry:
    """One visible file or folder. `folders` are its parent folder names below the root."""

    path: Path
    is_dir: bool
    mtime: float
    folders: tuple[str, ...]


class FileIndex:
    """The visible files and folders below the roots, or only those below `folder`.

    The roots themselves are not entries. A link to a folder is an entry but is not followed.
    """

    def __init__(self, roots: Iterable[Path], folder: Path | None = None) -> None:
        self._roots = tuple(Path(root).resolve() for root in roots)
        self._starts = (
            self._roots if folder is None else (ensure_inside_roots(folder, self._roots),)
        )
        self.refresh()

    @property
    def entries(self) -> tuple[IndexEntry, ...]:
        """All entries, sorted by path."""
        return self._entries

    def refresh(self) -> None:
        """Walk the folders again."""
        # Keyed by path, because one root can be inside another.
        found = dict(item for start in self._starts for item in self._walk(start))
        entries = (self._entry(path, is_dir) for path, is_dir in sorted(found.items()))
        self._entries = tuple(entry for entry in entries if entry is not None)

    def _walk(self, start: Path) -> Iterator[tuple[Path, bool]]:
        """Yield (path, is_dir) for everything visible below `start`."""
        for current, folder_names, file_names in os.walk(start, onerror=_log_walk_error):
            folder = Path(current)
            # Yielded here and not by its parent, so that an unreadable folder is left out.
            if folder != start:
                yield folder, True
            folder_names[:] = [n for n in folder_names if is_visible(folder / n, self._roots)]
            yield from ((folder / n, True) for n in folder_names if os.path.islink(folder / n))
            for name in file_names:
                file = folder / name
                # Leaves out broken links and special files such as pipes.
                if is_visible(file, self._roots) and os.path.isfile(file):
                    yield file, False

    def _entry(self, path: Path, is_dir: bool) -> IndexEntry | None:
        try:
            mtime = path.stat().st_mtime
        except OSError as exc:
            logger.warning("cannot index a file or folder: %s", exc)
            return None
        # With nested roots the outermost one applies, so no parent folder name is missed.
        root = min((r for r in self._roots if path.is_relative_to(r)), key=lambda r: len(r.parts))
        return IndexEntry(path, is_dir, mtime, path.relative_to(root).parts[:-1])


def candidate_files(
    request: str,
    index: FileIndex,
    k: int = DEFAULT_K,
    config: RetrievalConfig = DEFAULT_RETRIEVAL,
    now: float | None = None,
) -> FileRetrieval:
    """Rank the indexed files and folders against `request` and detect ties for the best one.

    `now` is a timestamp in seconds, by default the current time. `tied` is computed before the
    cut to `k`, so it can hold more files than `candidates`.
    """
    named = _uniquely_named(request, index.entries)
    ranked = [
        FileCandidate(entry.path, entry.is_dir, score, entry.mtime)
        for entry, score, kept in _ranked(request, index.entries, named, config, now)
        if kept
    ]
    tied = () if named else _tied(ranked, config.tie_margin)
    return FileRetrieval(candidates=tuple(ranked[:k]), tied=tied)


def search_files(
    query: str, index: FileIndex, config: RetrievalConfig = DEFAULT_RETRIEVAL
) -> list[Path]:
    """Return files in candidate_files() order: those that match every query word, if there are any,
    else those that match at least one.

    A word matches if it is in the file name or a parent folder name, is close to a word there, or
    names the file type. Only partial matches can be left out for a low score.
    """
    words = tokenize(query)
    named = _uniquely_named(query, index.entries)
    files = [
        (entry.path, kept, [_word_matches(word, entry, config) for word in words])
        for entry, _, kept in _ranked(query, index.entries, named, config, None)
        if not entry.is_dir
    ]
    # A query without words, such as "---", can still be a full file name.
    complete = [path for path, kept, found in files if all(found) and (words or kept)]
    return complete or [path for path, kept, found in files if kept and any(found)]


def mentions(request: str, phrase: str) -> bool:
    """Return True if `phrase` is in `request` as whole words, in any case and spacing."""
    words, text = (_normalise_name(" ".join(part.split())) for part in (phrase, request))
    return bool(_name_spans(words, text))


def named_paths(request: str, paths: Iterable[Path]) -> set[Path]:
    """Return those of `paths` that `request` names, by base name or with some of the folders.

    "docs/a.txt" names /home/docs/a.txt, but not /home/docs/old/a.txt too, although "a.txt" is in it.
    """
    text = _normalise_name(request)
    spans = {path: _longest_name_spans(path, text) for path in paths}
    every_span = {span for found in spans.values() for span in found}
    return {
        path for path, found in spans.items()
        if any(not _is_inside_another(span, every_span) for span in found)
    }


def _ranked(
    request: str,
    entries: tuple[IndexEntry, ...],
    named: set[int],
    config: RetrievalConfig,
    now: float | None,
) -> list[tuple[IndexEntry, float, bool]]:
    """Return every entry, best first, with its score and whether that is enough to keep it."""
    scores = _scores(request, entries, config, time.time() if now is None else now)
    order = sorted(
        range(len(entries)), key=lambda i: (i not in named, -scores[i], entries[i].path)
    )
    return [
        (entries[i], scores[i], i in named or (scores[i] > 0 and scores[i] >= config.min_score))
        for i in order
    ]


def _scores(
    request: str, entries: tuple[IndexEntry, ...], config: RetrievalConfig, now: float
) -> list[float]:
    words = set(tokenize(request))
    names = _bm25_scores(request, [entry.path.name for entry in entries])
    folders = _bm25_scores(request, [" ".join(entry.folders) for entry in entries])
    trigrams = _trigram_scores(words, entries, config)
    suffixes = {suffix for word in words for suffix in TYPE_SUFFIXES.get(word, ())}
    wants_recent = not words.isdisjoint(RECENCY_WORDS)
    return [
        config.name_weight * names[i]
        + config.path_weight * folders[i]
        + config.trigram_weight * trigrams[i]
        + config.extension_weight * (not entry.is_dir and entry.path.suffix.lower() in suffixes)
        + config.recency_weight * (_recency(entry.mtime, now, config) if wants_recent else 0.0)
        for i, entry in enumerate(entries)
    ]


def _bm25_scores(request: str, docs: list[str]) -> list[float]:
    """BM25 scores divided by the best one."""
    ranker = BM25Ranker()
    ranker.fit(docs)
    ranked = ranker.rank(request)
    scores = [0.0] * len(docs)
    for i, score in ranked:
        scores[i] = score / ranked[0][1]
    return scores


def _trigram_scores(
    words: set[str], entries: tuple[IndexEntry, ...], config: RetrievalConfig
) -> list[float]:
    """The best similarity between a request word and a word of each name."""
    names = [set(tokenize(entry.path.name)) for entry in entries]
    best = {
        token: max((_similarity(word, token, config) for word in words), default=0.0)
        for token in set().union(*names)
    }
    return [max((best[token] for token in name), default=0.0) for name in names]


def _similarity(word: str, token: str, config: RetrievalConfig) -> float:
    """Trigram similarity, or 0 if the request word is too short or they are not alike."""
    if len(word) < config.trigram_min_length:
        return 0.0
    similarity = trigram_similarity(word, token)
    return similarity if similarity >= config.trigram_min_similarity else 0.0


def _recency(mtime: float, now: float, config: RetrievalConfig) -> float:
    age_days = max(0.0, now - mtime) / SECONDS_PER_DAY
    return config.recency_half_days / (config.recency_half_days + age_days)


def _tied(ranked: list[FileCandidate], margin: float) -> tuple[Path, ...]:
    # Compared with the best file, not the best entry: a folder that ranks higher, such as
    # "report/", does not make it clear which report file is meant.
    files = [candidate for candidate in ranked if not candidate.is_dir]
    if not files:
        return ()
    threshold = files[0].score * (1 - margin)
    tied = tuple(file.path for file in files if file.score >= threshold)
    return tied if len(tied) > 1 else ()


def _uniquely_named(request: str, entries: tuple[IndexEntry, ...]) -> set[int]:
    """Return the files whose full base name is in the request and belongs to no other file."""
    text = _normalise_name(request)
    files: dict[str, list[int]] = {}
    for i, entry in enumerate(entries):
        if not entry.is_dir:
            files.setdefault(_normalise_name(entry.path.name), []).append(i)
    spans = [(span, name) for name in files if name in text for span in _name_spans(name, text)]
    # "grocery list.txt" does not also name "list.txt".
    every_span = {span for span, _ in spans}
    named = {name for span, name in spans if not _is_inside_another(span, every_span)}
    return {files[name][0] for name in named if len(files[name]) == 1}


def _longest_name_spans(path: Path, text: str) -> list[tuple[int, int]]:
    """Find `path` in `text` with as many of its folders as are there."""
    names = (str(Path(*path.parts[start:])) for start in range(len(path.parts)))
    return next(filter(None, (_name_spans(_normalise_name(name), text) for name in names)), [])


def _is_inside_another(span: tuple[int, int], spans: Iterable[tuple[int, int]]) -> bool:
    return any(s <= span[0] and span[1] <= e and (s, e) != span for s, e in spans)


def _normalise_name(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _name_spans(name: str, text: str) -> list[tuple[int, int]]:
    """Find `name` in `text` where it is not part of a longer name, as in "old-name" or "name.bak"."""
    pattern = rf"(?<![\w.-]){re.escape(name)}(?![\w-]|\.\w)"
    return [match.span() for match in re.finditer(pattern, text)]


def _word_matches(word: str, entry: IndexEntry, config: RetrievalConfig) -> bool:
    tokens = tokenize(" ".join((*entry.folders, entry.path.name)))
    return (
        word in tokens
        or entry.path.suffix.lower() in TYPE_SUFFIXES.get(word, ())
        or any(_similarity(word, token, config) for token in tokens)
    )


def _log_walk_error(exc: OSError) -> None:
    logger.warning("cannot search a folder: %s", exc)
