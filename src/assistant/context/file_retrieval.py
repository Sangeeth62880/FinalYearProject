"""File index and candidate retrieval over names, paths and metadata.

File contents are not read here. With a content index, its results are merged with those by name.
"""

from __future__ import annotations

import logging
import os
import re
import time
import unicodedata
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from assistant.context.ranking import BM25Ranker, tokenize, trigram_similarity
from assistant.paths import ensure_inside_roots, is_visible
from assistant.types import FileCandidate, FileRetrieval

if TYPE_CHECKING:
    from assistant.context.content_search import ContentIndex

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
RRF_OFFSET = 60  # Of reciprocal rank fusion.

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
    content: ContentIndex | None = None,
    always: Collection[Path] = (),
) -> FileRetrieval:
    """Rank the indexed files and folders against `request` and detect ties for the best one.

    `now` is a timestamp in seconds, by default the current time. `tied` is computed before the
    cut to `k`, so it can hold more files than `candidates`.

    With `content`, the files whose text matches are merged into the ranking, and the scores are
    those of the merged ranking. `tied` is the same as without it: it depends on names only. The
    real files in `always` are then returned too if they match but are not among the best `k`.
    """
    named = _uniquely_named(request, index.entries)
    ranked = [
        FileCandidate(entry.path, entry.is_dir, score, entry.mtime)
        for entry, score, kept in _ranked(request, index.entries, named, config, now)
        if kept
    ]
    tied = () if named else _tied(ranked, config.tie_margin)
    if content is not None:
        return FileRetrieval(_with_content(request, ranked, index, content, k, always), tied)
    return FileRetrieval(candidates=tuple(ranked[:k]), tied=tied)


def search_files(
    query: str,
    index: FileIndex,
    config: RetrievalConfig = DEFAULT_RETRIEVAL,
    content: ContentIndex | None = None,
) -> list[Path]:
    """Return files in candidate_files() order: those that match every query word, if there are any,
    else those that match at least one.

    A word matches if it is in the file name or a parent folder name, is close to a word there, or
    names the file type. Only partial matches can be left out for a low score.

    With `content`, all files whose text matches are added, and nothing is left out for them. They come after files that match every word by name, and are merged with partial
    matches. The result does not say which files were found by name, so it cannot settle which of
    several files is meant: one of them can be here only because of its text.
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
    by_name = complete or [path for path, kept, found in files if kept and any(found)]
    if content is None:
        return by_name
    # The content index has no links, so a file can be in `index` only as a link to it.
    paths = {_real(path): path for path, _, _ in files}
    ranking = content.rank(query, match="all" if complete else "most", within=paths)
    by_content = [paths[path] for path in ranking.scores]
    return list(_merged(by_name, by_content, _fully_named(query, index.entries), complete))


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


def _with_content(
    request: str,
    ranked: list[FileCandidate],
    index: FileIndex,
    content: ContentIndex,
    k: int,
    always: Collection[Path],
) -> tuple[FileCandidate, ...]:
    """Merge the whole ranking by name with that by content, and only then cut it to `k`.

    Files with their full name in the request stay first.
    """
    files = {entry.path: entry for entry in index.entries if not entry.is_dir}
    by_name = {candidate.path: candidate for candidate in ranked}
    first = _fully_named(request, index.entries)

    def shown(by_content: Iterable[Path]) -> dict[Path, float]:
        merged = _merged(list(by_name), list(by_content), first)
        return {
            path: score for place, (path, score) in enumerate(merged.items())
            if place < k or _real(path) in always
        }

    scores, snippets = content.rank(
        request, match="most", within=files, choose=lambda paths: map(_real, shown(paths))
    )
    return tuple(
        replace(
            by_name.get(path) or FileCandidate(path, False, 0.0, files[path].mtime),
            score=score,
            snippet=snippets.get(_real(path)),
        )
        for path, score in shown(scores).items()
    )


def _merged(
    by_name: list[Path], by_content: list[Path], *first: Iterable[Path]
) -> dict[Path, float]:
    """Merge two rankings by reciprocal rank fusion. Returns the scores, best first.

    The files in `first` come before all others, group by group. A file and the links to it are one
    result, under the path that is best by name. Equal scores keep the order of the rankings.
    """
    scores: dict[Path, float] = {}
    shown: dict[Path, Path] = {}
    for ranking in (by_name, by_content):
        for path in ranking:
            shown.setdefault(_real(path), path)
        for rank, file in enumerate(dict.fromkeys(map(_real, ranking)), 1):
            scores[file] = scores.get(file, 0.0) + 1 / (RRF_OFFSET + rank)
    groups = [set(map(_real, group)) for group in first]
    order = sorted(scores, key=lambda file: (*(file not in g for g in groups), -scores[file]))
    return {shown[file]: scores[file] for file in order}


def _real(path: Path) -> Path:
    """Follow an indexed path if it is a link. Its parent folders are never links."""
    return Path(os.path.realpath(path)) if os.path.islink(path) else path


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
    return {same[0] for same in _files_by_full_name(request, entries) if len(same) == 1}


def _fully_named(request: str, entries: tuple[IndexEntry, ...]) -> set[Path]:
    """Return the files whose full base name is in the request, also if several have that name."""
    return {entries[i].path for same in _files_by_full_name(request, entries) for i in same}


def _files_by_full_name(request: str, entries: tuple[IndexEntry, ...]) -> list[list[int]]:
    """Return the files with each full base name that is in the request."""
    text = _normalise_name(request)
    files: dict[str, list[int]] = {}
    for i, entry in enumerate(entries):
        if not entry.is_dir:
            files.setdefault(_normalise_name(entry.path.name), []).append(i)
    spans = [(span, name) for name in files if name in text for span in _name_spans(name, text)]
    # "grocery list.txt" does not also name "list.txt".
    every_span = {span for span, _ in spans}
    named = {name for span, name in spans if not _is_inside_another(span, every_span)}
    return [files[name] for name in named]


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
