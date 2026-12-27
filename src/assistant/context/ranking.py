"""Tokenization and text ranking."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Protocol

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "s", "t", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
})
PLURAL_MIN_LENGTH = 4
TRIGRAM_LENGTH = 3
# Padding as in PostgreSQL's pg_trgm: the start of a word counts for more than its end.
TRIGRAM_PREFIX = "  "
TRIGRAM_SUFFIX = " "

_WORD = re.compile(r"[^\W_]+")
_LETTERS_OR_DIGITS = re.compile(r"\d+|[^\W\d_]+")


def tokenize(text: str) -> list[str]:
    """Split text into normalised words. A word such as "v3" also gives its parts, "v" and "3"."""
    tokens = []
    for word in _WORD.findall(unicodedata.normalize("NFKC", text).lower()):
        parts = _LETTERS_OR_DIGITS.findall(word)
        tokens += [word, *parts] if len(parts) > 1 else [word]
    return [_singular(token) for token in tokens if token not in STOPWORDS]


def _singular(token: str) -> str:
    is_plural = (
        len(token) >= PLURAL_MIN_LENGTH and token.endswith("s") and not token.endswith("ss")
    )
    return token[:-1] if is_plural else token


class Ranker(Protocol):
    """Ranks documents, identified by their position in the fitted list, against a query."""

    def fit(self, docs: list[str]) -> None:
        """Replace the documents to rank."""

    def rank(self, query: str) -> list[tuple[int, float]]:
        """Return (index, score) by descending score, then index. Zero scores are left out."""


class BM25Ranker:
    """Okapi BM25 with an IDF that is never negative. A repeated query word counts once."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self.fit([])

    def fit(self, docs: list[str]) -> None:
        """Replace the documents to rank."""
        self._counts = [Counter(tokenize(doc)) for doc in docs]
        self._lengths = [counts.total() for counts in self._counts]
        self._average_length = sum(self._lengths) / len(docs) if docs else 0.0
        self._doc_frequency = Counter(token for counts in self._counts for token in counts)

    def rank(self, query: str) -> list[tuple[int, float]]:
        """Return (index, score) by descending score, then index. Zero scores are left out."""
        idf = {t: self._idf(t) for t in dict.fromkeys(tokenize(query)) if t in self._doc_frequency}
        scores = ((index, self._score(index, idf)) for index in range(len(self._counts)))
        return sorted(
            ((index, score) for index, score in scores if score > 0),
            key=lambda item: (-item[1], item[0]),
        )

    def _idf(self, token: str) -> float:
        n = self._doc_frequency[token]
        return math.log(1 + (len(self._counts) - n + 0.5) / (n + 0.5))

    def _score(self, index: int, idf: dict[str, float]) -> float:
        counts = self._counts[index]
        matched = [token for token in idf if token in counts]
        if not matched:
            return 0.0
        relative_length = self._lengths[index] / self._average_length
        saturation = self._k1 * (1 - self._b + self._b * relative_length)
        return sum(
            idf[t] * counts[t] * (self._k1 + 1) / (counts[t] + saturation) for t in matched
        )


def trigram_similarity(a: str, b: str) -> float:
    """Return the Jaccard similarity, 0 to 1, of the character trigrams of two padded words."""
    if not a or not b:
        return 0.0
    first, second = _trigrams(a), _trigrams(b)
    return len(first & second) / len(first | second)


def _trigrams(word: str) -> set[str]:
    padded = f"{TRIGRAM_PREFIX}{word}{TRIGRAM_SUFFIX}"
    return {padded[i : i + TRIGRAM_LENGTH] for i in range(len(padded) - TRIGRAM_LENGTH + 1)}
