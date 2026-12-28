"""Per-request labels that stand in for real paths.

The model sees "File 1 (notes.txt)" and passes "File 1" back. File names and file contents are
untrusted, so a label is valid only if it was issued here, never because it appears in some text.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections.abc import Callable, Collection, Iterable
from pathlib import Path
from typing import Any

from assistant.paths import ensure_inside_roots

HIDDEN_PATH = "[path]"
REPLACEMENT = "?"
MAX_NAME_CHARS = 80
NAME_END_CHARS = 20  # Kept when a name is shortened, so that the extension is still visible.
ELLIPSIS = "..."

# Control characters, invisible format characters, bytes that are not UTF-8, line and paragraph
# separators.
UNSAFE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})

BROKEN_MARKER = "[marker removed]"

# Anything that reads like a block marker, in any case and spacing, with "<" before it or ">" after.
_WORD = r"[\s_-]*".join("untrusted")
_MARKER = re.compile(
    rf"<[<\s]*+[^<>]{{0,20}}?{_WORD}(?:[^<>]{{0,80}}>(?:\s*>)*)?|(?:end[\s_-]*)?{_WORD}\s*>(?:\s*>)*",
    re.IGNORECASE,
)
# Text from a file cannot mean a label of this request, but it can look like one.
_LABEL = re.compile(r"(?<![^\W\d_])(files?|folders?)\s*\d+", re.IGNORECASE)
_BRACKET_RUN = re.compile(r"([<>])(?:\s*\1){2,}")

# A known path is replaced by its label only between these characters. Anything else could be part
# of a longer name, and then the path is hidden instead of being given the label of another file.
_PATH_START = r"""(?<![^\s"'`(\[{<>|,;:=])"""
_PATH_END = r"""(?=[.!?]*(?:[\s"'`)\]}<>|,;:]|\Z))"""
_PATH_CHAR = r"""[^\s"'`]"""
_NEVER = r"(?!)"


class UnknownAlias(Exception):
    """Raised for a path argument that is not a label issued in this request."""


class AliasMap:
    """Labels for the real paths of one request. A label never changes once it is issued."""

    def __init__(self, roots: Iterable[Path]) -> None:
        given = [Path(root) for root in roots]
        self._roots = tuple(root.resolve() for root in given)
        self._root_texts = {str(root) for root in (*given, *self._roots) if root.is_absolute()}
        self._labels: dict[Path, str] = {}
        self._paths: dict[str, Path] = {}
        # Every spelling a path was given in, because tools print links as links.
        self._spellings: dict[str, Path] = {}

    @property
    def roots(self) -> tuple[Path, ...]:
        """The resolved roots, in the order they were given."""
        return self._roots

    def contains_root(self, text: str) -> bool:
        """Return True if any root is anywhere in `text`, in any spelling it was given in."""
        return any(root in text for root in self._root_texts)

    def alias_for(self, path: str | Path) -> str:
        """Return the label of `path`, issuing one on first use.

        Raises PermissionError if the path is outside the roots.
        """
        resolved = ensure_inside_roots(Path(path), self._roots)
        if resolved not in self._labels:
            kind = "Folder" if os.path.isdir(resolved) else "File"
            number = 1 + sum(label.startswith(kind) for label in self._paths)
            label = f"{kind} {number}"
            self._labels[resolved] = label
            self._paths[label] = resolved
        as_written = Path(path).expanduser()
        for spelling in (resolved, as_written):
            if spelling.is_absolute():
                self._spellings[str(spelling)] = resolved
        return self._labels[resolved]

    def describe(self, path: str | Path) -> str:
        """Return the display form of `path`, such as "File 1 (notes.txt)"."""
        return self._display(self.alias_for(path))

    def resolve(self, label: str) -> Path:
        """Return the real path of an issued label or of its exact display form.

        Raises UnknownAlias for anything else.
        """
        # The message does not repeat the argument, which may be a real path.
        unknown = UnknownAlias('Not a label from this request. Use a label as shown, like "File 1".')
        if not isinstance(label, str):
            raise unknown
        text = label.strip()
        short, bracket, _ = text.partition(" (")
        issued = next((known for known in self._paths if known.lower() == short.lower()), None)
        if issued is None:
            raise unknown
        if bracket and issued + text[len(short):] != self._display(issued):
            raise unknown
        return self._paths[issued]

    def resolve_args(self, args: dict[str, Any], path_args: Collection[str]) -> dict[str, Any]:
        """Return a copy of `args` with the labels under the `path_args` keys resolved to Paths.

        Keys that are absent or None are skipped. Raises UnknownAlias.
        """
        return {
            key: self.resolve(value) if key in path_args and value is not None else value
            for key, value in args.items()
        }

    def register_all(self, paths: Iterable[Path]) -> None:
        """Issue a label for each path that has none."""
        for path in paths:
            self.alias_for(path)

    def scrub(self, text: str) -> str:
        """Replace known paths by their display form, and other text starting with a root by "[path]".

        No root is left anywhere in the result, so /tmp/ab is hidden too if /tmp/a is a root, and
        every "/" starts a hidden path if the root is "/". "[path]" ends at whitespace or a quote,
        so the rest of an unregistered path with a space in it stays visible. Register the paths of
        a tool result before scrubbing its output.
        """
        spelling = _any_of(self._spellings)
        # Known paths are hidden whole, with their spaces, where they are part of a longer name.
        hidden = _any_of(self._root_texts | self._spellings.keys())
        # (?>...) keeps to the longest known path, so if that one is part of a longer name, a
        # shorter one is not taken instead. The exception is a full line in a list of paths, where
        # a file named "a" must keep its label when there is also one named "a" plus a newline.
        known = rf"{_PATH_START}(?:(?>{spelling})/?{_PATH_END}|{spelling}(?=\n{hidden}))"
        # Stops at a known path, as in "/root/other:/root/known.txt". One pattern, so that text put
        # in by one replacement is never matched by another.
        pattern = f"(?P<known>{known})|{hidden}(?:(?!{known})(?:{hidden}|{_PATH_CHAR}))*"

        def replacement(match: re.Match[str]) -> str:
            found = match["known"]
            if found is None:
                return HIDDEN_PATH
            path = self._spellings.get(found) or self._spellings[found.removesuffix("/")]
            return self._display(self._labels[path])

        return self._hide_roots(re.sub(pattern, replacement, text))

    def clean(self, text: str) -> str:
        """Return `text`, for example a scrubbed output, safe to show in a prompt.

        The display forms of issued labels stay as they are, because `resolve` accepts no other form,
        and they are clean already. Each line is cleaned by itself, so the prompt has to put
        something in front of every line. No root is left in the result.
        """
        shown = re.compile(f"({_any_of(self._displays())})")
        # split() returns the text between the display forms at even places.
        lines = (
            "".join(part if index % 2 else _clean_line(part)
                    for index, part in enumerate(shown.split(line)))
            for line in text.splitlines()
        )
        return self._hide_roots("\n".join(lines))

    def clean_to_line(self, text: str) -> str:
        """Return `text` on one line, with single spaces, and cleaned as by `clean`."""
        # Joined first, so that a marker that was split over lines is found.
        clean = self.clean(" ".join(text.split()))
        return self._hide_roots(" ".join(clean.split()))

    def clean_excerpt(self, text: str, max_chars: int) -> str:
        """Return `text` from a file as one clean line of at most `max_chars` characters.

        Unlike `clean`, it leaves no label in it, issued or not, and hides known paths too.
        """
        hidden = _any_of(self._root_texts | self._spellings.keys())
        line = self.clean_to_line(re.sub(f"{hidden}(?:{hidden}|{_PATH_CHAR})*", HIDDEN_PATH, text))
        line = _replace_folded(_LABEL, lambda match: f"{match[1]} {REPLACEMENT}", line)
        line = self._hide_roots(line)
        return line if len(line) <= max_chars else line[: max_chars - len(ELLIPSIS)] + ELLIPSIS

    def cut(self, text: str, end: int) -> str:
        """Return `text[:end]`, or less if that would end inside the display form of a label."""
        for match in re.finditer(_any_of(self._displays()), text):
            if match.start() < end < match.end():
                return text[: match.start()]
        return text[:end]

    def shown_in(self, text: str) -> tuple[Path, ...]:
        """Return the real paths whose display form is in `text`, in the order of their labels."""
        return tuple(path for label, path in self._paths.items() if self._display(label) in text)

    def labels_in(self, text: str, calls: str) -> dict[str, str]:
        """Return the labels that can be seen in a prompt, each with its display form.

        That is every label with its display form in `text` or `calls`, and every label that is alone
        in quotes in `calls`, the calls so far as JSON. A bare "File 1" elsewhere is only text.
        """
        displays = {label: self._display(label) for label in self._paths}
        return {label: display for label, display in displays.items()
                if display in text or f'"{label}"' in calls or _in_json(display) in calls}

    def expand(self, text: str) -> str:
        """Replace issued labels and their display forms by real paths, for text shown to the user."""
        paths = {form: str(path) for label, path in self._paths.items()
                 for form in (label, self._display(label))}
        # "File 1" is not a label in "File 12", "File 1.txt" or "MyFile 1".
        pattern = rf"(?<!\w)(?:{_any_of(self._displays())}"
        pattern += rf"|{_any_of(self._paths)}(?!\w|\.\w))"
        return re.sub(pattern, lambda match: paths[match[0]], text)

    def _hide_roots(self, text: str) -> str:
        """Hide the roots that appear when characters inside or around them are removed."""
        while self.contains_root(text):  # Again if the root has a folder named "[path]".
            text = re.sub(_any_of(self._root_texts), HIDDEN_PATH, text)
        return text

    def _displays(self) -> list[str]:
        return [self._display(label) for label in self._paths]

    def _display(self, label: str) -> str:
        return f"{label} ({_safe_name(self._paths[label].name)})"


def _in_json(text: str) -> str:
    """Return `text` as it is written inside a JSON string, where quotes and backslashes are escaped."""
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _clean_line(line: str) -> str:
    """Return `line` without control characters and without anything like a block marker.

    Every other character stays as it is.
    """
    clean = "".join(_clean_char(char) for char in line.replace("\t", " "))
    clean = _replace_folded(_MARKER, lambda _: BROKEN_MARKER, clean)
    return _replace_folded(_BRACKET_RUN, lambda match: match[1], clean)


def _replace_folded(
    pattern: re.Pattern[str], replacement: Callable[[re.Match[str]], str], text: str
) -> str:
    """Replace what `pattern` finds in `text`, also if it is spelled in full-width characters.

    Only the matches are changed. Folding the whole text could spell a real path in a file name.
    """
    folded = [unicodedata.normalize("NFKC", char) for char in text]
    # The place in `text` of every folded character, as one character can fold to several.
    places = [place for place, part in enumerate(folded) for _ in part]
    parts, end = [], 0
    for match in pattern.finditer("".join(folded)):
        parts += [text[end : places[match.start()]], replacement(match)]
        end = places[match.end() - 1] + 1
    return "".join([*parts, text[end:]])


def _clean_char(char: str) -> str:
    category = unicodedata.category(char)
    if category not in UNSAFE_CATEGORIES:
        return char
    return "" if category == "Cf" else REPLACEMENT


def _any_of(texts: Iterable[str]) -> str:
    """Return a pattern for any of `texts`, the longest one that fits first."""
    longest_first = sorted(texts, key=lambda text: (-len(text), text))
    return f"(?:{'|'.join(map(re.escape, longest_first)) or _NEVER})"


def _safe_name(name: str) -> str:
    """Return a file name as one clean line of limited length, without any "/"."""
    safe = "".join(
        REPLACEMENT if unicodedata.category(char) in UNSAFE_CATEGORIES else char for char in name
    )
    # A run of spaces is hard for the model to copy.
    clean = _clean_line(re.sub(r"\s+", " ", safe))
    if len(clean) <= MAX_NAME_CHARS:
        return clean
    start = MAX_NAME_CHARS - NAME_END_CHARS - len(ELLIPSIS)
    return clean[:start] + ELLIPSIS + clean[-NAME_END_CHARS:]
