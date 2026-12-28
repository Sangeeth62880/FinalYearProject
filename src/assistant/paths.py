"""Path safety checks. Roots are expected to be resolved, as Config.from_env() does."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)


def ensure_inside_roots(path: Path, roots: Iterable[Path]) -> Path:
    """Return `path` resolved if it is a root or below one, else raise PermissionError."""
    try:
        resolved = Path(path).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise PermissionError(f"cannot resolve path: {path}") from exc
    if not any(resolved.is_relative_to(root) for root in roots):
        raise PermissionError(f"path is outside the allowed roots: {path}")
    return resolved


def is_hidden(path: Path, roots: Iterable[Path]) -> bool:
    """Return True if any component below the root starts with ".".

    Both the path as written and its symlink target are checked, so a visible link to a hidden
    file is hidden. With nested roots, the deepest one applies. Raises PermissionError if the
    path is outside the roots.
    """
    roots = tuple(roots)
    resolved = ensure_inside_roots(path, roots)
    as_written = Path(os.path.abspath(Path(path).expanduser()))
    return _has_hidden_part(resolved, roots) or _has_hidden_part(as_written, roots)


def is_visible(path: Path, roots: Iterable[Path]) -> bool:
    """Return True if `path` is inside the roots and not hidden."""
    try:
        return not is_hidden(path, roots)
    except PermissionError as exc:
        logger.debug("skipped: %s", exc)
        return False


def _has_hidden_part(path: Path, roots: tuple[Path, ...]) -> bool:
    containing = [root for root in roots if path.is_relative_to(root)]
    if not containing:
        return False
    root = max(containing, key=lambda r: len(r.parts))
    return any(part.startswith(".") for part in path.relative_to(root).parts)
