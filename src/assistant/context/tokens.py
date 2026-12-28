"""Token counting."""

from __future__ import annotations

import math

CHARS_PER_TOKEN = 3.5


def count_tokens(text: str) -> int:
    """Estimate how many tokens `text` takes, without a tokenizer.

    This is only an estimate. Phase 7 checks it against the prompt token count reported by Ollama;
    if it is too low there, lower CHARS_PER_TOKEN.
    """
    return math.ceil(len(text) / CHARS_PER_TOKEN)
