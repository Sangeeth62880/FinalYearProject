"""Ranking and selection of tools for a request."""

from __future__ import annotations

from collections.abc import Sequence

from assistant.context.ranking import BM25Ranker
from assistant.types import ToolSpec

DEFAULT_K = 3
SHOW_ALL_UP_TO = 5


def rank_tools(request: str, tools: Sequence[ToolSpec], k: int) -> list[ToolSpec]:
    """Return the `k` tools that fit `request` best, best first.

    `tools` is in registration order. If fewer than `k` match at all, the first of the others
    follow in that order.
    """
    ranker = BM25Ranker()
    ranker.fit([_searchable_text(tool) for tool in tools])
    matching = [index for index, _ in ranker.rank(request)]
    others = [index for index in range(len(tools)) if index not in matching]
    return [tools[index] for index in (matching + others)[:max(k, 0)]]


def select_tools(
    request: str,
    tools: Sequence[ToolSpec],
    k: int = DEFAULT_K,
    show_all_up_to: int = SHOW_ALL_UP_TO,
) -> list[ToolSpec]:
    """Return the tools to show: all of them if there are few, else the best `k`."""
    if len(tools) <= show_all_up_to:
        return list(tools)
    return rank_tools(request, tools, k)


def _searchable_text(tool: ToolSpec) -> str:
    return " ".join((tool.name, tool.description, *tool.examples))
