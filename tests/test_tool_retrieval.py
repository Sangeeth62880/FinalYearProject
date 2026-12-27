import math

import pytest

from assistant.context.tokens import count_tokens
from assistant.context.tool_retrieval import rank_tools, select_tools
from assistant.types import ToolSpec


def tool(name, description="", *examples):
    return ToolSpec(name, description, examples, {"type": "object"}, "low", ())


TOOLS = [
    tool("alpha", "Does one thing."),
    tool("beta", "Shows the weather."),
    tool("gamma", "Does another thing.", "is it going to rain?"),
    tool("set_timer", "Counts down."),
    tool("delta", "Does something else."),
]
MANY = [*TOOLS, *(tool(f"spare{letter}") for letter in "abcde")]


def names(tools):
    return [t.name for t in tools]


@pytest.mark.parametrize(
    ("request_text", "best"),
    [("start the timer", "set_timer"), ("weather please", "beta"), ("will there be rain", "gamma")],
)
def test_name_description_and_examples_are_all_searched(request_text, best):
    assert names(rank_tools(request_text, TOOLS, 1)) == [best]


def test_best_match_first_and_then_registration_order():
    ranked = rank_tools("weather and rain and more rain weather", TOOLS, 4)
    assert set(names(ranked)[:2]) == {"beta", "gamma"}
    assert names(ranked)[2:] == ["alpha", "set_timer"]
    assert names(rank_tools("timer", TOOLS, 3)) == ["set_timer", "alpha", "beta"]


def test_no_match_gives_registration_order():
    assert names(rank_tools("xyzzy", TOOLS, 3)) == ["alpha", "beta", "gamma"]
    assert names(rank_tools("", TOOLS, 2)) == ["alpha", "beta"]


def test_k_limits():
    assert rank_tools("timer", TOOLS, 0) == []
    assert names(rank_tools("timer", TOOLS, 99)) == [
        "set_timer", "alpha", "beta", "gamma", "delta"
    ]
    assert rank_tools("timer", [], 3) == []


def test_all_tools_in_registration_order_at_five_and_ranked_at_ten():
    assert select_tools("timer", TOOLS) == TOOLS
    assert len(MANY) == 10
    assert names(select_tools("timer", MANY)) == ["set_timer", "alpha", "beta"]


@pytest.mark.parametrize(("count", "shown"), [(5, 5), (6, 3), (9, 3)])
def test_tools_are_ranked_from_the_sixth_tool_on(count, shown):
    assert len(select_tools("timer", MANY[:count])) == shown


def test_select_limits_can_be_changed():
    assert names(select_tools("timer", TOOLS, k=2, show_all_up_to=4)) == ["set_timer", "alpha"]
    assert select_tools("timer", MANY, show_all_up_to=10) == MANY


@pytest.mark.parametrize(("length", "tokens"), [(0, 0), (1, 1), (3, 1), (4, 2), (7, 2), (8, 3)])
def test_count_tokens_rounds_up(length, tokens):
    assert count_tokens("x" * length) == tokens == math.ceil(length / 3.5)
