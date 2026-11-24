"""P1-12 (audit 2026-11-20): the agentic loop has a bounded TOTAL deadline.

Before this, only the judge was bounded -- the searches were not, so with
max_rounds=8 and media-heavy postprocessing one call could occupy minutes of
GPU with no cancellation.  These pin the contract: a deadline is always
positive and bounded (never "unbounded"), and an over-budget search fails OPEN
with whatever was already collected.
"""

from __future__ import annotations

import asyncio

import pytest

from multimodal_rag.agentic_retrieval import (
    DEFAULT_AGENTIC_DEADLINE_S,
    MAX_AGENTIC_DEADLINE_S,
    STOP_REASONS,
    AgenticConfig,
    coerce_agentic_config,
    run_agentic_retrieval,
)


def test_deadline_is_an_enumerated_stop_reason() -> None:
    assert "deadline" in STOP_REASONS


@pytest.mark.parametrize(
    "value",
    [0, 0.0, -1, -0.5, None, "", "abc", float("nan"), float("inf")],
)
def test_bad_deadline_values_never_mean_unbounded(value: object) -> None:
    """A config that serialises an absent value as 0 must not mean 'wait forever'."""
    cfg = AgenticConfig(deadline_s=value).normalized()  # type: ignore[arg-type]
    assert cfg.deadline_s == DEFAULT_AGENTIC_DEADLINE_S


def test_deadline_is_clamped_to_its_ceiling() -> None:
    assert AgenticConfig(deadline_s=10**9).normalized().deadline_s == MAX_AGENTIC_DEADLINE_S
    assert AgenticConfig(deadline_s=0.001).normalized().deadline_s > 0


def test_coerce_keeps_the_configured_deadline() -> None:
    assert coerce_agentic_config(AgenticConfig(deadline_s=42)).deadline_s == 42.0


async def _slow_search(_query: object):
    await asyncio.sleep(30)
    return []


async def _never_sufficient(_query: object, _results: object = None):
    return None


def test_over_budget_search_stops_with_deadline_and_returns_partial() -> None:
    """The loop must CANCELLED the search and fail open, not hang or raise."""

    async def main():
        return await run_agentic_retrieval(
            "q",
            _slow_search,
            _never_sufficient,
            AgenticConfig(deadline_s=0.05, judge_timeout_s=0.05),
        )

    results, trace = asyncio.run(asyncio.wait_for(main(), timeout=10))
    assert trace.stop_reason == "deadline"
    assert results == []
    assert trace.elapsed_s < 5, "the deadline must actually bound the wall clock"


def test_healthy_query_never_hits_the_deadline() -> None:
    """The default is generous: a fast search must behave exactly as before."""

    async def fast_search(_query: object):
        return [{"id": "a", "page_content": "hit", "score": 0.9}]

    async def sufficient(_query: object, _results: object = None):
        return {"sufficient": True, "missing": "", "rewrite": ""}

    async def main():
        return await run_agentic_retrieval("q", fast_search, sufficient)

    results, trace = asyncio.run(asyncio.wait_for(main(), timeout=10))
    assert trace.stop_reason == "sufficient"
    assert len(results) == 1
