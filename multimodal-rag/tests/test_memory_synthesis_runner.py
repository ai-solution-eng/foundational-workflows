"""Tests for memory_synthesis_runner — the pass degrades to fewer merges, never to lost memories."""

from __future__ import annotations

import asyncio

from multimodal_rag.memory_synthesis import PLAYBOOK_CANDIDATE_KIND
from multimodal_rag.memory_synthesis_runner import run_synthesis


def _record(memory_id: str, project: str = "proj") -> dict:
    header = f"[MEMORY INDEX | project: {project} | type: session-summary | topics: alpha]"
    return {
        "memory_id": memory_id,
        "page_content": f"{header}\n## What we did\nbody {memory_id}",
        "metadata": {"memory_kind": "project-summary", "memory_ts": "2026-11-01T00:00:00+00:00"},
    }


def _records(count: int = 4, project: str = "proj") -> list[dict]:
    return [_record(f"m{i}", project) for i in range(count)]


def _run(records, chat, **kwargs):
    kwargs.setdefault("plan_config", {"min_cluster_size": 2})
    return asyncio.run(
        run_synthesis(
            records=records,
            chat=chat,
            pass_id="pass1",
            now_iso="2026-12-01T00:00:00+00:00",
            **kwargs,
        )
    )


def test_happy_path_builds_cards_and_deletions() -> None:
    def chat(prompt: str) -> str:
        return '{"cards": [{"text": "merged", "topics": ["a"], "supersedes": ["m0", "m1", "m2", "m3"]}]}'

    result = _run(_records(), chat)
    assert result["clusters_total"] == 1
    assert result["clusters_done"] == 1
    assert len(result["additions"]) == 1
    assert result["additions"][0]["merged_from_ids"] == ["m0", "m1", "m2", "m3"]
    assert result["deletions"] == ["m0", "m1", "m2", "m3"]
    assert result["errors"] == []


def test_ids_outside_the_cluster_grant_no_delete_authority() -> None:
    def chat(prompt: str) -> str:
        return '{"cards": [{"text": "merged", "supersedes": ["m0", "m1", "someone-elses-memory"]}]}'

    result = _run(_records(), chat)
    assert result["additions"][0]["merged_from_ids"] == ["m0", "m1"]
    assert "someone-elses-memory" not in result["deletions"]


def test_unparseable_reply_yields_no_deletions() -> None:
    def chat(prompt: str) -> str:
        return "I could not do that."

    result = _run(_records(), chat)
    assert result["additions"] == []
    assert result["deletions"] == []
    assert result["errors"][0]["stage"] == "parse"


def test_model_exception_yields_no_deletions() -> None:
    def chat(prompt: str) -> str:
        raise RuntimeError("model down")

    result = _run(_records(), chat)
    assert result["additions"] == []
    assert result["deletions"] == []
    assert result["errors"][0]["stage"] == "rewrite"


def test_card_covering_nothing_is_dropped() -> None:
    def chat(prompt: str) -> str:
        return '{"cards": [{"text": "orphan", "supersedes": []}]}'

    result = _run(_records(), chat)
    assert result["additions"] == []
    assert result["deletions"] == []


def test_async_chat_is_awaited() -> None:
    async def chat(prompt: str) -> str:
        return '{"cards": [{"text": "merged", "supersedes": ["m0"]}]}'

    result = _run(_records(), chat)
    assert result["deletions"] == ["m0"]


def test_playbook_candidates_are_unproven() -> None:
    calls = {"n": 0}

    def chat(prompt: str) -> str:
        calls["n"] += 1
        if "Reusable procedure" in prompt or "REUSABLE PROCEDURE" in prompt:
            return (
                '{"candidates": [{"task_signature": "redeploy", "applies_when": ["after a change"], '
                '"steps": ["upgrade", "watch"], "failure_modes": ["stale tag"], "evidence_ids": ["m0"]}]}'
            )
        return '{"cards": [{"text": "merged", "supersedes": ["m0", "m1", "m2", "m3"]}]}'

    result = _run(_records(), chat, extract_playbooks=True)
    assert calls["n"] == 2
    assert len(result["playbook_candidates"]) == 1
    meta = result["playbook_candidates"][0]
    assert meta["memory_kind"] == PLAYBOOK_CANDIDATE_KIND
    assert meta["success_count"] == 0 and meta["fail_count"] == 0
    assert meta["outcome_source"] == "inferred"


def test_progress_is_reported_per_cluster() -> None:
    seen: list[dict] = []

    def chat(prompt: str) -> str:
        return '{"cards": [{"text": "merged", "supersedes": ["m0", "m1", "m2", "m3"]}]}'

    _run(_records(), chat, progress=seen.append)
    assert seen and seen[-1]["clusters_done"] == seen[-1]["clusters_total"] == 1


def test_broken_progress_sink_does_not_fail_the_pass() -> None:
    def chat(prompt: str) -> str:
        return '{"cards": [{"text": "merged", "supersedes": ["m0", "m1", "m2", "m3"]}]}'

    def boom(_: dict) -> None:
        raise RuntimeError("sink down")

    result = _run(_records(), chat, progress=boom)
    assert len(result["additions"]) == 1


def test_records_below_min_cluster_size_are_left_alone() -> None:
    def chat(prompt: str) -> str:
        raise AssertionError("should never be called")

    result = _run(_records(1), chat)
    assert result["clusters_total"] == 0
    assert result["deletions"] == []


def test_a_slow_cluster_times_out_and_the_pass_continues() -> None:
    """The httpx read timeout is per-read, so a stalled call used to hang the
    whole pass silently. asyncio.wait_for is the total-duration cap."""

    async def slow_chat(prompt: str) -> str:
        await asyncio.sleep(5)
        return '{"cards": []}'

    result = asyncio.run(
        run_synthesis(
            records=_records(),
            chat=slow_chat,
            pass_id="pass1",
            now_iso="2026-12-01T00:00:00+00:00",
            plan_config={"min_cluster_size": 2},
            cluster_timeout_s=0.05,
        )
    )
    assert result["additions"] == []
    assert result["deletions"] == []
    assert result["errors"][0]["stage"] == "timeout"
    assert "no reply within" in result["errors"][0]["error"]


def test_progress_announces_the_cluster_before_the_call() -> None:
    seen: list[dict] = []

    def chat(prompt: str) -> str:
        return '{"cards": [{"text": "m", "supersedes": ["m0", "m1", "m2", "m3"]}]}'

    _run(_records(), chat, progress=seen.append)
    stages = [event.get("stage") for event in seen]
    assert "cluster_start" in stages and "cluster_done" in stages
    start = next(event for event in seen if event.get("stage") == "cluster_start")
    assert start["project"] == "proj"
    assert start["chars"] > 0
