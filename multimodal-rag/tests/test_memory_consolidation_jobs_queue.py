"""Regression: the pending-plans queue must survive a FINISHED plan.

The admin review queue (and the single-job poll) summarised ``deletions`` with
``len()``.  That field is the list of ids a plan would remove while the pass is
running, but ``complete()`` and the persisted proposal on the PVC both replace it
with its LENGTH.  So the first completed plan made ``GET
/api/admin/memory/consolidation/jobs`` raise ``TypeError: object of type int has
no len()``, the page showed "Could not load jobs: HTTP 500", and no plan could be
previewed or applied — the exact bug this file pins.

Pinned here:

  * a job whose ``deletions`` is a list and one whose is a number summarise to
    the same count;
  * the row synthesised from a persisted proposal (the shape that crashed)
    summarises without raising;
  * both list routes return their payload with a persisted plan present, and the
    single-job poll reports the count instead of dying on it.

Run::

    pytest tests/test_memory_consolidation_jobs_queue.py -q
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import multimodal_rag.api_server as api
import multimodal_rag.utils.clients_registry as cr


@pytest.fixture(autouse=True)
def _clean_jobs(monkeypatch, tmp_path):
    """Fresh DATA_PATH and an empty in-process job table per test."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    # Redis off: the in-process table is then the only live source, which keeps
    # the test offline and deterministic.
    monkeypatch.delenv("REDIS_URL", raising=False)
    with api._memory_jobs._lock:
        api._memory_jobs._jobs.clear()
    yield
    with api._memory_jobs._lock:
        api._memory_jobs._jobs.clear()


def _persist_proposal(job_id="job123", *, deletions=7, additions=2, owner="alice", created_at=1.0):
    """Write a proposal the way a finished plan does, and return the payload."""
    directory = api._consolidation_dir()
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": job_id,
        "additions": [{"text": f"card-{index}"} for index in range(additions)],
        "deletions": [f"mem-{index}" for index in range(deletions)],
        "owner": owner,
        "dataset": "mem",
        "model": "test-model",
        "created_at": created_at,
        "stats": {"cards_planned": additions},
    }
    (directory / f"{job_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _as_admin(call):
    """Drive a route handler with the ADMIN identity the middleware would bind."""

    async def _run():
        token = cr.set_current_identity(cr.Identity(kind="admin", name="admin", datasets=frozenset({"*"})))
        try:
            return await call()
        finally:
            cr.reset_current_identity(token)

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# The counter: a list while running, a number once finished
# ---------------------------------------------------------------------------


def test_a_running_job_counts_its_deletion_list() -> None:
    row = api._job_summary({"job_id": "j", "status": "running", "deletions": ["a", "b", "c"], "errors": []})
    assert row["deletions"] == 3
    assert row["errors"] == 0


def test_a_completed_job_counts_its_deletion_number() -> None:
    row = api._job_summary({"job_id": "j", "status": "complete", "deletions": 7, "errors": [{"error": "x"}]})
    assert row["deletions"] == 7
    assert row["errors"] == 1


def test_a_missing_or_garbage_counter_is_zero() -> None:
    row = api._job_summary({"job_id": "j", "deletions": None, "errors": "not-a-list", "additions": "nope"})
    assert row["deletions"] == 0 and row["errors"] == 0 and row["additions"] == 0


# ---------------------------------------------------------------------------
# The row shape that actually crashed: a persisted proposal
# ---------------------------------------------------------------------------


def test_a_persisted_proposal_row_summarises() -> None:
    _persist_proposal()
    rows = api._list_persisted_proposals()
    assert len(rows) == 1
    # The persisted row carries the COUNT, not the ids — this is the int that
    # used to be handed to len().
    assert rows[0]["deletions"] == 7
    summary = api._job_summary(rows[0])
    assert summary["job_id"] == "job123"
    assert summary["deletions"] == 7
    assert summary["additions"] == 2
    assert summary["owner"] == "alice"


# ---------------------------------------------------------------------------
# The routes the page calls
# ---------------------------------------------------------------------------


def test_the_admin_queue_lists_a_persisted_plan() -> None:
    _persist_proposal()
    payload = _as_admin(api.api_admin_memory_consolidation_jobs)
    assert [job["job_id"] for job in payload["jobs"]] == ["job123"]
    assert payload["jobs"][0]["deletions"] == 7
    assert payload["unreadable"] == 0


def test_the_owner_queue_lists_a_persisted_plan() -> None:
    _persist_proposal(owner="alice")
    payload = _as_admin(api.api_memory_consolidation_jobs)
    assert [job["job_id"] for job in payload["jobs"]] == ["job123"]
    assert payload["jobs"][0]["deletions"] == 7
    assert payload["unreadable"] == 0


def test_one_unreadable_row_does_not_hide_the_others(monkeypatch) -> None:
    """A malformed row is skipped AND counted, never a 500 for the whole queue."""
    _persist_proposal("good", deletions=3, created_at=1.0)
    _persist_proposal("bad", deletions=4, created_at=2.0)
    real = api._job_summary

    def _picky(job):
        if job.get("job_id") == "bad":
            raise ValueError("this row cannot be read")
        return real(job)

    monkeypatch.setattr(api, "_job_summary", _picky)
    payload = _as_admin(api.api_admin_memory_consolidation_jobs)
    assert [job["job_id"] for job in payload["jobs"]] == ["good"]
    assert payload["unreadable"] == 1


def test_the_single_job_poll_reports_the_count() -> None:
    job_id = api._memory_jobs.create("mem", 0, owner="alice")
    api._memory_jobs.update(job_id, status="complete", additions=3, deletions=9)
    payload = _as_admin(lambda: api.api_memory_job(job_id))
    assert payload["deletions"] == 9
    assert payload["additions"] == 3
