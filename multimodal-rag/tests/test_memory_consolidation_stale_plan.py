"""A plan that has ALREADY been applied must not be applied again.

Why this exists: the review queue lists proposals from the PVC.  A plan applied
before the ``applied_at`` marker existed has no marker, so it comes back as
"complete" and offers Apply again — and the page still says "888 sources to
delete" over ids an earlier apply already removed.  Clicking Apply then embeds
all 303 cards only to have every one rejected as a near-duplicate.

Pinned here:

  * the apply route detects "cards from this pass are in the store AND none of
    the plan sources still exist", closes the plan out (stamps applied_at) and
    writes nothing;
  * a plan whose sources still exist applies normally;
  * the apply report counts the ids that ACTUALLY existed, not the ids
    submitted (delete_documents returns the submitted count);
  * the preview says how many of the plan sources still exist.

Run::

    pytest tests/test_memory_consolidation_stale_plan.py -q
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
from multimodal_rag import memory_synthesis


@pytest.fixture(autouse=True)
def _clean_jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    monkeypatch.delenv("REDIS_URL", raising=False)
    with api._memory_jobs._lock:
        api._memory_jobs._jobs.clear()
    yield
    with api._memory_jobs._lock:
        api._memory_jobs._jobs.clear()


def _as_admin(call):
    async def _run():
        token = cr.set_current_identity(cr.Identity(kind="admin", name="admin", datasets=frozenset({"*"})))
        try:
            return await call()
        finally:
            cr.reset_current_identity(token)

    return asyncio.run(_run())


def _card(ids, *, pass_id="p1", text="merged card text"):
    """A card in the shape a real proposal carries (flat, built by the planner)."""
    return memory_synthesis.build_merged_record(
        text=text,
        project="p",
        merged_from_ids=list(ids),
        memory_ts="2026-12-01T00:00:00+00:00",
        pass_id=pass_id,
    )


def _persist(job_id="job1", *, additions, deletions, pass_id="p1", dataset="mem", owner="alice"):
    directory = api._consolidation_dir()
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": job_id,
        "additions": additions,
        "deletions": deletions,
        "pass_id": pass_id,
        "dataset": dataset,
        "owner": owner,
        "model": "test-model",
        "created_at": 1.0,
        "stats": {"cards_planned": len(additions)},
    }
    (directory / f"{job_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _stored_proposal(job_id="job1"):
    return json.loads((api._consolidation_dir() / f"{job_id}.json").read_text(encoding="utf-8"))


class _DM:
    """A DatasetManager double: a fixed record set plus write recording."""

    def __init__(self, records, *, present=(), report_deleted=None):
        self.records = list(records)
        self.present = set(present)
        self.report_deleted = report_deleted
        self.added: list = []
        self.deleted: list = []

    def stream_all_documents(self, dataset, emit):
        for record in self.records:
            emit({"id": record["memory_id"], "payload": dict(record)})

    def add_documents(self, dataset, documents):
        self.added.append(list(documents))
        return ["stored-1"]

    def delete_documents(self, dataset, doc_ids):
        self.deleted.extend(doc_ids)
        return len(doc_ids)

    def delete_documents_report(self, dataset, doc_ids):
        existed = list(self.report_deleted if self.report_deleted is not None else doc_ids)
        self.deleted.extend(existed)
        return {
            "requested": list(doc_ids),
            "deleted": existed,
            "not_found": [doc_id for doc_id in doc_ids if doc_id not in set(existed)],
            "exact": True,
        }

    def existing_document_ids(self, dataset, doc_ids):
        return [doc_id for doc_id in doc_ids if doc_id in self.present]


def _stub_manager(monkeypatch, dm):
    async def _fake_manager():
        return dm

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)


# ---------------------------------------------------------------------------
# The detection itself
# ---------------------------------------------------------------------------


def test_already_applied_when_the_pass_cards_exist_and_sources_are_gone():
    records = [{"memory_id": "card1", "pass_id": "p1"}]
    evidence = api._already_applied_state(records, {"pass_id": "p1"}, ["m1", "m2"], 1)
    assert evidence == {"pass_id": "p1", "cards_present": 1, "sources_present": 0}


def test_not_already_applied_while_a_source_still_exists():
    records = [{"memory_id": "card1", "pass_id": "p1"}, {"memory_id": "m2", "pass_id": ""}]
    assert api._already_applied_state(records, {"pass_id": "p1"}, ["m1", "m2"], 1) is None


def test_not_already_applied_without_a_pass_id():
    records = [{"memory_id": "card1", "pass_id": "p1"}]
    assert api._already_applied_state(records, {}, ["m1"], 1) is None


def test_a_partial_apply_is_not_treated_as_done():
    """Fewer cards than the plan means the missing ones must still be written."""
    records = [{"memory_id": "card1", "pass_id": "p1"}]
    assert api._already_applied_state(records, {"pass_id": "p1"}, ["m1"], 2) is None


# ---------------------------------------------------------------------------
# The route: applying it writes nothing and closes the plan out
# ---------------------------------------------------------------------------


def test_applying_an_already_applied_plan_writes_nothing(monkeypatch):
    _persist(additions=[_card(["m1", "m2"])], deletions=["m1", "m2"])
    dm = _DM([{"memory_id": "card1", "pass_id": "p1"}])
    _stub_manager(monkeypatch, dm)

    result = _as_admin(lambda: api.api_memory_consolidation_apply({"job_id": "job1"}))

    assert result["already_applied"] is True
    assert result["cards_present"] == 1 and result["sources_total"] == 2
    assert result["added_ids"] == [] and result["deleted"] == 0
    assert dm.added == [] and dm.deleted == []
    # The plan is closed out durably, so the queue stops offering it.
    assert _stored_proposal()["applied_at"]


def test_a_live_plan_still_applies_and_counts_real_deletions(monkeypatch):
    _persist(additions=[_card(["m1", "m2"])], deletions=["m1", "m2"])
    # Both sources still exist, so this plan is NOT stale.
    dm = _DM([{"memory_id": "m1"}, {"memory_id": "m2"}])
    _stub_manager(monkeypatch, dm)

    result = _as_admin(lambda: api.api_memory_consolidation_apply({"job_id": "job1"}))

    assert not result.get("already_applied")
    assert result["added_ids"] == ["stored-1"]
    assert result["deleted"] == 2
    assert dm.deleted == ["m1", "m2"]


# ---------------------------------------------------------------------------
# Honest deletion counts in the engine
# ---------------------------------------------------------------------------


def test_apply_reports_only_deletions_that_existed():
    dm = _DM([], report_deleted=[])  # nothing left to delete
    result = memory_synthesis.apply_synthesis(
        dm,
        "mem",
        additions=[_card(["m1", "m2"])],
        deletions=["m1", "m2"],
        dry_run=False,
    )
    assert result["added_ids"] == ["stored-1"]
    assert result["deleted"] == 0
    assert result["not_found"] == ["m1", "m2"]


def test_apply_falls_back_to_the_submitted_count_for_an_older_manager():
    class _OldDM:
        """A manager (or double) with no existence probe."""

        def __init__(self):
            self.deleted = []

        def add_documents(self, dataset, documents):
            return ["stored-1"]

        def delete_documents(self, dataset, doc_ids):
            self.deleted.extend(doc_ids)
            return len(doc_ids)

    dm = _OldDM()
    result = memory_synthesis.apply_synthesis(
        dm,
        "mem",
        additions=[_card(["m1"])],
        deletions=["m1"],
        dry_run=False,
    )
    assert result["deleted"] == 1


# ---------------------------------------------------------------------------
# The preview tells the admin before they click
# ---------------------------------------------------------------------------


def test_preview_reports_how_many_sources_still_exist(monkeypatch):
    _persist(additions=[_card(["m1", "m2"])], deletions=["m1", "m2"])
    dm = _DM([], present=set())
    _stub_manager(monkeypatch, dm)

    payload = _as_admin(lambda: api.api_memory_job_preview("job1", limit=1, chars=400))

    assert payload["sources_total"] == 2
    assert payload["sources_present"] == 0
    assert payload["cards"] == 1


def test_preview_reports_sources_present_when_they_are(monkeypatch):
    _persist(additions=[_card(["m1", "m2"])], deletions=["m1", "m2"])
    dm = _DM([], present={"m1"})
    _stub_manager(monkeypatch, dm)

    payload = _as_admin(lambda: api.api_memory_job_preview("job1", limit=1, chars=400))

    assert payload["sources_present"] == 1
