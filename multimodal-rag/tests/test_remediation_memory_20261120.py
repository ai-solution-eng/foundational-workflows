"""Regression tests for the 2026-11-20 memory-zone remediation wave.

Covers the five findings assigned to the fix-memory zone:

* P0-1 -- consolidation archived on a VACUOUS ``access_count == 0`` gate
  (no code path ever writes an access counter, so the condition held for
  every record and a single consolidate call irreversibly deleted durable
  decisions).  An archive decision now REQUIRES a present, readable access
  counter; an uncounted record is report-only, and a store without any
  counter mechanism is report-only as a whole.
* P1-3 -- the contradiction scan was O(n^2) with an UNcached lexical cosine
  (every pair re-tokenized both full bodies) and re-compiled the polarity
  regexes per marker per text per pair.  Per-record features are now built
  once, and the pair scan is skippable entirely.
* P1-5 -- a reaped STM session was locked out forever: the minted name is a
  pure function of session_id, the dataset was never deleted, so re-renting
  hit FileExistsError for good.  The already-written dataset_deletable gate
  is now wired into the reaper as a Phase 2 dataset reclaim, gated on
  provable expiry AND a provably empty collection.
* P2-11 -- merge_counts took max() per counter independently, fabricating a
  (success, fail) pair no run ever produced.
* P2-18 -- the reaper was a fourth delete door that skipped all three
  bookkeeping steps the operator doors run.

Offline: no cluster, no models, no network.

Run::

    timeout 180 .venv/bin/python -m pytest -q tests/test_remediation_memory_20261120.py -p no:cacheprovider
"""

import os
import sys
from datetime import UTC, datetime

import pytest

# STM_SRC_OVERRIDE mirrors the security suites' mutation-testing hook: a
# throwaway copy of the package can be put first on sys.path (used here to
# prove these tests FAIL against the pre-fix modules) without touching the
# real source tree.  Unset in every normal run.
sys.path.insert(
    0,
    os.environ.get("STM_SRC_OVERRIDE") or os.path.join(os.path.dirname(__file__), "..", "src"),
)

from multimodal_rag import memory_consolidation as mc
from multimodal_rag import playbook
from multimodal_rag import stm_lifetime as sl
from multimodal_rag.stm_reaper import reap_dataset

NOW = 2_000_000_000
H = 3600
DAY = 86400.0
_CONSOLIDATION_NOW = datetime(2026, 11, 10, tzinfo=UTC).timestamp()


def _iso(days_ago: float) -> str:
    return datetime.fromtimestamp(_CONSOLIDATION_NOW - days_ago * DAY, UTC).isoformat()


def _rec(
    memory_id,
    kind="note",
    text="a durable note about the deployment",
    *,
    days_ago=0.0,
    access_count=None,
    **extra,
):
    record = {
        "memory_id": memory_id,
        "kind": kind,
        "text": text,
        "memory_ts": _iso(days_ago),
    }
    if access_count is not None:
        record["access_count"] = access_count
    record.update(extra)
    return record


def _plan(records, **config):
    return mc.plan_consolidation(records, now=_CONSOLIDATION_NOW, config=config or None)


def _ids(rows):
    return [row["memory_id"] for row in rows]


# ===========================================================================
# P0-1 -- the archive gate requires access evidence
# ===========================================================================


def test_p0_1_record_without_any_access_counter_is_never_archived():
    """THE P0-1 regression: an old, uncounted note must be REPORT-ONLY.

    Before the fix this record was archived: no code path writes an access
    counter, so ``access_count == 0`` was vacuously true for every record
    and the archive decision collapsed to age + kind.
    """
    plan = _plan([_rec("old", days_ago=365)])
    assert plan["archive"] == [], "an uncounted record must never be archived"
    assert _ids(plan["decay"]) == ["old"]
    row = plan["decay"][0]
    assert row["action"] == "score"
    assert row["counter_present"] is False
    assert row["archive_blocked"] == "no-access-counter"


def test_p0_1_explicit_zero_counter_still_archives():
    """The gate must stay SATISFIABLE: a record the store actually counted
    (explicit 0) and that is old and unprotected still archives."""
    plan = _plan([_rec("old", days_ago=365, access_count=0)])
    assert _ids(plan["archive"]) == ["old"]
    assert plan["archive"][0]["counter_present"] is True


def test_p0_1_store_without_any_counter_is_report_only():
    """No record in the batch carries a counter => the store has no
    access-counter mechanism at all => the pass is report-only."""
    plan = _plan([_rec("a", days_ago=400), _rec("b", days_ago=400)])
    stats = plan["stats"]
    assert plan["archive"] == []
    assert stats["archive_report_only"] is True
    assert stats["access_counted"] == 0
    assert stats["archive_suppressed_no_counter"] == 2


def test_p0_1_counterless_record_is_protected_even_in_a_counted_store():
    """A store where SOME records carry counters still must not archive a
    record whose own access state is unknown."""
    plan = _plan(
        [
            _rec("counted", days_ago=400, access_count=0),
            _rec("uncounted", days_ago=400),
        ]
    )
    assert _ids(plan["archive"]) == ["counted"]
    assert "uncounted" not in _ids(plan["archive"])
    stats = plan["stats"]
    assert stats["archive_report_only"] is False, "the mechanism exists"
    assert stats["access_counted"] == 1
    blocked = [row for row in plan["decay"] if row.get("archive_blocked")]
    assert [row["memory_id"] for row in blocked] == ["uncounted"]


@pytest.mark.parametrize("key", ["access_count", "hits", "recall_count"])
def test_p0_1_all_counter_keys_count_as_evidence(key):
    plan = _plan([_rec("old", days_ago=365, **{key: 0})])
    assert _ids(plan["archive"]) == ["old"]


def test_p0_1_accessed_record_is_still_scored_not_archived():
    plan = _plan([_rec("used", days_ago=365, access_count=3)])
    assert plan["archive"] == []
    assert plan["decay"][0]["action"] == "score"


def test_p0_1_garbage_counter_value_is_not_evidence():
    """A counter key holding an unreadable value proves nothing: the record
    is uncounted, never archived."""
    plan = _plan([_rec("old", days_ago=365, access_count="not-a-number")])
    assert plan["archive"] == []
    assert plan["decay"][0]["counter_present"] is False


def test_p0_1_raw_payload_metadata_is_honoured():
    """The raw Qdrant shape (nested metadata) is evidence-aware too."""
    payload = {
        "memory_id": "raw",
        "page_content": "an old note stored as a qdrant payload",
        "metadata": {"memory_kind": "note", "memory_ts": _iso(365), "access_count": 0},
    }
    plan = _plan([payload])
    assert _ids(plan["archive"]) == ["raw"]
    payload_no_counter = {
        "memory_id": "raw2",
        "page_content": "an old note stored as a qdrant payload",
        "metadata": {"memory_kind": "note", "memory_ts": _iso(365)},
    }
    plan2 = _plan([payload_no_counter])
    assert plan2["archive"] == []


class _PlanDM:
    def __init__(self, fail_delete: bool = False, touched: int | None = None) -> None:
        self.deleted: list[list[str]] = []
        self.patches: list[tuple[list[str], dict]] = []
        self.fail_delete = fail_delete
        self.touched = touched

    def delete_documents(self, dataset: str, ids: list[str]) -> int:
        if self.fail_delete:
            raise RuntimeError("storage down")
        self.deleted.append(list(ids))
        return len(ids)

    def update_memory_payload(self, dataset: str, ids: list[str], patch: dict) -> int:
        self.patches.append((list(ids), dict(patch)))
        return len(ids) if self.touched is None else self.touched


def test_p0_1_apply_plan_refuses_an_archive_row_marked_counter_absent():
    """Defence in depth: the executor honours the evidence marker too."""
    plan = {
        "archive": [{"memory_id": "m1", "kind": "note", "counter_present": False}],
        "decay": [],
        "contradictions": [],
        "stats": {"floor": 0.15},
    }
    dm = _PlanDM()
    result = mc.apply_plan(dm, "mem", plan, dry_run=True)
    assert result["would_archive"] == []
    assert result["skipped_no_access_counter"] == ["m1"]
    dm = _PlanDM()
    result = mc.apply_plan(dm, "mem", plan, dry_run=False)
    assert dm.deleted == []
    assert result["archived"] == 0
    assert result["skipped_no_access_counter"] == ["m1"]


def test_p0_1_apply_plan_rows_without_the_marker_still_apply():
    """Back-compat: a plan produced before the marker existed is unaffected."""
    plan = {
        "archive": [{"memory_id": "m2", "kind": "note"}],
        "decay": [],
        "contradictions": [],
        "stats": {"floor": 0.15},
    }
    dm = _PlanDM()
    result = mc.apply_plan(dm, "mem", plan, dry_run=False)
    assert dm.deleted == [["m2"]]
    assert result["archived"] == 1
    assert result["skipped_no_access_counter"] == []


# ===========================================================================
# P1-3 -- the contradiction scan: cached features, skippable, same results
# ===========================================================================


def test_p1_3_tokens_are_built_once_per_record_not_once_per_pair(monkeypatch):
    """THE P1-3 regression: at n records the old shape tokenized 2 x C(n,2)
    full bodies (n=500 => ~249k tokenizations).  The cached features make it
    exactly n."""
    calls = {"n": 0}
    real_tokens = mc._tokens

    def counting(text):
        calls["n"] += 1
        return real_tokens(text)

    monkeypatch.setattr(mc, "_tokens", counting)
    records = [
        _rec(f"m{i}", text=f"note {i} about caching tokens and deploy configs", days_ago=400)
        for i in range(40)
    ]
    _plan(records)
    assert calls["n"] == 40, f"expected 40 tokenizations (one per record), got {calls['n']}"


def test_p1_3_include_contradictions_false_skips_the_pair_scan(monkeypatch):
    """A caller that does not want contradictions must not pay O(n^2) at all.

    This is the switch the consolidate_memories tool flips for dry runs.
    """
    calls = {"n": 0}
    real_tokens = mc._tokens

    def counting(text):
        calls["n"] += 1
        return real_tokens(text)

    monkeypatch.setattr(mc, "_tokens", counting)
    records = [
        _rec("a", text="always enable the cache for the api endpoint in production at startup", days_ago=400),
        _rec("b", text="never enable the cache for the api endpoint in production at startup", days_ago=400),
    ]
    plan = mc.plan_consolidation(records, now=_CONSOLIDATION_NOW, include_contradictions=False)
    assert plan["contradictions"] == []
    assert plan["stats"]["contradictions"] == 0
    assert plan["stats"]["contradictions_skipped"] == "not requested by the caller"
    assert calls["n"] == 0, "the pair scan must not tokenize anything"


def test_p1_3_cached_scan_finds_the_same_contradictions():
    """The cache must not change results: the reported similarity equals the
    uncached reference computation."""
    left = _rec("a", text="always enable the cache for the api endpoint in production at startup", days_ago=400)
    right = _rec("b", text="never enable the cache for the api endpoint in production at startup", days_ago=400)
    plan = _plan([left, right])
    assert len(plan["contradictions"]) == 1
    contradiction = plan["contradictions"][0]
    assert {contradiction["memory_id_a"], contradiction["memory_id_b"]} == {"a", "b"}
    assert contradiction["similarity"] == round(mc._lexical_cosine(left["text"], right["text"]), 4)
    assert set(contradiction["polarity"]) == {"always", "never"}


def test_p1_3_marker_regexes_are_precompiled_once():
    """_markers must produce the same markers as the POLARITY_PAIRS table."""
    text = "Always ENABLE x, never deny y; keep z, remove w. Use a, avoid b."
    assert mc._markers(text) == {"always", "enable", "deny", "never", "keep", "remove", "use", "avoid"}
    assert mc._markers("nothing relevant here") == set()


# ===========================================================================
# P2-11 -- merge_counts never fabricates a counter pair
# ===========================================================================


def test_p2_11_incomparable_histories_are_not_fabricated():
    """THE P2-11 regression: old 5/0 + new 0/3 must NOT become 5/3 -- no run
    ever produced that pair."""
    merged = playbook.merge_counts(
        {"success_count": 5, "fail_count": 0},
        {"success_count": 0, "fail_count": 3},
    )
    assert merged["success_count"] == 5
    assert merged["fail_count"] == 0, "the fabricated 5/3 pair is forbidden"


def test_p2_11_comparable_histories_still_merge_monotonically():
    """Every legitimate history is unchanged from the old max() behaviour."""
    cases = [
    # (old, new, expected) -- a re-emission is 0/0, a stale snapshot, or equal
        ({"success_count": 5, "fail_count": 3}, {}, (5, 3)),
        ({"success_count": 5, "fail_count": 3}, {"success_count": 0, "fail_count": 0}, (5, 3)),
        ({"success_count": 5, "fail_count": 3}, {"success_count": 2, "fail_count": 1}, (5, 3)),
        ({"success_count": 2, "fail_count": 1}, {"success_count": 5, "fail_count": 3}, (5, 3)),
        ({}, {"success_count": 5, "fail_count": 3}, (5, 3)),
        ({}, {}, (0, 0)),
    ]
    for old, new, expected in cases:
        merged = playbook.merge_counts(old, new)
        assert (merged["success_count"], merged["fail_count"]) == expected, (old, new)


def test_p2_11_merge_is_still_idempotent():
    """Re-applying the inheritance (a retried write) cannot inflate it."""
    old = {"success_count": 5, "fail_count": 0}
    merged = playbook.merge_counts(old, {"success_count": 0, "fail_count": 3})
    assert playbook.merge_counts(merged, merged) == merged
    assert playbook.merge_counts(old, merged) == merged
    again = playbook.merge_counts(old, {"success_count": 0, "fail_count": 3})
    assert again == merged, "the same inputs must always produce the same patch"


def test_p2_11_incomparable_tie_prefers_the_stored_record():
    """Equal-total incomparable histories: the stored counters are the
    authoritative history in supersession."""
    merged = playbook.merge_counts(
        {"success_count": 3, "fail_count": 5},
        {"success_count": 5, "fail_count": 3},
    )
    assert (merged["success_count"], merged["fail_count"]) == (3, 5)


def test_p2_11_last_validated_and_note_are_unchanged():
    merged = playbook.merge_counts(
        {"last_validated": "2026-01-01T00:00:00+00:00", "last_note": "old"},
        {"last_validated": "2026-06-01T00:00:00+00:00"},
    )
    assert merged["last_validated"] == "2026-06-01T00:00:00+00:00"
    assert merged["last_note"] == "old"


# ===========================================================================
# P2-18 -- the reaper runs the three bookkeeping steps the doors run
# ===========================================================================


def _stm_meta(name="ds", *, lifetime=6 * H, kind="short_term", created="2000-01-01T00:00:00"):
    meta = {"name": name}
    if lifetime is not None:
        meta["lifetime"] = lifetime
    if kind is not None:
        meta["kind"] = kind
    if created is not None:
        meta["created"] = created
    return meta


def _pt(expires_at, pid, text="some text", **extra):
    meta = {"expires_at": expires_at, "created_at": NOW - 10, "lifetime": 5}
    meta.update(extra)
    return (pid, {"page_content": text, "metadata": meta})


class _Count:
    def __init__(self, n: int) -> None:
        self.count = n


class _FakeCollection:
    """In-memory stand-in for one Qdrant collection (scroll/delete/count)."""

    def __init__(self, points=(), events=None) -> None:
        self.points = list(points)
        self.deleted: list[list] = []
        # Shared event stream: the delete lands here, the bookkeeping calls
        # land on the dm stub, so ordering across the two is assertable.
        self.events: list[tuple] = events if events is not None else []

    def scroll(self, coll, limit=10, offset=None, scroll_filter=None, with_payload=True, with_vectors=False):
        now = None
        for cond in getattr(scroll_filter, "must", []) or []:
            rng = getattr(cond, "range", None)
            if rng is not None and getattr(rng, "lt", None) is not None:
                now = rng.lt
        selected = []
        for pid, payload in self.points:
            raw = (payload.get("metadata") or {}).get("expires_at")
            if now is None:
                selected.append((pid, payload))
                continue
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            if raw < now:
                selected.append((pid, payload))
        start = 0
        if offset is not None:
            try:
                start = int(offset)
            except (TypeError, ValueError):
                start = 0
        window = selected[start : start + limit]
        nxt = start + limit if start + limit < len(selected) else None
        return ([_Point(pid, payload) for pid, payload in window], nxt)

    def delete(self, collection_name=None, points_selector=None, wait=True):
        ids = list(points_selector.points)
        self.events.append(("delete", [str(i) for i in ids]))
        keep = [p for p in self.points if str(p[0]) not in {str(i) for i in ids}]
        self.points = keep
        self.deleted.append(ids)

    def count(self, collection_name=None, exact=True):
        return _Count(len(self.points))


class _Point:
    def __init__(self, pid, payload) -> None:
        self.id = pid
        self.payload = payload


class _VectorStub:
    def __init__(self, coll) -> None:
        self._client = coll
        self.collection_name = "coll-ds"


class _RagStub:
    def __init__(self, coll) -> None:
        self.vector_store = _VectorStub(coll)


class _DmStub:
    """DatasetManager double recording every bookkeeping call."""

    def __init__(self, metas, colls, *, events=None) -> None:
        self._metas = dict(metas)
        self._rag = {n: _RagStub(c) for n, c in colls.items()}
        self.events: list[tuple] = events if events is not None else []
        self.deleted_datasets: list[str] = []

    def _read_meta(self, name):
        meta = self._metas.get(name)
        return dict(meta) if meta else None

    def has_password(self, name):
        return bool((self._metas.get(name) or {}).get("password_hash"))

    def list_datasets(self):
        return [{"name": n} for n in self._metas]

    def _get_rag(self, name, check_embedder=True):
        return self._rag[name]

    def _forget_bm25_texts(self, dataset_name, texts):
        self.events.append(("bm25", dataset_name, list(texts)))

    def _decrement_count(self, name, n, file_type=None):
        self.events.append(("count", name, n))

    def delete_dataset(self, name):
        self.events.append(("dataset-delete", name))
        self.deleted_datasets.append(name)


def test_p2_18_reaper_runs_bm25_count_and_sidecar_bookkeeping(monkeypatch):
    """THE P2-18 regression: a reaped batch must run the same three
    bookkeeping steps the operator delete doors run, after the delete lands."""
    import multimodal_rag.late_interaction as late_lane

    events: list[tuple] = []
    coll = _FakeCollection([_pt(NOW - 100, "p1"), _pt(NOW - 50, "p2")], events=events)
    # created in the recent past => the dataset itself is NOT expired, so
    # Phase 2 stays out of this test (it is covered separately below)
    dm = _DmStub({"ds": _stm_meta(created=_aware_iso(NOW - 60))}, {"ds": coll}, events=events)
    sidecar_calls: list[tuple] = []
    monkeypatch.setattr(
        late_lane, "delete_late_sidecar_points",
        lambda client, main_coll, ids: sidecar_calls.append((main_coll, list(ids)))
    )

    result = reap_dataset(dm, "ds", NOW)

    assert result.reaped == 2
    assert len(coll.deleted) == 1
    assert [e[0] for e in events] == ["delete", "bm25", "count"], (
        f"bookkeeping must follow the successful delete, got {events}"
    )
    kind, dataset, texts = events[1]
    assert kind == "bm25" and dataset == "ds"
    assert texts == ["some text", "some text"], "the scroll payloads are the BM25 input"
    kind, dataset, n = events[2]
    assert kind == "count" and dataset == "ds" and n == 2
    assert len(sidecar_calls) == 1
    side_coll, side_ids = sidecar_calls[0]
    assert side_coll == "coll-ds"
    assert side_ids == ["p1", "p2"], "the sidecar mirror gets the deleted ids"


def test_p2_18_failed_delete_skips_the_post_delete_bookkeeping():
    """Points that SURVIVE a failed delete must not be decremented anywhere:
    that would be exactly the P1-10 drift, self-inflicted."""

    class _FlakyColl(_FakeCollection):
        def delete(self, collection_name=None, points_selector=None, wait=True):
            self.events.append(("delete", [str(i) for i in points_selector.points]))
            raise RuntimeError("transport timeout")

    events: list[tuple] = []
    coll = _FlakyColl([_pt(NOW - 100, "p1")], events=events)
    dm = _DmStub({"ds": _stm_meta(created=_aware_iso(NOW - 60))}, {"ds": coll}, events=events)
    result = reap_dataset(dm, "ds", NOW)
    assert result.delete_failures == 1
    assert [e[0] for e in events] == ["delete"], "no bookkeeping on a failed delete"
    assert dm.deleted_datasets == []


def test_p2_18_dry_run_does_no_bookkeeping():
    coll = _FakeCollection([_pt(NOW - 100, "p1")])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, dry_run=True)
    assert result.reaped == 1
    assert coll.deleted == []
    assert dm.events == []


def test_p2_18_bookkeeping_failure_is_soft():
    """A bookkeeping failure is a note, never a sweep failure."""

    class _BadCountDm(_DmStub):
        def _decrement_count(self, name, n, file_type=None):
            raise RuntimeError("meta write failed")

    coll = _FakeCollection([_pt(NOW - 100, "p1"), _pt(NOW - 50, "p2")])
    dm = _BadCountDm({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW)
    assert result.reaped == 2, "the sweep itself must succeed"
    assert result.errors == []
    assert any("document_count decrement failed" in n for n in result.notes)


def test_p2_18_manager_without_the_helpers_is_reported_not_fatal():
    """A dm-like object without the bookkeeping surface keeps sweeping."""

    class _BareDm(_DmStub):
        _forget_bm25_texts = None  # type: ignore[assignment]
        _decrement_count = None  # type: ignore[assignment]

    coll = _FakeCollection([_pt(NOW - 100, "p1")])
    dm = _BareDm({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW)
    assert result.reaped == 1
    assert result.errors == []


# ===========================================================================
# P1-5 -- dataset_expired (pure gate) and the Phase 2 reaper reclaim
# ===========================================================================


def _aware_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat()


def test_p1_5_dataset_expired_requires_a_set_lifetime():
    assert sl.dataset_expired({"kind": "short_term", "created": "2000-01-01T00:00:00"}, NOW) is False
    assert sl.dataset_expired({"kind": "short_term", "lifetime": None, "created": "2000-01-01T00:00:00"}, NOW) is False
    assert sl.dataset_expired({"kind": "short_term", "lifetime": "bogus", "created": "2000-01-01T00:00:00"}, NOW) is False


def test_p1_5_dataset_expired_requires_a_created_stamp():
    assert sl.dataset_expired({"kind": "short_term", "lifetime": H}, NOW) is False
    assert sl.dataset_expired({"kind": "short_term", "lifetime": H, "created": ""}, NOW) is False
    assert sl.dataset_expired({"kind": "short_term", "lifetime": H, "created": "junk"}, NOW) is False
    assert sl.dataset_expired({"kind": "short_term", "lifetime": H, "created": 12345}, NOW) is False
    assert sl.dataset_expired(None, NOW) is False
    assert sl.dataset_expired(42, NOW) is False


def test_p1_5_dataset_expired_boundary_is_strict():
    """created + lifetime == now is NOT expired (same boundary as points)."""
    created = _aware_iso(NOW - H)
    assert sl.dataset_expired({"kind": "short_term", "lifetime": H, "created": created}, NOW) is False
    assert sl.dataset_expired({"kind": "short_term", "lifetime": H, "created": created}, NOW + 1) is True


def test_p1_5_dataset_expired_true_case():
    created = _aware_iso(NOW - 7 * H)
    assert sl.dataset_expired({"kind": "short_term", "lifetime": H, "created": created}, NOW) is True


def test_p1_5_expired_empty_short_term_dataset_is_reclaimed():
    """THE P1-5 regression: after the points are gone, an expired short_term
    dataset is deleted so the session can re-rent under its minted name."""
    coll = _FakeCollection([_pt(NOW - 10, "p1")])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})

    # Phase-2 deletion is OPT-IN (audit 2026-12-21 H1): these gate tests pass
    # the opt-in explicitly; the default-off contract is pinned in
    # tests/test_audit_2026_12_21_perf_storage.py.
    result = reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)

    assert result.selected is True
    assert result.reaped == 1
    assert coll.count(collection_name="coll-ds").count == 0
    assert result.dataset_delete == "deleted"
    assert dm.deleted_datasets == ["ds"], "the lockout is healed: the name is free"


def test_p1_5_empty_expired_dataset_is_reclaimed_even_without_new_points():
    """The lockout scenario proper: points were reaped by an earlier tick;
    this sweep finds nothing to reap but must still reclaim the dataset."""
    coll = _FakeCollection([])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)
    assert result.scanned == 0
    assert result.dataset_delete == "deleted"
    assert dm.deleted_datasets == ["ds"]


def test_p1_5_non_expired_dataset_is_never_deleted():
    """The never-delete-a-dataset invariant for NON-expired datasets."""
    coll = _FakeCollection([_pt(NOW - 10, "p1")])
    dm = _DmStub({"ds": _stm_meta(created=_aware_iso(NOW - 60))}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)
    assert result.reaped == 1
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []


def test_p1_5_expired_but_non_empty_dataset_is_kept():
    """A live point (created near the window's end can outlive the dataset's
    nominal expiry) keeps the dataset until it is provably empty."""
    coll = _FakeCollection([_pt(NOW - 10, "gone"), _pt(NOW + 10**6, "alive")])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)
    assert result.reaped == 1
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []


def test_p1_5_normal_dataset_with_a_lifetime_is_never_deleted():
    """dataset_deletable still requires kind == "short_term": a normal
    dataset with a lifetime is swept for points but never deleted."""
    coll = _FakeCollection([_pt(NOW - 10, "p1")])
    dm = _DmStub({"ds": _stm_meta(kind=None)}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)
    assert result.reaped == 1
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []


def test_p1_5_unprovable_emptiness_keeps_the_dataset():
    """No count capability / failing count probe => fail-closed."""

    class _NoCountColl(_FakeCollection):
        count = None  # type: ignore[assignment]

    coll = _NoCountColl([_pt(NOW - 10, "p1")])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)
    assert result.reaped == 1
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []
    assert any("fail-closed" in n for n in result.notes)


def test_p1_5_count_probe_failure_keeps_the_dataset():

    class _BrokenCountColl(_FakeCollection):
        def count(self, collection_name=None, exact=True):
            raise RuntimeError("count probe failed")

    coll = _BrokenCountColl([_pt(NOW - 10, "p1")])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []


def test_p1_5_truncated_sweep_defers_the_reclaim():
    coll = _FakeCollection([_pt(NOW - 10, f"p{i}") for i in range(5)])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, batch_size=1, max_batches=2, delete_expired_datasets=True)
    assert result.truncated is True
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []


def test_p1_5_failed_delete_defers_the_reclaim():

    class _FlakyColl(_FakeCollection):
        def delete(self, collection_name=None, points_selector=None, wait=True):
            raise RuntimeError("transport timeout")

    coll = _FlakyColl([_pt(NOW - 10, "p1")])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)
    assert result.delete_failures == 1
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []


def test_p1_5_dry_run_reports_would_delete_and_deletes_nothing():
    """A dry run proves the SELECTION: for an already-empty expired dataset
    it reports "would-delete" without deleting anything."""
    coll = _FakeCollection([])  # points were reaped by an earlier tick
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, dry_run=True, delete_expired_datasets=True)
    assert result.dataset_delete == "would-delete"
    assert dm.deleted_datasets == []
    assert any("WOULD be deleted" in n for n in result.notes)


def test_p1_5_dry_run_with_live_points_reports_nothing():
    """In a dry run nothing is deleted, so a dataset still holding points is
    still non-empty and the reclaim must stay silent (the empty proof is
    against the CURRENT state, dry run or not)."""
    coll = _FakeCollection([_pt(NOW - 10, "p1")])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    result = reap_dataset(dm, "ds", NOW, dry_run=True, delete_expired_datasets=True)
    assert result.reaped == 1
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []


def test_p1_5_manager_without_delete_dataset_keeps_the_dataset():
    coll = _FakeCollection([_pt(NOW - 10, "p1")])
    dm = _DmStub({"ds": _stm_meta()}, {"ds": coll})
    dm.delete_dataset = None  # type: ignore[method-assign]  # the door is absent
    result = reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []
    assert result.errors == [], "a missing manager door is fail-closed, not a hard failure"
    assert any("manager cannot delete datasets" in n for n in result.notes)


def test_p1_5_immortal_pre_stm_dataset_is_untouched_end_to_end():
    """Invariant 1 must survive Phase 2: no lifetime => never even scrolled."""
    coll = _FakeCollection([_pt(NOW - 99999, "ancient")])
    dm = _DmStub({"legacy": {"name": "legacy"}}, {"legacy": coll})
    result = reap_dataset(dm, "legacy", NOW)
    assert result.selected is False
    assert result.skipped_reason == "not-point-reapable"
    assert coll.points, "existing data is untouchable"
    assert dm.deleted_datasets == []


if __name__ == "__main__":
    import traceback

    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"  {name} ... OK")
        except Exception:
            failures += 1
            print(f"  {name} ... FAIL")
            traceback.print_exc()
    print(f"{'All tests passed!' if not failures else f'{failures} test(s) failed'}")
    sys.exit(1 if failures else 0)
