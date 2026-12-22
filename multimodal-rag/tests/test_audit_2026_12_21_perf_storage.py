"""Audit 2026-12-21 remediation pins — storage/perf zone (task-4).

Covers the findings owned by the storage zone:

* **feat-deploy H1** — the STM reaper Phase-2 dataset deletion is OPT-IN
  (``--delete-expired-datasets`` / ``RAG_STM_DELETE_DATASETS``, default OFF).
  The default sweep must KEEP an expired, empty short_term dataset; --dry-run
  never mutates even with the opt-in; the flag and the env var both enable it
  and the CLI logs loudly when deletion is armed.
* **perf M1** — the reaper flushes BM25/count bookkeeping ONCE per dataset per
  sweep (not per 100-point batch) and probes the late sidecar ONCE per dataset,
  with the final BM25 stats / document_count / sidecar exactly as before.
* **perf M4** — late-interaction query token matrices are cached in a bounded
  LRU (second identical query does not hit the embedder; 0 disables) and the
  late rerank runs off the shared Qdrant IO pool on its own small pool.
* **perf L4** — ``_contradictions`` pre-normalises embeddings once and uses a
  numpy matmul; equivalence with the old per-pair cosine is pinned.
* **memory consolidation archive wording** — a missing access counter stays
  UNKNOWN (never auto-archived); stats say the archive set is report-only when
  no counters exist; counters are never fabricated.
* **QdrantClient construction / QDRANT_API_KEY** — pinned as NO-CHANGE: there
  is no QdrantClient construction in vector_store.py to wire the key into.

Run::

    timeout 300 .venv/bin/python -m pytest tests/test_audit_2026_12_21_perf_storage.py -q
"""

import asyncio
import json
import logging
import threading
import uuid
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from multimodal_rag import late_interaction as late_lane
from multimodal_rag import memory_consolidation as mc
from multimodal_rag import stm_reaper
from multimodal_rag.dataset_manager import DatasetManager
from multimodal_rag.utils import bm25 as bm25_lane
from multimodal_rag.vector_store import Document, QdrantVectorStore

NOW = 2_000_000_000
H = 3600
DIM = 8


@pytest.fixture(autouse=True)
def _isolate_process_state(monkeypatch):
    """No env/cache leakage between tests (and none into the rest of the suite)."""
    monkeypatch.delenv(stm_reaper.DELETE_DATASETS_ENV, raising=False)
    monkeypatch.delenv(late_lane.QUERY_TOKEN_CACHE_ENTRIES_ENV, raising=False)
    late_lane.clear_query_token_cache()
    yield
    late_lane.clear_query_token_cache()


# ===========================================================================
# Shared fakes for the STM reaper
# ===========================================================================


class _Count:
    def __init__(self, n: int) -> None:
        self.count = n


class _Point:
    def __init__(self, pid: Any, payload: dict[str, Any]) -> None:
        self.id = pid
        self.payload = payload


class _FakeColl:
    """Stable in-memory collection: scroll offsets do not shift on delete.

    ``points`` is the immutable candidate list; deletions are tracked in
    ``_deleted_main`` so multi-batch paging sees the same snapshot a real
    Qdrant cursor does.  A ``<coll>__late`` delete is routed to the sidecar
    bookkeeping lists instead of the main deleted list.
    """

    def __init__(self, points=(), *, sidecar_present: bool = False) -> None:
        self.points = list(points)
        self.deleted: list[list[str]] = []
        self._deleted_main: set[str] = set()
        self.sidecar_present = sidecar_present
        self.get_collection_calls: list[str] = []
        self.sidecar_delete_calls: list[list[str]] = []
        self.scroll_calls: list[dict[str, Any]] = []

    def scroll(self, coll, limit=10, offset=None, scroll_filter=None, with_payload=True, with_vectors=False):
        self.scroll_calls.append({"offset": offset, "limit": limit})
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
        start = int(offset) if offset is not None else 0
        window = selected[start : start + limit]
        nxt = start + limit if start + limit < len(selected) else None
        return ([_Point(pid, payload) for pid, payload in window], nxt)

    def delete(self, collection_name=None, points_selector=None, wait=True):
        ids = [str(i) for i in points_selector.points]
        if collection_name and str(collection_name).endswith("__late"):
            self.sidecar_delete_calls.append(ids)
            return
        self.deleted.append(ids)
        self._deleted_main.update(ids)

    def count(self, collection_name=None, exact=True):
        return _Count(sum(1 for pid, _payload in self.points if str(pid) not in self._deleted_main))

    def get_collection(self, name):
        self.get_collection_calls.append(str(name))
        if not self.sidecar_present:
            raise RuntimeError(f"collection {name!r} not found")
        return object()


class _FakeDm:
    """DatasetManager double recording the bookkeeping doors the reaper uses."""

    def __init__(self, metas, colls) -> None:
        self._metas = {k: dict(v) for k, v in metas.items()}
        self._rags = {
            n: SimpleNamespace(
                vector_store=SimpleNamespace(_client=c, collection_name=f"coll-{n}")
            )
            for n, c in colls.items()
        }
        self.bm25_calls: list[tuple[str, list[str]]] = []
        self.count_calls: list[tuple[str, int]] = []
        self.deleted_datasets: list[str] = []

    def _read_meta(self, name):
        meta = self._metas.get(name)
        return dict(meta) if meta else None

    def has_password(self, name):
        return bool((self._metas.get(name) or {}).get("password_hash"))

    def list_datasets(self):
        return [{"name": n} for n in self._metas]

    def _get_rag(self, name, check_embedder=True):
        return self._rags[name]

    def _forget_bm25_texts(self, dataset_name, texts):
        self.bm25_calls.append((dataset_name, list(texts)))

    def _decrement_count(self, name, n, file_type=None):
        self.count_calls.append((name, n))

    def delete_dataset(self, name):
        self.deleted_datasets.append(name)
        self._metas.pop(name, None)


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat()


def _expired_meta(name: str = "ds") -> dict[str, Any]:
    """short_term dataset whose window ended long ago (created 2000, lifetime 6h)."""
    return {"name": name, "kind": "short_term", "lifetime": 6 * H, "created": "2000-01-01T00:00:00+00:00"}


def _fresh_meta(name: str = "ds") -> dict[str, Any]:
    """short_term dataset created 60s before NOW -> NOT expired at NOW (but points can be)."""
    return {"name": name, "kind": "short_term", "lifetime": 6 * H, "created": _iso(NOW - 60)}


def _pt(expires_at: int, pid: str, text: str = "some text") -> tuple[str, dict[str, Any]]:
    return (pid, {"page_content": text, "metadata": {"expires_at": expires_at, "created_at": NOW - 10, "lifetime": 5}})


# ===========================================================================
# feat-deploy H1 — Phase-2 dataset deletion is OPT-IN (default OFF)
# ===========================================================================


def test_h1_default_sweep_keeps_expired_empty_dataset():
    """THE data-loss contract: an expired, empty short_term dataset is NOT deleted
    by a default sweep (points are still reaped)."""
    coll = _FakeColl([_pt(NOW - 10, "p1")])
    dm = _FakeDm({"ds": _expired_meta()}, {"ds": coll})
    report = stm_reaper.reap_once(dm, now=NOW)
    result = report.results[0]
    assert result.selected is True
    assert result.reaped == 1
    assert coll.count(collection_name="coll-ds").count == 0, "the expired point must be reaped"
    assert dm.deleted_datasets == [], "the DEFAULT sweep must never delete a dataset"
    assert result.dataset_delete is None
    assert report.delete_expired_datasets is False
    assert any("opt-in" in n and "KEPT" in n for n in result.notes), result.notes


def test_h1_default_sweep_keeps_already_empty_expired_dataset():
    """The lockout-scenario shape: empty + expired, default still keeps the dataset."""
    coll = _FakeColl([])
    dm = _FakeDm({"ds": _expired_meta()}, {"ds": coll})
    report = stm_reaper.reap_once(dm, now=NOW)
    assert report.results[0].scanned == 0
    assert report.results[0].dataset_delete is None
    assert dm.deleted_datasets == []
    assert coll.count(collection_name="coll-ds").count == 0


def test_h1_flag_deletes_expired_empty_dataset():
    """The explicit --delete-expired-datasets / kwarg opt-in restores Phase 2."""
    coll = _FakeColl([_pt(NOW - 10, "p1")])
    dm = _FakeDm({"ds": _expired_meta()}, {"ds": coll})
    report = stm_reaper.reap_once(dm, now=NOW, delete_expired_datasets=True)
    result = report.results[0]
    assert result.reaped == 1
    assert result.dataset_delete == "deleted"
    assert dm.deleted_datasets == ["ds"]
    assert report.delete_expired_datasets is True
    # The dataset (and with it its BM25 stats/meta/collection) is gone:
    # bookkeeping is skipped rather than wasted on a deleted dataset.
    assert dm.bm25_calls == [] and dm.count_calls == []


def test_h1_non_expired_dataset_is_never_deleted_even_when_opted_in():
    coll = _FakeColl([_pt(NOW - 10, "p1")])
    dm = _FakeDm({"ds": _fresh_meta()}, {"ds": coll})
    result = stm_reaper.reap_dataset(dm, "ds", NOW, delete_expired_datasets=True)
    assert result.reaped == 1
    assert result.dataset_delete is None
    assert dm.deleted_datasets == []


def test_h1_dry_run_never_mutates_even_when_opted_in():
    """--dry-run disables ALL mutations: with the opt-in it only reports."""
    coll = _FakeColl([])  # already empty + expired
    dm = _FakeDm({"ds": _expired_meta()}, {"ds": coll})
    result = stm_reaper.reap_dataset(dm, "ds", NOW, dry_run=True, delete_expired_datasets=True)
    assert result.dataset_delete == "would-delete"
    assert dm.deleted_datasets == [], "dry-run must not delete the dataset"
    assert coll.deleted == []
    assert dm.bm25_calls == [] and dm.count_calls == []
    # ...and with the opt-in off, a dry run must not even claim would-delete.
    result_off = stm_reaper.reap_dataset(dm, "ds", NOW, dry_run=True)
    assert result_off.dataset_delete is None
    assert dm.deleted_datasets == []


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on"])
def test_h1_env_enables_dataset_deletion(monkeypatch, raw):
    monkeypatch.setenv(stm_reaper.DELETE_DATASETS_ENV, raw)
    coll = _FakeColl([_pt(NOW - 10, "p1")])
    dm = _FakeDm({"ds": _expired_meta()}, {"ds": coll})
    report = stm_reaper.reap_once(dm, now=NOW)
    assert report.delete_expired_datasets is True
    assert report.results[0].dataset_delete == "deleted"
    assert dm.deleted_datasets == ["ds"]


@pytest.mark.parametrize("raw", ["0", "false", "no", "", "off"])
def test_h1_env_false_or_blank_keeps_dataset(monkeypatch, raw):
    monkeypatch.setenv(stm_reaper.DELETE_DATASETS_ENV, raw)
    coll = _FakeColl([_pt(NOW - 10, "p1")])
    dm = _FakeDm({"ds": _expired_meta()}, {"ds": coll})
    report = stm_reaper.reap_once(dm, now=NOW)
    assert report.delete_expired_datasets is False
    assert report.results[0].dataset_delete is None
    assert dm.deleted_datasets == []


def test_h1_cli_default_reports_opt_in_off_and_keeps_dataset(monkeypatch, capsys):
    coll = _FakeColl([])
    dm = _FakeDm({"ds": _expired_meta()}, {"ds": coll})
    monkeypatch.setattr(stm_reaper, "_build_manager", lambda *a, **k: dm)
    rc = stm_reaper.main(["--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["delete_expired_datasets"] is False
    assert dm.deleted_datasets == []


def test_h1_cli_flag_arms_deletion_and_logs_loudly(monkeypatch, capsys, caplog):
    coll = _FakeColl([])
    dm = _FakeDm({"ds": _expired_meta()}, {"ds": coll})
    monkeypatch.setattr(stm_reaper, "_build_manager", lambda *a, **k: dm)
    with caplog.at_level(logging.WARNING, logger="multimodal_rag.stm_reaper"):
        rc = stm_reaper.main(["--delete-expired-datasets", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["delete_expired_datasets"] is True
    assert dm.deleted_datasets == ["ds"]
    assert any("DATASET DELETION ENABLED" in r.getMessage() for r in caplog.records), (
        "arming dataset deletion must be logged loudly"
    )


def test_h1_cli_env_arms_deletion(monkeypatch, capsys):
    monkeypatch.setenv(stm_reaper.DELETE_DATASETS_ENV, "1")
    coll = _FakeColl([])
    dm = _FakeDm({"ds": _expired_meta()}, {"ds": coll})
    monkeypatch.setattr(stm_reaper, "_build_manager", lambda *a, **k: dm)
    rc = stm_reaper.main(["--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["delete_expired_datasets"] is True
    assert dm.deleted_datasets == ["ds"]


def test_h1_help_documents_the_opt_in_flag_and_default(capsys):
    with pytest.raises(SystemExit) as exc:
        stm_reaper.main(["--help"])
    assert exc.value.code == 0
    flat = " ".join(capsys.readouterr().out.split()).lower()
    assert "--delete-expired-datasets" in flat
    assert "rag_stm_delete_datasets" in flat
    assert "never deletes a dataset" in flat, "the default-OFF contract must be in --help"


# ===========================================================================
# perf M1 — one BM25/count flush + one sidecar probe per dataset per sweep
# ===========================================================================


def test_m1_bm25_and_count_flush_once_and_sidecar_probed_once() -> None:
    """3 delete batches => 1 BM25 call, 1 count call, 1 sidecar probe."""
    pts = [_pt(NOW - 10 - i, f"p{i}", text=f"text {i} alpha") for i in range(3)]
    coll = _FakeColl(pts, sidecar_present=False)
    dm = _FakeDm({"ds": _fresh_meta()}, {"ds": coll})
    result = stm_reaper.reap_dataset(dm, "ds", NOW, batch_size=1)
    assert result.reaped == 3
    assert result.batches == 3, "three single-point batches were deleted"
    assert result.errors == []
    assert len(coll.deleted) == 3, "per-batch main-collection deletes still happen"
    assert dm.bm25_calls == [("ds", ["text 0 alpha", "text 1 alpha", "text 2 alpha"])], (
        "BM25 texts must be flushed ONCE for the whole sweep, in order"
    )
    assert dm.count_calls == [("ds", 3)], "document_count must be decremented ONCE by the sweep total"
    assert coll.get_collection_calls == ["coll-ds__late"], "an absent late sidecar must be probed ONCE"
    assert coll.sidecar_delete_calls == [], "no sidecar exists -> no sidecar deletes"


def test_m1_present_sidecar_is_probed_once_then_deleted_per_batch_without_reprobe() -> None:
    pts = [_pt(NOW - 10 - i, f"p{i}", text=f"text {i}") for i in range(3)]
    coll = _FakeColl(pts, sidecar_present=True)
    dm = _FakeDm({"ds": _fresh_meta()}, {"ds": coll})
    result = stm_reaper.reap_dataset(dm, "ds", NOW, batch_size=1)
    assert result.reaped == 3
    assert coll.get_collection_calls == ["coll-ds__late"], "the sidecar must be probed ONCE per dataset"
    assert [len(batch) for batch in coll.sidecar_delete_calls] == [1, 1, 1], (
        "sidecar points are still dropped per batch so a crash cannot orphan earlier batches"
    )
    assert sorted(pid for batch in coll.sidecar_delete_calls for pid in batch) == ["p0", "p1", "p2"]
    assert dm.count_calls == [("ds", 3)]


def test_m1_single_batch_bookkeeping_is_unchanged() -> None:
    """Sanity: the flush-at-end shape equals the old per-batch shape for one batch."""
    pts = [_pt(NOW - 10, "p1", text="a"), _pt(NOW - 20, "p2", text="b")]
    coll = _FakeColl(pts, sidecar_present=True)
    dm = _FakeDm({"ds": _fresh_meta()}, {"ds": coll})
    stm_reaper.reap_dataset(dm, "ds", NOW)
    assert dm.bm25_calls == [("ds", ["a", "b"])]
    assert dm.count_calls == [("ds", 2)]
    assert coll.get_collection_calls == ["coll-ds__late"]
    assert coll.sidecar_delete_calls == [["p1", "p2"]]


def test_m1_final_bm25_stats_and_meta_count_match_per_doc_forget(base_path, embedder, monkeypatch, tmp_path):
    """End-to-end with the REAL DatasetManager + real BM25 sidecar.

    The final state after a 3-batch sweep must equal forgetting the same three
    documents one-by-one, while costing ONE .bm25_stats.json rewrite, ONE
    _forget_bm25_texts call and ONE _decrement_count call.
    """
    dm = DatasetManager(base_path=base_path, qdrant_host="", embedder=embedder)
    dm.create_dataset("stm", lifetime=6 * H, kind="short_term")
    store = dm._get_rag("stm", check_embedder=False).vector_store
    reaped_texts = ["alpha beta gamma", "alpha beta", "beta delta"]
    extra_texts = ["other other", "other"]
    vector: dict[str, Any] = {bm25_lane.DENSE_VECTOR_NAME: [0.1] * DIM}
    points = []
    for index, text in enumerate(reaped_texts):
        points.append(
            PointStruct(
                id=uuid.uuid4().hex,
                vector=vector,
                payload={
                    "page_content": text,
                    "metadata": {"expires_at": NOW - 10 - index, "lifetime": H},
                },
            )
        )
    store._client.upsert(store.collection_name, points=points)

    # Seed the BM25 sidecar with the 3 reaped docs + 2 surviving docs, and the
    # meta document_count at 5.
    stats_path = dm._bm25_stats_path("stm")
    bm25_lane.reset_stats(stats_path)
    seed_maps = [bm25_lane.indexable_term_counts(t) for t in reaped_texts + extra_texts]
    bm25_lane.record_documents(stats_path, seed_maps)
    meta = dm._read_meta("stm")
    assert meta is not None
    meta["document_count"] = 5
    dm._write_meta("stm", meta)
    expected_stats_path = tmp_path / "reference" / bm25_lane.BM25_STATS_FILENAME
    bm25_lane.record_documents(expected_stats_path, seed_maps)
    bm25_lane.forget_documents(expected_stats_path, [bm25_lane.indexable_term_counts(t) for t in reaped_texts])

    save_calls: list[str] = []
    real_save = bm25_lane.save_stats

    def counting_save(path, stats):
        save_calls.append(str(path))
        return real_save(path, stats)

    monkeypatch.setattr(bm25_lane, "save_stats", counting_save)
    bm25_calls: list[tuple[str, list[str]]] = []
    real_forget = dm._forget_bm25_texts

    def spy_forget(name, texts):
        bm25_calls.append((name, list(texts)))
        return real_forget(name, texts)

    count_calls: list[tuple[str, int]] = []
    real_decrement = dm._decrement_count

    def spy_decrement(name, n, file_type=None):
        count_calls.append((name, n))
        return real_decrement(name, n, file_type)

    monkeypatch.setattr(dm, "_forget_bm25_texts", spy_forget)
    monkeypatch.setattr(dm, "_decrement_count", spy_decrement)

    # batch_size=1 -> three delete batches in ONE sweep; default opt-in OFF so
    # the expired dataset is KEPT and its bookkeeping must flush.
    report = stm_reaper.reap_once(dm, now=NOW, batch_size=1)
    result = report.results[0]
    assert result.reaped == 3 and result.batches == 3
    assert result.errors == []
    assert dm._read_meta("stm") is not None, "default: dataset kept"
    assert len(bm25_calls) == 1, f"one BM25 flush per sweep, got {bm25_calls}"
    assert sorted(bm25_calls[0][1]) == sorted(reaped_texts)
    assert count_calls == [("stm", 3)], f"one meta count update per sweep, got {count_calls}"
    assert len(save_calls) == 1, f"one .bm25_stats.json rewrite per sweep, got {save_calls}"
    assert bm25_lane.load_stats(stats_path) == bm25_lane.load_stats(expected_stats_path), (
        "final BM25 stats must equal forgetting the same docs one-by-one"
    )
    after = dm._read_meta("stm")
    assert after is not None and after["document_count"] == 2, "5 - 3 = 2"


# ===========================================================================
# perf M4 — bounded LRU query token cache + dedicated late pool
# ===========================================================================


class _TableEmbedder:
    """Deterministic TokenEmbedder: text -> fixed matrix; records every call."""

    def __init__(self, tables: dict[str, list[list[float]]], label: str = "table-model@http://fake") -> None:
        self.tables = tables
        self._label = label
        self.calls: list[list[str]] = []

    def label(self) -> str:
        return self._label

    def embed_tokens(self, texts: list[str]) -> list[list[list[float]]]:
        self.calls.append(list(texts))
        return [self.tables[text] for text in texts]


def test_m4_second_identical_query_does_not_call_embedder() -> None:
    tables = {"alpha beta": [[1.0, 0.0], [0.0, 1.0]], "gamma": [[0.6, 0.8]]}
    embedder = _TableEmbedder(tables)
    first = late_lane.embed_query_tokens(embedder, ["alpha beta"])
    second = late_lane.embed_query_tokens(embedder, ["alpha beta"])
    assert embedder.calls == [["alpha beta"]], "the second identical query must be a cache hit"
    assert first == second == [tables["alpha beta"]]
    # Mixed hit + miss: only the MISS reaches the embedder (one batched call).
    third = late_lane.embed_query_tokens(embedder, ["alpha beta", "gamma"])
    assert embedder.calls == [["alpha beta"], ["gamma"]]
    assert third == [tables["alpha beta"], tables["gamma"]]


def test_m4_cache_is_bounded_lru(monkeypatch) -> None:
    monkeypatch.setenv(late_lane.QUERY_TOKEN_CACHE_ENTRIES_ENV, "2")
    tables = {f"q{i}": [[float(i), 1.0]] for i in range(4)}
    embedder = _TableEmbedder(tables)
    late_lane.embed_query_tokens(embedder, ["q0"])  # miss
    late_lane.embed_query_tokens(embedder, ["q1"])  # miss
    late_lane.embed_query_tokens(embedder, ["q0"])  # hit, touches q0 (MRU)
    assert len(embedder.calls) == 2
    late_lane.embed_query_tokens(embedder, ["q2"])  # miss; evicts q1 (LRU)
    assert embedder.calls[-1] == ["q2"]
    with late_lane._QUERY_TOKEN_CACHE_LOCK:
        assert len(late_lane._QUERY_TOKEN_CACHE) == 2
    late_lane.embed_query_tokens(embedder, ["q0"])  # still a hit
    assert len(embedder.calls) == 3
    late_lane.embed_query_tokens(embedder, ["q1"])  # was evicted -> miss again
    assert embedder.calls[-1] == ["q1"] and len(embedder.calls) == 4
    with late_lane._QUERY_TOKEN_CACHE_LOCK:
        assert len(late_lane._QUERY_TOKEN_CACHE) == 2


def test_m4_cache_zero_disables_and_failures_are_never_cached(monkeypatch) -> None:
    monkeypatch.setenv(late_lane.QUERY_TOKEN_CACHE_ENTRIES_ENV, "0")
    tables = {"q": [[1.0, 0.0]]}
    embedder = _TableEmbedder(tables)
    late_lane.embed_query_tokens(embedder, ["q"])
    late_lane.embed_query_tokens(embedder, ["q"])
    assert len(embedder.calls) == 2, "cache disabled -> every call reaches the embedder"
    with late_lane._QUERY_TOKEN_CACHE_LOCK:
        assert late_lane._QUERY_TOKEN_CACHE == {}

    monkeypatch.delenv(late_lane.QUERY_TOKEN_CACHE_ENTRIES_ENV, raising=False)

    class _Flaky:
        def __init__(self) -> None:
            self.calls = 0

        def label(self) -> str:
            return "flaky@http://fake"

        def embed_tokens(self, texts):
            self.calls += 1
            if self.calls == 1:
                raise late_lane.LateInteractionUnavailable("embedder down")
            return [[[1.0, 0.0]] for _ in texts]

    flaky = _Flaky()
    with pytest.raises(late_lane.LateInteractionUnavailable):
        late_lane.embed_query_tokens(flaky, ["q"])
    out = late_lane.embed_query_tokens(flaky, ["q"])
    assert flaky.calls == 2, "a failure must not be cached"
    assert out == [[[1.0, 0.0]]]


def test_m4_cache_identity_separates_embedders_and_endpoints() -> None:
    a = _TableEmbedder({"q": [[1.0, 0.0]]}, label="m@http://a")
    b = _TableEmbedder({"q": [[0.0, 1.0]]}, label="m@http://b")
    assert late_lane.embed_query_tokens(a, ["q"]) == [[[1.0, 0.0]]]
    assert late_lane.embed_query_tokens(b, ["q"]) == [[[0.0, 1.0]]], "different endpoint/model -> no stale hit"
    assert b.calls == [["q"]]
    # Same endpoint/model still hits (a fresh HttpTokenEmbedder per query
    # resolves to the same label in production).
    a.calls.clear()
    late_lane.embed_query_tokens(a, ["q"])
    assert a.calls == [], "same endpoint/model still hits"

    # Two unlabelled instances of the same class never share cache entries.
    class _Unlabelled:
        def __init__(self, matrix):
            self.matrix = matrix

        def embed_tokens(self, texts):
            return [self.matrix for _ in texts]

    u1 = _Unlabelled([[1.0, 0.0]])
    u2 = _Unlabelled([[0.0, 1.0]])
    assert late_lane.embed_query_tokens(u1, ["q"]) == [[[1.0, 0.0]]]
    assert late_lane.embed_query_tokens(u2, ["q"]) == [[[0.0, 1.0]]], "instance-scoped identity"


def test_m4_late_rerank_second_query_uses_cached_tokens(monkeypatch) -> None:
    class _SidecarClient:
        def __init__(self, matrices):
            self.matrices = matrices

        def retrieve(self, collection_name, ids, with_payload=False, with_vectors=None):
            out = []
            for pid in ids:
                if pid in self.matrices:
                    out.append(SimpleNamespace(id=pid, vector={late_lane.LATE_VECTOR_NAME: self.matrices[pid]}))
            return out

    doc = lambda: Document(page_content="doc", metadata={"_point_id": "p1"})
    store = QdrantVectorStore(
        client=_SidecarClient({"p1": [[1.0, 0.0], [0.0, 1.0]]}),
        collection_name="coll",
        embedding=object(),
    )
    embedder = _TableEmbedder({"alpha beta": [[1.0, 0.0], [0.0, 1.0]]})
    monkeypatch.setattr(late_lane, "resolve_token_embedder", lambda config=None: embedder)
    queries = [([1.0, 0.0, 0.0, 0.0], 1, True, None, "alpha beta", None)]
    first = store._late_rerank(queries, [[(doc(), 0.5)]])[0]
    second = store._late_rerank(queries, [[(doc(), 0.5)]])[0]
    assert first[0][0].metadata["_late"] == "maxsim"
    assert second[0][0].metadata["_late"] == "maxsim"
    assert first[0][1] == second[0][1] == pytest.approx(1.0, abs=1e-3)
    assert embedder.calls == [["alpha beta"]], "the identical second query must not re-embed"


def test_m4_async_batcher_runs_token_embed_on_dedicated_pool_not_qdrant_pool(monkeypatch, tmp_path) -> None:
    """The embed HTTP call must not execute on a *_QDRANT_IO_POOL worker."""
    class _DenseEmb:
        async def aembed_query(self, query):
            return [1.0, 0.0, 0.0, 0.0]

    class _ThreadEmbedder:
        def __init__(self) -> None:
            self.threads: list[str] = []

        def label(self) -> str:
            return "thread-test@http://fake"

        def embed_tokens(self, texts):
            self.threads.append(threading.current_thread().name)
            return [[[1.0, 0.0], [0.0, 1.0]] for _ in texts]

    client = QdrantClient(":memory:")
    client.create_collection("main", vectors_config={"dense": VectorParams(size=4, distance=Distance.COSINE)})
    pid = uuid.uuid4().hex
    client.upsert(
        "main",
        points=[
            PointStruct(
                id=pid,
                vector={"dense": [0.9, 0.1, 0.0, 0.0]},
                payload={"page_content": "doc", "metadata": {"source": "fA"}},
            )
        ],
    )
    late_lane.ensure_late_sidecar(client, "main", 2)
    client.upsert(
        "main__late",
        points=[PointStruct(id=pid, vector={"late": [[1.0, 0.0], [0.0, 1.0]]}, payload={"doc_id": pid})],
    )
    state = tmp_path / ".late_interaction.json"
    state.write_text(json.dumps({"enabled": True, "token_dim": 2}))
    store = QdrantVectorStore(
        client=client,
        collection_name="main",
        embedding=_DenseEmb(),
        vector_name="dense",
        late_state_path=str(state),
    )
    core_threads: list[str] = []
    real_core = store._similarity_search_batch_core

    def spy_core(queries):
        core_threads.append(threading.current_thread().name)
        return real_core(queries)

    monkeypatch.setattr(store, "_similarity_search_batch_core", spy_core)
    embedder = _ThreadEmbedder()
    monkeypatch.setattr(late_lane, "resolve_token_embedder", lambda config=None: embedder)
    out = asyncio.run(store.asimilarity_search_with_relevance_scores("alpha beta", 2))
    assert out and out[0][0].metadata["_late"] == "maxsim"
    assert len(core_threads) == 1 and "qdrant-io" in core_threads[0], core_threads
    assert len(embedder.threads) == 1 and "late-io" in embedder.threads[0], (
        f"token embedding must run on the dedicated late pool, got {embedder.threads}"
    )


# ===========================================================================
# perf L4 — contradictions pre-normalise once + numpy matmul, equivalent output
# ===========================================================================


def _ref_contradictions(records: list[dict[str, Any]], cfg: dict[str, Any]) -> tuple[list[dict], bool]:
    """The pre-L4 pair loop (per-pair _embedding_cosine), used as the oracle."""
    threshold = float(cfg["contradiction_threshold"])
    cap = int(cfg["max_contradiction_pairs"])
    preview = int(cfg["text_preview_chars"])
    features = [
        (record, mc._lexical_features(record.get("text") or ""), mc._markers(record.get("text") or ""))
        for record in records
    ]
    found: list[dict] = []
    truncated = False
    for (record_a, feat_a, markers_a), (record_b, feat_b, markers_b) in combinations(features, 2):
        if len(found) >= cap:
            truncated = True
            break
        similarity = mc._embedding_cosine(record_a.get("embedding"), record_b.get("embedding"))
        if similarity is None:
            similarity = mc._lexical_cosine_counts(feat_a, feat_b)
        if similarity < threshold:
            continue
        polarity = mc._opposing_polarity_sets(markers_a, markers_b)
        if polarity is None:
            continue
        found.append(
            {
                "memory_id_a": record_a.get("memory_id"),
                "memory_id_b": record_b.get("memory_id"),
                "kind_a": record_a.get("kind"),
                "kind_b": record_b.get("kind"),
                "similarity": round(similarity, 4),
                "polarity": list(polarity),
                "text_a": (record_a.get("text") or "")[:preview],
                "text_b": (record_b.get("text") or "")[:preview],
                "action": "report-only",
            }
        )
    return found, truncated


def _rec(mid: str, text: str, embedding: Any = None, kind: str = "note") -> dict[str, Any]:
    record: dict[str, Any] = {"memory_id": mid, "kind": kind, "text": text}
    if embedding is not None:
        record["embedding"] = embedding
    return record


def _l4_corpus() -> list[dict[str, Any]]:
    return [
        _rec("a", "always use redis cache", [1.0, 0.0, 0.0, 0.0]),
        _rec("b", "never use redis cache", [1.0, 0.1, 0.0, 0.0]),  # ~0.995 cos vs a -> contradiction
        _rec("c", "always use redis cache", [0.0, 1.0, 0.0, 0.0]),  # cos 0 vs a -> no
        _rec("d", "avoid redis cache", [1.0, 0.0, 0.0, 0.0]),  # cos 1 vs a; use/avoid -> contradiction
        _rec("e", "always use redis cache", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # dim mismatch -> lexical
        _rec("f", "never use redis cache", None),  # missing embedding -> lexical
        _rec("g", "always use redis cache", [0.0, 0.0, 0.0, 0.0]),  # zero norm -> lexical
        _rec("h", "always use redis cache", ["not", "a", "vector"]),  # malformed -> lexical
    ]


def test_l4_contradictions_output_matches_per_pair_reference() -> None:
    cfg = mc._config(None)[0]
    records = _l4_corpus()
    stats: dict[str, Any] = {}
    got = mc._contradictions(records, cfg, stats, enabled=True)
    expected, truncated = _ref_contradictions(records, cfg)
    assert got == expected, f"L4 changed the reported contradictions:\n{got}\n!=\n{expected}"
    assert not truncated and "contradictions_truncated" not in stats
    assert got, "corpus must produce at least one contradiction (otherwise the test is vacuous)"


def test_l4_truncation_cap_matches_reference() -> None:
    cfg = dict(mc._config(None)[0])
    cfg["max_contradiction_pairs"] = 1
    records = _l4_corpus()
    stats: dict[str, Any] = {}
    got = mc._contradictions(records, cfg, stats, enabled=True)
    expected, truncated = _ref_contradictions(records, cfg)
    assert got == expected and len(got) == 1
    assert truncated is True and stats.get("contradictions_truncated") is True


def test_l4_no_per_pair_embedding_cosine_recompute(monkeypatch) -> None:
    """The pre-normalised matrix path must not call _embedding_cosine per pair."""
    def _boom(a, b):
        raise AssertionError("per-pair _embedding_cosine called: L4 pre-normalisation regressed")

    monkeypatch.setattr(mc, "_embedding_cosine", _boom)
    stats: dict[str, Any] = {}
    found = mc._contradictions(_l4_corpus(), mc._config(None)[0], stats, enabled=True)
    assert found, "embeddings-present path must still find contradictions without _embedding_cosine"


# ===========================================================================
# Memory consolidation archive wording (truthful; counters never fabricated)
# ===========================================================================


def test_archive_is_report_only_without_access_counters() -> None:
    now = float(NOW)
    old = mc._iso(now - 365 * 86400)
    records = [
        {"memory_id": "m1", "kind": "note", "text": "old uncounted note", "memory_ts": old},
        {"memory_id": "m2", "kind": "decision", "text": "old uncounted decision", "memory_ts": old},
    ]
    plan = mc.plan_consolidation(records, now=now, include_contradictions=False)
    stats = plan["stats"]
    assert plan["archive"] == [], "a missing access counter is UNKNOWN -> never auto-archive"
    assert stats["archive"] == 0
    assert stats["archive_report_only"] is True, "stats must say the archive set is report-only"
    assert stats["access_counted"] == 0
    assert stats["archive_suppressed_no_counter"] == len(plan["decay"]) == 2
    assert all(
        row["counter_present"] is False and row["archive_blocked"] == "no-access-counter"
        for row in plan["decay"]
    )
    # Counters are never fabricated: an uncounted record reads (0, counted=False).
    assert mc._counter_of({}) == (0, False)
    assert mc._counter_of({"access_count": 0}) == (0, True)


def test_archive_with_explicit_zero_counter_is_permitted_and_stats_say_so() -> None:
    now = float(NOW)
    old = mc._iso(now - 365 * 86400)
    records = [
        {"memory_id": "m1", "kind": "note", "text": "old counted note", "memory_ts": old, "access_count": 0},
        {"memory_id": "m2", "kind": "note", "text": "old uncounted note", "memory_ts": old},
    ]
    plan = mc.plan_consolidation(records, now=now, include_contradictions=False)
    stats = plan["stats"]
    assert [row["memory_id"] for row in plan["archive"]] == ["m1"]
    assert stats["access_counted"] == 1
    assert stats["archive_report_only"] is False, "counters exist -> not report-only"
    assert stats["archive_suppressed_no_counter"] == 1
    assert any(row.get("archive_blocked") == "no-access-counter" for row in plan["decay"])


def test_apply_plan_refuses_a_hand_edited_uncounted_archive_row() -> None:
    class _DM:
        def __init__(self) -> None:
            self.deleted: list[str] = []

        def delete_documents(self, dataset, ids):
            self.deleted.extend(ids)
            return len(ids)

        def update_memory_payload(self, dataset, memory_id, patch):  # pragma: no cover - not reached
            raise AssertionError("no decay rows in this plan")

    dm = _DM()
    plan = {
        "archive": [{"memory_id": "m1", "kind": "note", "counter_present": False}],
        "decay": [],
        "stats": {"floor": 0.15},
    }
    result = mc.apply_plan(dm, "ds", plan, dry_run=False)
    assert dm.deleted == [], "an uncounted row must never be deleted, even from a hand-edited plan"
    assert result["skipped_no_access_counter"] == ["m1"]
    assert result["archived"] == 0


# ===========================================================================
# QDRANT_API_KEY contract — NO-CHANGE evidence
# ===========================================================================


# ===========================================================================
# bm25 flush-hook install — lead note from fix-rag (non-main-thread first mark)
# ===========================================================================


def test_bm25_sigterm_hook_installs_after_worker_thread_first_mark(tmp_path) -> None:
    """A first mark_dirty from an executor thread must NOT poison the hooks flag.

    signal.signal() raises ValueError outside the main thread; the old code set
    its "installed" flag BEFORE that attempt, permanently disabling the SIGTERM
    flush net for the process even though a later main-thread mark could have
    installed it.  The flag must only be set after a SUCCESSFUL install.
    """
    import signal as signal_mod

    prev_handler = signal_mod.getsignal(signal_mod.SIGTERM)
    saved = (
        bm25_lane._FLUSH_HOOKS_REGISTERED,
        bm25_lane._ATEXIT_REGISTERED,
        bm25_lane._PREV_SIGTERM,
    )
    bm25_lane._FLUSH_HOOKS_REGISTERED = False
    bm25_lane._ATEXIT_REGISTERED = False
    bm25_lane._PREV_SIGTERM = None
    stats_path = tmp_path / "files" / bm25_lane.BM25_STATS_FILENAME
    try:
        worker_errors: list[BaseException] = []

        def _worker() -> None:
            try:
                bm25_lane.mark_dirty(stats_path, [{"worker_term": 1}])
            except BaseException as exc:  # pragma: no cover - failure surface
                worker_errors.append(exc)

        thread = threading.Thread(target=_worker)
        thread.start()
        thread.join(10.0)
        assert not worker_errors
        assert bm25_lane._FLUSH_HOOKS_REGISTERED is False, (
            "a failed SIGTERM install from a worker thread must leave the hooks flag FALSE"
        )

        # A later main-thread mark_dirty retries the install and chains to prev.
        bm25_lane.mark_dirty(stats_path, [{"main_term": 1}])
        assert bm25_lane._FLUSH_HOOKS_REGISTERED is True
        installed = signal_mod.getsignal(signal_mod.SIGTERM)
        assert callable(installed) and installed is not prev_handler, "SIGTERM handler was never installed"
        assert bm25_lane._PREV_SIGTERM is prev_handler, "previous handler must be chained to"
    finally:
        signal_mod.signal(signal_mod.SIGTERM, prev_handler)
        bm25_lane.flush_if_dirty(stats_path)
        bm25_lane._FLUSH_HOOKS_REGISTERED = saved[0]
        bm25_lane._ATEXIT_REGISTERED = saved[1]
        bm25_lane._PREV_SIGTERM = saved[2]


# ===========================================================================
# Wave-1 cross-validation P2 — guarded env-int parsing in vector_store.py
# ===========================================================================


def test_env_int_and_float_helpers_default_on_malformed_and_clamp(monkeypatch) -> None:
    import multimodal_rag.vector_store as vs_mod

    monkeypatch.delenv("QDRANT_POOL_SIZE", raising=False)
    assert vs_mod._env_int("QDRANT_POOL_SIZE", 4) == 4, "unset -> default"
    monkeypatch.setenv("QDRANT_POOL_SIZE", "8")
    assert vs_mod._env_int("QDRANT_POOL_SIZE", 4) == 8
    monkeypatch.setenv("QDRANT_POOL_SIZE", "0")
    assert vs_mod._env_int("QDRANT_POOL_SIZE", 4) == 1, "numeric below minimum clamps to minimum"
    monkeypatch.setenv("QDRANT_POOL_SIZE", "-3")
    assert vs_mod._env_int("QDRANT_POOL_SIZE", 4) == 1
    monkeypatch.setenv("QDRANT_POOL_SIZE", "abc")
    assert vs_mod._env_int("QDRANT_POOL_SIZE", 4) == 4, "malformed falls back to default"
    monkeypatch.setenv("QDRANT_POOL_SIZE", "  ")
    assert vs_mod._env_int("QDRANT_POOL_SIZE", 4) == 4, "blank falls back to default"
    monkeypatch.setenv("TEST_AUDIT_FLOAT", "abc")
    assert vs_mod._env_float("TEST_AUDIT_FLOAT", 5.0, minimum=0.0) == 5.0
    monkeypatch.setenv("TEST_AUDIT_FLOAT", "nan")
    assert vs_mod._env_float("TEST_AUDIT_FLOAT", 5.0, minimum=0.0) == 5.0, "non-finite -> default"
    monkeypatch.setenv("TEST_AUDIT_FLOAT", "inf")
    assert vs_mod._env_float("TEST_AUDIT_FLOAT", 5.0, minimum=0.0) == 5.0
    monkeypatch.setenv("TEST_AUDIT_FLOAT", "-2.5")
    assert vs_mod._env_float("TEST_AUDIT_FLOAT", 5.0, minimum=0.0) == 0.0, "numeric below minimum clamps"
    monkeypatch.setenv("TEST_AUDIT_FLOAT", "2.5")
    assert vs_mod._env_float("TEST_AUDIT_FLOAT", 5.0, minimum=0.0) == 2.5


def test_malformed_pool_and_batch_env_does_not_crash_vector_store_import() -> None:
    """Wave-1 P2: a bad ConfigMap value must not raise at module import.

    QDRANT_POOL_SIZE / RAG_LATE_POOL_SIZE are read at MODULE IMPORT to size the
    thread pools; an unguarded int() there took down api_server/mcp_server/reaper
    on a typo.  Subprocess import proves the malformed values fall back to the
    documented defaults, and the valid values are still honoured.
    """
    import os
    import subprocess
    import sys

    src = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env.update(
        {
            "QDRANT_POOL_SIZE": "abc",
            "RAG_LATE_POOL_SIZE": "not-a-number",
            "RAG_LATE_REPROBE_S": "forever",
            "RAG_HYBRID_REPROBE_S": "",
            "QDRANT_QUERY_BATCH_SIZE": "lots",
            "QDRANT_QUERY_BATCH_WAIT_MS": "soon",
        }
    )
    code = (
        "import sys;"
        f"sys.path.insert(0, {str(src)!r});"
        "import multimodal_rag.vector_store as vs;"
        "assert vs._QDRANT_IO_POOL._max_workers == 4, vs._QDRANT_IO_POOL._max_workers;"
        "assert vs._LATE_IO_POOL._max_workers == 2, vs._LATE_IO_POOL._max_workers;"
        "s = vs.QdrantVectorStore(client=object(), collection_name='c', embedding=object());"
        "assert s._late_reprobe_s == 60, s._late_reprobe_s;"
        "assert s._reprobe_s == 60, s._reprobe_s;"
        "assert s._batcher_max_size == 32, s._batcher_max_size;"
        "assert s._batcher_max_wait_ms == 5.0, s._batcher_max_wait_ms;"
        "print('IMPORT_FALLBACK_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=90)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "IMPORT_FALLBACK_OK" in proc.stdout

    # Valid values are still honoured (the guard must not swallow real config).
    env_valid = dict(env)
    env_valid.update(
        {
            "QDRANT_POOL_SIZE": "7",
            "RAG_LATE_POOL_SIZE": "3",
            "QDRANT_QUERY_BATCH_SIZE": "64",
            "QDRANT_QUERY_BATCH_WAIT_MS": "12.5",
        }
    )
    code_valid = (
        "import sys;"
        f"sys.path.insert(0, {str(src)!r});"
        "import multimodal_rag.vector_store as vs;"
        "assert vs._QDRANT_IO_POOL._max_workers == 7;"
        "assert vs._LATE_IO_POOL._max_workers == 3;"
        "s = vs.QdrantVectorStore(client=object(), collection_name='c', embedding=object());"
        "assert s._batcher_max_size == 64 and s._batcher_max_wait_ms == 12.5;"
        "print('IMPORT_VALID_OK')"
    )
    proc_valid = subprocess.run(
        [sys.executable, "-c", code_valid], env=env_valid, capture_output=True, text=True, timeout=90
    )
    assert proc_valid.returncode == 0, proc_valid.stderr[-3000:]
    assert "IMPORT_VALID_OK" in proc_valid.stdout


def test_qdrant_api_key_no_client_construction_in_vector_store() -> None:
    """vector_store.py constructs no QdrantClient (clients are injected by the
    caller), so there is no construction site to pass QDRANT_API_KEY to; the
    env contract belongs to the construction sites in dataset_manager/rag_system."""
    source = Path(late_lane.__file__).resolve().parents[0] / "vector_store.py"
    text = source.read_text(encoding="utf-8")
    code_lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    assert not any("QdrantClient(" in line for line in code_lines), (
        "a QdrantClient construction appeared in vector_store.py: wire QDRANT_API_KEY here"
    )
