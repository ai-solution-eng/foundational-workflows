"""Remediation regression tests - zone "datacore" (audit 2026-11-20).

Findings pinned by this file:

  * P0-2  - twin collapse collapsed NON-twins: five chunks of one JSON file
            (same source, no page, no chunk_index, not _twin) came back as one
            hit (vector_store.collapse_lane_by_twin / fuse_lanes_with_twin_collapse).
  * P1-6  - the late-interaction MaxSim rerank scored an UNBOUNDED candidate
            pool (fetch_k up to 200 -> 20.5 s / 1.6 GiB per query).
  * P1-7  - late-interaction ingest had no token/size cap (one 2048-token chunk
            at dim 4096 is a 32 MiB point; a 32-text batch a 2.5 GiB body).
  * P1-9  - the MaxSim rerank replaced the score but _score_kind still said "rrf".
  * P1-10 - BM25 n_docs drifted DOWN on media-only deletes -> idf() went negative
            and the lexical lane anti-ranked.
  * P2-19 - vector_store parts only: the fusion QueryRequest list built and then
            discarded on the default laned path, and the page_content
            over-fetch in the fusion-window payload projection.

Everything here runs OFFLINE: embedded local Qdrant (":memory:"), deterministic
fake token embedders, no network and no model endpoints.
"""

import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Self

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

from multimodal_rag import late_interaction as late_lane
from multimodal_rag import vector_store as vs_mod
from multimodal_rag.utils import bm25 as bm25_lane
from multimodal_rag.vector_store import (
    Document,
    QdrantVectorStore,
    collapse_lane_by_twin,
    fuse_lanes_with_twin_collapse,
    upsert_late_sidecar_entries,
)

DIM = 4
COLL = "ds"


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


class _FakeTokenEmbedder:
    """Deterministic TokenEmbedder: text -> a FIXED token matrix; records calls."""

    def __init__(self, tables: dict[str, list[list[float]]] | None = None, dim: int = 2):
        self.tables = tables or {}
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed_tokens(self, texts: list[str]) -> list[list[list[float]]]:
        self.calls.append(list(texts))
        return [self.tables.get(t, [[0.0] * self.dim]) for t in texts]


class _FakeSidecarClient:
    """Just enough Qdrant client for _late_rerank: retrieve() from a dict."""

    def __init__(self, matrices: dict[str, list[list[float]]]):
        self.matrices = matrices
        self.retrieved: list[list[str]] = []

    def retrieve(self, collection_name: str, ids: list[str], with_payload: Any, with_vectors: Any) -> list[Any]:
        self.retrieved.append(list(ids))
        out = []
        for pid in ids:
            matrix = self.matrices.get(pid)
            if matrix is not None:
                out.append(_Point(pid, {late_lane.LATE_VECTOR_NAME: matrix}))
        return out


class _Point:
    def __init__(self, pid: str, vector: dict[str, Any]):
        self.id = pid
        self.vector = vector


class _SpyClient:
    """Delegating proxy that records upserts / batched queries / retrieves."""

    def __init__(self, inner: Any):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "upserts", [])
        object.__setattr__(self, "queries", [])
        object.__setattr__(self, "retrieves", [])

    def upsert(self, collection_name: str, points: list[Any], **kwargs: Any) -> Any:
        self.upserts.append(list(points))
        return self._inner.upsert(collection_name=collection_name, points=points, **kwargs)

    def query_batch_points(self, collection_name: str, requests: list[Any]) -> Any:
        self.queries.append(list(requests))
        return self._inner.query_batch_points(collection_name=collection_name, requests=requests)

    def retrieve(self, *args: Any, **kwargs: Any) -> Any:
        self.retrieves.append((args, kwargs))
        return self._inner.retrieve(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _FakeHttpResponse:
    """Minimal urlopen() response: read(n) returns at most n bytes."""

    def __init__(self, body: bytes):
        self._body = body

    def read(self, n: int | None = -1) -> bytes:
        if n is None or n < 0:
            out, self._body = self._body, b""
            return out
        out, self._body = self._body[:n], self._body[n:]
        return out

    def __enter__(self) -> "Self":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _doc(pid: str, index: int = 0) -> Document:
    """A core-order candidate carrying the private stamps the rerank reads."""
    return Document(page_content=f"doc {pid}", metadata={"_point_id": pid, "_score_kind": "rrf", "_i": index})


def _late_rig(monkeypatch: pytest.MonkeyPatch, matrices: dict[str, list[list[float]]]) -> tuple[Any, Any]:
    """(store, fake sidecar client) wired for a direct _late_rerank call."""
    client = _FakeSidecarClient(matrices)
    store = QdrantVectorStore(client=client, collection_name=COLL, embedding=object())
    embedder = _FakeTokenEmbedder({"alpha beta": [[1.0, 0.0], [0.0, 1.0]]})
    monkeypatch.setattr(late_lane, "resolve_token_embedder", lambda config=None: embedder)
    return store, client


class _HybridRig:
    """A bm25-capable store on embedded local Qdrant with a real df sidecar.

    Mirrors what rag_system._build_qdrant_vector_store creates: a named dense
    vector plus the named 'bm25' sparse lane, so supports_hybrid() is True and
    text queries take the twin-collapsing LANED path by default.
    """

    def __init__(self, tmp_path: Path, docs: list[dict[str, Any]]):
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            COLL,
            vectors_config={bm25_lane.DENSE_VECTOR_NAME: VectorParams(size=DIM, distance=Distance.COSINE)},
            sparse_vectors_config={bm25_lane.BM25_VECTOR_NAME: SparseVectorParams()},
        )
        stats: dict[str, Any] = {"n_docs": 0, "total_len": 0, "df": {}}
        points = []
        for doc in docs:
            tf = bm25_lane.indexable_term_counts(doc["text"])
            bm25_lane.merge_doc(stats, tf)
            points.append(
                PointStruct(
                    id=doc["id"],
                    vector={
                        bm25_lane.DENSE_VECTOR_NAME: doc["dense"],
                        bm25_lane.BM25_VECTOR_NAME: bm25_lane.to_sparse_vector(bm25_lane.bm25_doc_weights(tf, stats)),
                    },
                    payload={"page_content": doc["text"], "metadata": dict(doc["metadata"])},
                )
            )
        self.client.upsert(COLL, points=points)
        self.stats_path = Path(tmp_path) / "files" / bm25_lane.BM25_STATS_FILENAME
        bm25_lane.save_stats(self.stats_path, stats)
        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=COLL,
            embedding=object(),
            vector_name=bm25_lane.DENSE_VECTOR_NAME,
            bm25_stats_path=str(self.stats_path),
        )

    def query(self, k: int, text: str = "alpha beta", emb: list[float] | None = None) -> list[Any]:
        return self.store.similarity_search_with_score_by_vector_batch(
            [(emb or [1.0, 0.0, 0.0, 0.0], k, True, None, text, None)]
        )[0]


def _hybrid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_HYBRID_SEARCH", "1")
    monkeypatch.delenv("RAG_TWIN_COLLAPSE", raising=False)


# ---------------------------------------------------------------------------
# P0-2 - twin collapse must collapse ONLY genuine twins
# ---------------------------------------------------------------------------


def _twin_hit(pid: str, sim: float, twin: bool, page: Any = 23) -> tuple[str, dict, float]:
    return (pid, {"source": "M.pdf", "page": page, "chunk_index": None, "_twin": twin}, sim)


def test_p0_2_five_chunks_of_one_json_file_all_survive():
    """The audit's reproduction: 5 chunks, one source, no page/chunk_index.

    None of them is _twin-tagged, so they are five DIFFERENT chunks that merely
    share a twin identity - collapsing them to one hit is the P0-2 defect.
    """
    hits = [(f"pid{i}", {"text": f"chunk {i}", "source": "data.json"}, 0.9 - i * 0.05) for i in range(5)]

    survived = collapse_lane_by_twin(hits)
    assert [pid for pid, _m, _s in survived] == ["pid0", "pid1", "pid2", "pid3", "pid4"]

    fused = fuse_lanes_with_twin_collapse(hits, [], limit=10)
    assert [entry[1] for entry in fused] == ["pid0", "pid1", "pid2", "pid3", "pid4"], "5 chunks -> 5 hits"


def test_p0_2_multichunk_pdf_page_without_chunk_index_all_survive():
    """pdf_processor emits 2+ chunks per page with only (source, page)."""
    hits = [
        ("pdf-a", {"source": "doc.pdf", "page": 7, "text": "first half"}, 0.80),
        ("pdf-b", {"source": "doc.pdf", "page": 7, "text": "second half"}, 0.75),
    ]
    assert len(collapse_lane_by_twin(hits)) == 2
    assert len(fuse_lanes_with_twin_collapse(hits, [], limit=10)) == 2


def test_p0_2_real_parent_twin_pair_still_collapses_in_one_lane():
    """A genuine pair (one side _twin-tagged) is still ONE document per lane."""
    parent = _twin_hit("p-par", 0.40, False)
    twin = _twin_hit("p-twi", 0.58, True)
    other = _twin_hit("p-o", 0.50, False, page=26)

    survived = [pid for pid, _m, _s in collapse_lane_by_twin([parent, twin, other])]
    assert survived == ["p-twi", "p-o"], "higher similarity wins, order preserved"
    assert survived == [pid for pid, _m, _s in collapse_lane_by_twin([twin, parent, other])]


def test_p0_2_real_parent_twin_pair_still_merges_across_lanes():
    """Dense may pick the parent and sparse the twin: still ONE fused document."""
    parent = _twin_hit("p-par", 0.40, False)
    twin = _twin_hit("p-twi", 0.58, True)
    other = _twin_hit("p-o", 0.50, False, page=26)

    fused = fuse_lanes_with_twin_collapse([parent, other], [twin], limit=10)
    assert len(fused) == 2, f"parent+twin must fuse to one doc, got {len(fused)}"
    _score, _pid, _meta, dpos, spos = fused[0]
    assert dpos is not None and spos is not None, "merged doc must carry BOTH lane positions"


def test_p0_2_two_non_twin_chunks_plus_a_twin_never_lose_a_chunk():
    """A page whose identity carries 2 real chunks + a twin is ambiguous.

    The twin cannot be attributed to one of them without a chunk_index, so the
    collapse must leave the identity alone rather than drop a real chunk.
    """
    chunk_a = ("pa", {"source": "x.pdf", "page": 5, "text": "a"}, 0.90)
    chunk_b = ("pb", {"source": "x.pdf", "page": 5, "text": "b"}, 0.80)
    twin = ("tw", {"source": "x.pdf", "page": 5, "_twin": True}, 0.70)

    survived = [pid for pid, _m, _s in collapse_lane_by_twin([chunk_a, chunk_b, twin])]
    assert "pa" in survived and "pb" in survived, f"both real chunks must survive, got {survived}"
    assert len(fuse_lanes_with_twin_collapse([chunk_a, chunk_b, twin], [], limit=10)) == 3


def test_p0_2_sourceless_hits_never_collapse():
    a = ("a", {"text": "alpha"}, 0.9)
    b = ("b", {"text": "beta"}, 0.8)
    assert len(fuse_lanes_with_twin_collapse([a, b], [], limit=10)) == 2


def test_p0_2_laned_hybrid_search_keeps_every_chunk_of_one_json_file(tmp_path, monkeypatch):
    """END-TO-END on the default path (use_lanes is on by default).

    Five chunks of one JSON file, all returned by both lanes, must all come
    back.  Before the fix the lane collapse kept one survivor per lane and the
    query returned a single hit.
    """
    _hybrid_env(monkeypatch)
    docs = [
        {
            "id": uuid.uuid4().hex,
            "text": f"alpha beta record number {i}",
            "dense": [1.0, 0.1 * i, 0.0, 0.0],
            "metadata": {"source": "data.json", "file_type": "json"},
        }
        for i in range(5)
    ]
    rig = _HybridRig(tmp_path, docs)
    assert vs_mod._twin_collapse_enabled() is True, "the laned path must be the default"

    out = rig.query(k=5)

    assert len(out) == 5, f"all five chunks of one JSON file must survive, got {len(out)}"
    assert {doc.metadata["source"] for doc, _s in out} == {"data.json"}
    assert len({doc.metadata["_point_id"] for doc, _s in out}) == 5


# ---------------------------------------------------------------------------
# P1-9 - a MaxSim score must not be labelled "rrf"
# ---------------------------------------------------------------------------


def test_p1_9_maxsim_rerank_restamps_score_kind(monkeypatch):
    matrices = {
        "p-a": [[1.0, 0.0], [0.0, 1.0]],  # maxsim 1.0 vs query [e1, e2]
        "p-b": [[1.0, 0.0], [0.6, 0.8]],  # maxsim 0.9
    }
    store, _client = _late_rig(monkeypatch, matrices)
    docs = [_doc("p-a", 0), _doc("p-b", 1), _doc("p-c", 2)]  # p-c: no sidecar matrix

    out = store._late_rerank([([1.0, 0.0, 0.0, 0.0], 3, True, None, "alpha beta", None)], [[(d, 0.5) for d in docs]])[0]

    assert [doc.metadata["_late"] for doc, _s in out] == ["maxsim", "maxsim", "missing_tokens"]
    assert [doc.metadata["_score_kind"] for doc, _s in out[:2]] == ["maxsim", "maxsim"], (
        "the emitted score is a MaxSim cosine, not RRF rank arithmetic"
    )
    assert out[2][0].metadata["_score_kind"] == "rrf", "an unscored hit keeps its rank-arithmetic label"
    assert out[0][1] == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# P1-6 - the MaxSim rerank pool is bounded
# ---------------------------------------------------------------------------


def test_p1_6_rerank_scores_only_the_capped_pool(monkeypatch):
    monkeypatch.setenv("RAG_LATE_MAX_CANDIDATES", "8")
    pids = [f"p{i:02d}" for i in range(40)]
    store, client = _late_rig(monkeypatch, {pid: [[1.0, 0.0]] for pid in pids})
    docs = [_doc(pid, i) for i, pid in enumerate(pids)]

    out = store._late_rerank(
        [([1.0, 0.0, 0.0, 0.0], 40, True, None, "alpha beta", None)],
        [[(doc, 1.0 - i * 0.01) for i, doc in enumerate(docs)]],
    )[0]

    assert client.retrieved == [pids[:8]], "only the capped pool may be transferred from the sidecar"
    labels = [doc.metadata["_late"] for doc, _s in out]
    assert labels.count("maxsim") == 8
    assert labels.count("beyond_cap") == 32, "the tail keeps its core score, honestly labelled"
    assert len(out) == 40, "capping the rerank must not drop results"
    assert [s for _d, s in out[8:]] == [1.0 - i * 0.01 for i in range(8, 40)]


def test_p1_6_default_cap_is_32_and_bad_env_falls_back(monkeypatch):
    monkeypatch.delenv("RAG_LATE_MAX_CANDIDATES", raising=False)
    assert vs_mod._late_max_candidates() == 32
    monkeypatch.setenv("RAG_LATE_MAX_CANDIDATES", "7")
    assert vs_mod._late_max_candidates() == 7
    for bad in ("", "0", "-3", "garbage"):
        monkeypatch.setenv("RAG_LATE_MAX_CANDIDATES", bad)
        assert vs_mod._late_max_candidates() == 32, f"{bad!r} must fall back, never unbound the pool"


# ---------------------------------------------------------------------------
# P1-7 - late-interaction ingest is capped by tokens and by bytes
# ---------------------------------------------------------------------------


def test_p1_7_ingest_truncates_token_matrices_to_the_cap(monkeypatch):
    monkeypatch.setenv("RAG_LATE_MAX_TOKENS", "3")
    client = QdrantClient(":memory:")
    pid = uuid.uuid4().hex
    embedder = _FakeTokenEmbedder({"long chunk": [[1.0, 0.0]] * 5}, dim=2)

    written = upsert_late_sidecar_entries(client, COLL, [(pid, "long chunk")], embedder, dim=2)

    assert written == 1
    point = client.retrieve(f"{COLL}__late", ids=[pid], with_vectors=[late_lane.LATE_VECTOR_NAME])[0]
    assert len(point.vector[late_lane.LATE_VECTOR_NAME]) == 3, "a 5-token matrix must be capped to 3 rows"


def test_p1_7_token_cap_defaults_and_falls_back(monkeypatch):
    monkeypatch.delenv("RAG_LATE_MAX_TOKENS", raising=False)
    assert late_lane.late_max_tokens() == 512
    monkeypatch.setenv("RAG_LATE_MAX_TOKENS", "0")
    assert late_lane.late_max_tokens() == 512
    monkeypatch.setenv("RAG_LATE_MAX_TOKENS", "64")
    assert late_lane.late_max_tokens() == 64
    assert late_lane.cap_token_matrix([[0.0], [0.0], [0.0]]) == [[0.0], [0.0], [0.0]], "under the cap: unchanged"


def test_p1_7_upsert_batches_by_bytes_not_by_a_fixed_point_count(monkeypatch):
    # dim 2, cap 4 tokens -> worst-case matrix = 4*2*4 = 32 B; budget 64 B ->
    # embedder batch = 2 texts; a 2-row matrix point = 16 B -> 4 points/request.
    monkeypatch.setenv("RAG_LATE_MAX_TOKENS", "4")
    monkeypatch.setenv("RAG_LATE_UPSERT_BYTES_MAX", "64")
    spy = _SpyClient(QdrantClient(":memory:"))
    tables = {f"t{i}": [[1.0, 0.0], [0.0, 1.0]] for i in range(6)}
    embedder = _FakeTokenEmbedder(tables, dim=2)
    entries = [(uuid.uuid4().hex, f"t{i}") for i in range(6)]

    written = upsert_late_sidecar_entries(spy, COLL, entries, embedder, dim=2)

    assert written == 6
    assert len(embedder.calls) == 3, "the embedder batch is divided down so its RESPONSE stays in budget"
    assert all(len(call) <= 2 for call in embedder.calls)
    assert len(spy.upserts) >= 2, "requests are packed by bytes, not one oversized fixed-size body"
    assert sum(len(points) for points in spy.upserts) == 6
    assert all(len(points) <= 4 for points in spy.upserts)


def test_p1_7_embedder_response_read_is_byte_capped(monkeypatch):
    monkeypatch.setenv("RAG_LATE_EMBED_RESPONSE_BYTES_MAX", "64")
    embedder = late_lane.HttpTokenEmbedder("http://stub/v1")
    monkeypatch.setattr(late_lane.urllib.request, "urlopen", lambda *a, **k: _FakeHttpResponse(b"x" * 500))

    with pytest.raises(late_lane.LateInteractionUnavailable, match="exceeded 64 bytes"):
        embedder.embed_tokens(["hello"])


def test_p1_7_embedder_response_within_the_cap_still_parses(monkeypatch):
    monkeypatch.setenv("RAG_LATE_EMBED_RESPONSE_BYTES_MAX", "65536")
    body = json.dumps({"data": [{"index": 0, "embedding": [[1.0, 0.0], [0.0, 2.0]]}]}).encode()
    embedder = late_lane.HttpTokenEmbedder("http://stub/v1")
    monkeypatch.setattr(late_lane.urllib.request, "urlopen", lambda *a, **k: _FakeHttpResponse(body))

    matrix = embedder.embed_tokens(["hello"])[0]

    assert matrix == [[1.0, 0.0], [0.0, 1.0]], "rows are still L2-normalized"


# ---------------------------------------------------------------------------
# P1-10 - BM25 n_docs drift / negative idf
# ---------------------------------------------------------------------------


def test_p1_10_media_only_deletes_do_not_walk_n_docs_down(tmp_path):
    """The audit's reproduction: 50 text docs, then 50 media-only deletes."""
    path = Path(tmp_path) / "files" / bm25_lane.BM25_STATS_FILENAME
    texts = [f"the quick brown fox number {i}" for i in range(50)]
    bm25_lane.record_documents(path, [bm25_lane.indexable_term_counts(t) for t in texts])
    assert bm25_lane.load_stats(path)["n_docs"] == 50

    media_maps = [bm25_lane.indexable_term_counts("[Image: photo.jpg]") for _ in range(50)]
    assert all(m == {} for m in media_maps), "a bare media placeholder has no indexable terms"
    bm25_lane.forget_documents(path, media_maps)

    stats = bm25_lane.load_stats(path)
    assert stats["n_docs"] == 50, "media-only deletes must not decrement the document counter"
    assert stats["df"]["the"] == 50
    assert bm25_lane.idf(stats, "the") > 0.0


def test_p1_10_idf_is_clamped_when_df_exceeds_n_docs():
    """A sidecar already drifted by the old bug must not anti-rank the lane."""
    drifted = {"n_docs": 0, "total_len": 0, "df": {"the": 50}}
    unclamped = math.log(1.0 + (0 - 50 + 0.5) / (50 + 0.5))
    assert unclamped < 0.0, "sanity: the raw Lucene formula is NEGATIVE for this drift"

    assert bm25_lane.idf(drifted, "the") == 0.0
    query_weights = bm25_lane.bm25_query_weights({"the": 1}, drifted)
    assert query_weights == {"the": 0.0}
    assert all(weight >= 0.0 for weight in query_weights.values())
    assert bm25_lane.bm25_doc_weights({"the": 1}, drifted) == {}, "a zero-idf term contributes nothing"


def test_p1_10_real_document_deletes_still_decrement(tmp_path):
    path = Path(tmp_path) / "files" / bm25_lane.BM25_STATS_FILENAME
    bm25_lane.record_documents(path, [{"alpha": 1}, {"alpha": 1, "beta": 1}])
    bm25_lane.forget_documents(path, [{"alpha": 1}])

    stats = bm25_lane.load_stats(path)
    assert stats["n_docs"] == 1
    assert stats["df"] == {"alpha": 1, "beta": 1}


# ---------------------------------------------------------------------------
# P2-19 - vector_store parts: discarded fusion requests, page_content over-fetch
# ---------------------------------------------------------------------------


def _three_docs() -> list[dict[str, Any]]:
    return [
        {
            "id": uuid.uuid4().hex,
            "text": f"alpha beta document {i}",
            "dense": [1.0, 0.2 * i, 0.0, 0.0],
            "metadata": {"source": f"f{i}.txt"},
        }
        for i in range(3)
    ]


def test_p2_19_laned_path_does_not_build_the_fusion_requests_it_discards(tmp_path, monkeypatch):
    _hybrid_env(monkeypatch)
    rig = _HybridRig(tmp_path, _three_docs())
    built: list[bool] = []
    original = rig.store._query_requests

    def _spy(queries: Any, hybrid: bool) -> Any:
        built.append(hybrid)
        return original(queries, hybrid)

    rig.store._query_requests = _spy  # type: ignore[method-assign]

    rig.query(k=2)
    assert built == [], "the default laned path must not build the single-request fusion list"

    # Control: the legacy path (RAG_TWIN_COLLAPSE=0) still builds it, once.
    monkeypatch.setenv("RAG_TWIN_COLLAPSE", "0")
    rig.query(k=2)
    assert built == [True]


def test_p2_19_window_projection_drops_page_content_and_survivors_keep_text(tmp_path, monkeypatch):
    _hybrid_env(monkeypatch)
    docs = _three_docs()
    rig = _HybridRig(tmp_path, docs)
    spy = _SpyClient(rig.client)
    rig.store._client = spy  # type: ignore[assignment]

    out = rig.query(k=3)

    lane_requests = [req for batch in spy.queries for req in batch]
    assert lane_requests, "the hybrid query must issue per-lane requests"
    includes = [getattr(req.with_payload, "include", None) for req in lane_requests]
    assert all(isinstance(inc, list) for inc in includes)
    for include in includes:
        assert "page_content" not in include, "the 200-deep window must not transfer page_content (P2-19)"
        assert "metadata.source" in include
    # ...and the survivors still carry the real text, restored by the re-fetch.
    assert {doc.page_content for doc, _s in out} == {d["text"] for d in docs}


def test_p2_19_failed_survivor_refetch_still_restores_the_text(tmp_path, monkeypatch):
    """The window no longer carries text, so the failure path must restore it."""
    _hybrid_env(monkeypatch)
    docs = _three_docs()
    rig = _HybridRig(tmp_path, docs)
    real_retrieve = rig.client.retrieve
    full_fetches: list[int] = []

    class _FlakyClient(_SpyClient):
        def retrieve(self, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("with_payload") is True:
                full_fetches.append(1)
                raise RuntimeError("transport blip")
            return real_retrieve(*args, **kwargs)

    rig.store._client = _FlakyClient(rig.client)  # type: ignore[assignment]

    out = rig.query(k=3)

    assert full_fetches == [1], "the full survivor re-fetch was attempted exactly once"
    assert [doc.page_content for doc, _s in out] != [""] * 3
    assert {doc.page_content for doc, _s in out} == {d["text"] for d in docs}, (
        "the page_content-only fallback must restore the text the window no longer carries"
    )
