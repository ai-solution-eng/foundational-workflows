"""Regression tests for the 2026-11-20 audit wave, zone rag_system + contextualizer.

Findings pinned here (audit: documentation/Audits/AUDIT-2026-11-20.md):

* P1-8  -- the late-interaction sidecar is written BEFORE the main upsert, so a
  retried ingest failure can no longer report "complete, 0 chunks" with
  permanently late-blind points.
* P2-8  -- aretrieve propagates a FIRST-search failure (the documented
  run_agentic_retrieval contract) instead of swallowing it into an
  error_fallback that re-issues the same failing search; a failure of the loop
  machinery itself keeps the fallback.
* P2-22 -- document listings (alist_documents / alist_documents_page) scroll
  with a media-excluding payload selector and never return tier-3 base64 by
  default; include_media=True restores the old full-payload shape.
* P2-16 -- the contextualizer computes chunk positions once per run (the old
  per-chunk run.index(i) was O(n^2) per document); the numbering stays
  exactly the same.
* P2-15 -- acontextualize_docs aggregates per-call coverage counts into an
  optional stats out-param, and the ingest path surfaces partial coverage as
  an ingest warning so a half-contextualised corpus is detectable.

Run::

    pytest tests/test_remediation_rag_20261120.py -q
"""

import asyncio
import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSelectorExclude

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from multimodal_rag import late_interaction as late_lane
from multimodal_rag import rag_system
from multimodal_rag.dataset_manager import _ingest_retry_call
from multimodal_rag.rag_system import MultimodalRAG, _ingest_warnings
from multimodal_rag.utils import contextualizer
from multimodal_rag.utils.model_adapters import MultiModalEmbeddings

DIM = 4


# ---------------------------------------------------------------------------
# Stubs (house pattern: deterministic hash embedder, no endpoints)
# ---------------------------------------------------------------------------


class _StubEmbedder:
    """Deterministic hash embedder (house pattern) -- no endpoint needed."""

    allowable_modalities = ("text", "image", "video")
    model_name = "stub-embedder"
    base_url = "http://stub/v1"
    url_remote = "http://stub"
    api_key = ""
    embedding_dim = None
    mm_processor_kwargs: ClassVar[dict[str, Any]] = {}
    chunk_size = 2048
    chunk_overlap = 0
    text_splitter = None
    code_chunk_size = 1200
    code_chunk_overlap = 0
    code_text_splitter = None

    def __init__(self) -> None:
        self.model = MultiModalEmbeddings(self)
        self.model.aembed_documents = self._aembed_documents  # type: ignore[method-assign, assignment]
        self.model.aembed_query = self._aembed_query  # type: ignore[method-assign, assignment]
        self.model.embed_query = self._embed_query  # type: ignore[method-assign, assignment]

    def remote(self) -> None:
        """No-op stand-in for the real model's remote-mode switch."""

    @staticmethod
    def _vec(text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        return [float(b) / 255.0 for b in h[:DIM]]

    async def _aembed_documents(self, docs: Any) -> list[list[float]]:
        return [self._vec(d if isinstance(d, str) else (d.get("text") or "")) for d in docs]

    async def _aembed_query(self, query: Any) -> list[float]:
        text = query if isinstance(query, str) else (query.get("text") if isinstance(query, dict) else "") or ""
        return self._vec(text)

    def _embed_query(self, query: Any) -> list[float]:
        text = query if isinstance(query, str) else (query.get("text") if isinstance(query, dict) else "") or ""
        return self._vec(text)


class _FakeTokenEmbedder:
    """Two unit token vectors per text, dim DIM -- the TokenEmbedder protocol."""

    def __init__(self, dim: int = DIM, tokens: int = 2) -> None:
        self.dim = dim
        self.tokens = tokens
        self.calls: list[list[str]] = []

    def embed_tokens(self, texts: list[str]) -> list[list[list[float]]]:
        self.calls.append(list(texts))
        out: list[list[list[float]]] = []
        for index, _text in enumerate(texts):
            rows = []
            for token in range(self.tokens):
                row = [0.0] * self.dim
                row[(index + token) % self.dim] = 1.0
                rows.append(row)
            out.append(rows)
        return out


def _chat_reply(content: str) -> Any:
    """Minimal chat-completion response object carrying *content*."""

    class _Message:
        def __init__(self) -> None:
            self.content = content

    class _Choice:
        def __init__(self) -> None:
            self.message = _Message()

    class _Response:
        def __init__(self) -> None:
            self.choices = [_Choice()]

    return _Response()


class _ScriptedVLM:
    """Contextualizer chat stub: pops the next scripted outcome per call."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.prompts: list[str] = []

    async def llm_async_chat_function_call(self, messages: Any, **kwargs: Any) -> Any:
        self.prompts.append(messages[-1]["content"])
        outcome = self.script.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return _chat_reply(outcome)


class _FailingVLM:
    """Contextualizer chat stub whose every call fails (a VLM outage)."""

    async def llm_async_chat_function_call(self, messages: Any, **kwargs: Any) -> Any:
        raise RuntimeError("vlm endpoint down")


class _LateRig:
    """A real local-Qdrant store + RAG with a real per-dataset state file."""

    def __init__(self, tmp_path: Path, late: dict[str, Any] | None) -> None:
        self.coll = "remediation_rag_20261120"
        self.dataset_dir = tmp_path / "ds"
        files_dir = self.dataset_dir / "files"
        files_dir.mkdir(parents=True, exist_ok=True)
        self.late_state_path = self.dataset_dir / late_lane.LATE_STATE_FILENAME
        if late is not None:
            late_lane.write_late_state(self.dataset_dir, late)
        self.emb = _StubEmbedder()
        self.client = QdrantClient(":memory:")
        self.store = MultimodalRAG._build_qdrant_vector_store(
            embedding=self.emb.model,
            client=self.client,
            collection_name=self.coll,
            bm25_stats_path=str(files_dir / ".bm25_stats.json"),
            late_state_path=str(self.late_state_path),
        )
        self.rag = MultimodalRAG(embedder=self.emb, vector_store=self.store, preprocess=False)  # type: ignore[arg-type]

    def all_ids(self, collection: str) -> list[str]:
        ids: list[str] = []
        offset: Any = None
        while True:
            points, offset = self.client.scroll(collection, limit=100, offset=offset, with_payload=False)
            ids.extend(str(p.id) for p in points)
            if offset is None:
                break
        return ids


# ---------------------------------------------------------------------------
# P1-8 -- sidecar written before the main upsert
# ---------------------------------------------------------------------------


def test_p1_8_sidecar_blip_retry_reports_complete_chunks_with_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sidecar write blip on attempt 1 must yield a full clean retry.

    Pre-fix, the main upsert ran first, so the retry dedup-skipped the
    identical content and the ingest reported "complete, 0 chunks" with the
    stored points late-blind.  Post-fix the sidecar write precedes the main
    upsert: attempt 1 strands nothing, attempt 2 writes everything.
    """
    rig = _LateRig(tmp_path, late={"enabled": True, "token_dim": DIM})
    token_embedder = _FakeTokenEmbedder()
    monkeypatch.setattr(late_lane, "resolve_token_embedder", lambda config=None: token_embedder)

    docs = [
        {"text": "alpha widgets text", "source": "/docs/a.md", "page": 1, "chunk_index": 0},
        {"text": "beta sprockets text", "source": "/docs/b.md", "page": 1, "chunk_index": 0},
    ]
    side_name = f"{rig.coll}__late"
    upsert_order: list[str] = []
    real_upsert = rig.client.upsert

    def flaky_upsert(collection_name: Any = None, points: Any = None, **kw: Any) -> Any:
        upsert_order.append(str(collection_name))
        if collection_name == side_name and upsert_order.count(side_name) == 1:
            raise ConnectionError("sidecar transport blip")
        return real_upsert(collection_name=collection_name, points=points, **kw)

    monkeypatch.setattr(rig.client, "upsert", flaky_upsert)

    def ingest() -> list[str]:
        return asyncio.run(rig.rag.aadd_to_vector_store([dict(d) for d in docs]))

    ids = _ingest_retry_call(ingest, max_attempts=2, base_delay=0.01, connection_delay=0.01)

    assert upsert_order[0] == side_name, "the sidecar write must precede the main upsert (P1-8)"
    assert len(ids) == len(docs), "the retried ingest must report the real chunk count, not 0"
    assert sorted(rig.all_ids(rig.coll)) == sorted(ids), "every reported chunk is stored in the main collection"
    stored = rig.client.retrieve(side_name, ids=ids, with_vectors=False, with_payload=True)
    assert {str(p.id) for p in stored} == set(ids), "every stored main point has its sidecar token matrix"
    assert len(token_embedder.calls) == 2, "the token embedder ran once per ingest attempt"


def test_p1_8_fail_closed_hook_leaves_the_main_collection_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the sidecar first, a fail-closed hook raise stores nothing at all.

    The old ordering stored the main points and THEN raised, which is the
    late-blind state the fail-closed contract exists to prevent.
    """
    rig = _LateRig(tmp_path, late={"enabled": True, "token_dim": DIM})
    monkeypatch.setattr(late_lane, "resolve_token_embedder", lambda config=None: late_lane.UnconfiguredTokenEmbedder())

    docs = [{"text": "alpha widgets text", "source": "/docs/a.md", "page": 1, "chunk_index": 0}]
    with pytest.raises(late_lane.LateInteractionUnavailable):
        asyncio.run(rig.rag.aadd_to_vector_store([dict(d) for d in docs], deduplicate=False))

    assert rig.all_ids(rig.coll) == [], "sidecar-first: nothing may be stored when the hook fails closed"


# ---------------------------------------------------------------------------
# P2-8 -- aretrieve's first-search error propagates; no doubled search
# ---------------------------------------------------------------------------


def test_p2_8_first_search_failure_propagates_and_is_not_doubled(monkeypatch: pytest.MonkeyPatch) -> None:
    rag = MultimodalRAG(embedder=_StubEmbedder(), preprocess=False)  # type: ignore[arg-type]
    calls = {"n": 0}

    async def failing_search(*args: Any, **kwargs: Any) -> list[tuple[Any, float]]:
        calls["n"] += 1
        raise RuntimeError("search endpoint down")

    monkeypatch.setattr(rag, "_aretrieve_once", failing_search)

    async def judge(query: str, results: Any) -> dict[str, Any]:
        return {"sufficient": True}

    with pytest.raises(RuntimeError, match="search endpoint down"):
        asyncio.run(
            rag.aretrieve(
                "widgets",
                documents=[{"text": "alpha doc", "source": "/a.md"}, {"text": "beta doc", "source": "/b.md"}],
                top_k=2,
                agentic=True,
                agentic_config={"judge_fn": judge},
            )
        )
    assert calls["n"] == 1, "the failing search must not be re-issued by an error_fallback (P2-8)"


def test_p2_8_loop_machinery_failure_keeps_the_error_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bug in the loop machinery (not a search failure) keeps the safety net."""

    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("a bug in the loop")

    monkeypatch.setattr(rag_system, "run_agentic_retrieval", boom)
    rag = MultimodalRAG(embedder=_StubEmbedder(), preprocess=False)  # type: ignore[arg-type]

    async def judge(query: str, results: Any) -> dict[str, Any]:
        return {"sufficient": True}

    out = asyncio.run(
        rag.aretrieve(
            "widgets",
            documents=[{"text": "alpha doc", "source": "/a.md"}, {"text": "beta doc", "source": "/b.md"}],
            top_k=2,
            agentic=True,
            agentic_config={"judge_fn": judge},
        )
    )
    assert out[0][0]["_agentic"]["stop_reason"] == "error_fallback"


# ---------------------------------------------------------------------------
# P2-22 -- document listings must not ship tier-3 media
# ---------------------------------------------------------------------------


def test_p2_22_qdrant_listings_scroll_with_a_media_excluding_selector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _LateRig(tmp_path, late=None)
    big = "data:image/png;base64," + "A" * 4096
    docs = [{"text": f"real text {i}", "source": f"/docs/{i}.pdf", "image": [big]} for i in range(3)]
    asyncio.run(rig.rag.aadd_to_vector_store(docs, deduplicate=False))

    seen: dict[str, Any] = {}
    real_scroll = rig.client.scroll

    def spy_scroll(collection_name: Any = None, **kw: Any) -> Any:
        seen["with_payload"] = kw.get("with_payload")
        return real_scroll(collection_name=collection_name, **kw)

    monkeypatch.setattr(rig.client, "scroll", spy_scroll)

    out = asyncio.run(rig.rag.alist_documents(limit=10))
    assert isinstance(seen["with_payload"], PayloadSelectorExclude), (
        "listings must scroll with an exclude selector, not with_payload=True (P2-22)"
    )
    assert set(seen["with_payload"].exclude) == {"metadata.image", "metadata.video", "metadata.audio"}
    assert out, "the listing still returns rows"
    for _id, meta in out:
        assert not meta.get("image"), "tier-3 base64 must not ship in a listing"
        assert meta.get("source"), "light metadata survives the strip"

    page = asyncio.run(rig.rag.alist_documents_page(limit=2))
    assert page["next_cursor"] is not None, "pagination still works after the selector change"
    assert all(not m.get("image") for _i, m in page["documents"])
    page2 = asyncio.run(rig.rag.alist_documents_page(limit=5, cursor=page["next_cursor"]))
    assert page2["documents"], "the cursor still resumes on the next page"

    full = asyncio.run(rig.rag.alist_documents(limit=10, include_media=True))
    assert any(m.get("image") == [big] for _i, m in full), "include_media=True restores the full payload"
    assert seen["with_payload"] is True, "include_media=True scrolls with the old with_payload=True shape"


def test_p2_22_in_memory_listing_strips_media_too(monkeypatch: pytest.MonkeyPatch) -> None:
    from multimodal_rag.vector_store import Document

    rag = MultimodalRAG(embedder=_StubEmbedder(), preprocess=False)  # type: ignore[arg-type]
    big = "data:image/png;base64," + "A" * 2048
    doc = Document(page_content="hello", metadata={"source": "/a.pdf", "image": [big]})

    class _FakeMemStore:
        def __init__(self) -> None:
            self.store = {"id-1": {"document": doc}}

    monkeypatch.setattr(rag, "vector_store", _FakeMemStore())

    out = asyncio.run(rag.alist_documents(limit=10))
    assert out[0][0] == "id-1"
    assert "image" not in out[0][1], "tier-3 base64 must not ship in an in-memory listing either"
    assert out[0][1]["source"] == "/a.pdf"
    assert out[0][1]["text"] == "hello"

    full = asyncio.run(rag.alist_documents(limit=10, include_media=True))
    assert full[0][1]["image"] == [big], "include_media=True restores the media keys"


# ---------------------------------------------------------------------------
# P2-16 -- chunk positions precomputed, numbering unchanged
# ---------------------------------------------------------------------------


def test_p2_16_chunk_numbering_unchanged_with_positions_precomputed() -> None:
    vlm = _ScriptedVLM([f"ctx-{i}" for i in range(63)])
    docs = (
        [{"text": f"chunk {i}", "source": "/big.pdf"} for i in range(60)]
        + [{"text": "[Image: x.jpg]", "image": ["file:///x.jpg"]}]  # skipped: no real text
        + [{"text": f"tail {i}", "source": "/small.md"} for i in range(3)]
    )
    out = asyncio.run(contextualizer.acontextualize_docs(docs, vlm))

    assert len(vlm.prompts) == 63, "one context call per eligible chunk"
    big_ks: list[int] = []
    small_ks: list[int] = []
    for prompt in vlm.prompts:
        m = re.search(r"Chunk (\d+) of (\d+)\.", prompt)
        assert m is not None, f"prompt lost its position line: {prompt!r}"
        if "Document: big.pdf" in prompt:
            assert m.group(2) == "60"
            big_ks.append(int(m.group(1)))
        else:
            assert "Document: small.md" in prompt
            assert m.group(2) == "3"
            small_ks.append(int(m.group(1)))
    assert sorted(big_ks) == list(range(1, 61)), "per-chunk positions must be exactly 1..N in producer order"
    assert sorted(small_ks) == [1, 2, 3], "numbering restarts per document run"

    for i in range(60):
        assert out[i]["text"].startswith(contextualizer.DOC_CONTEXT_MARKER)
        assert out[i][contextualizer.CONTEXTUALIZED_META_KEY] is True
    assert out[60][contextualizer.CONTEXTUALIZED_META_KEY] is False, "the skipped doc is stamped False, untouched"
    assert out[60]["text"] == "[Image: x.jpg]"
    for i in range(61, 64):
        assert out[i]["text"].startswith(contextualizer.DOC_CONTEXT_MARKER)

    # Mechanism guard: the O(n^2) per-chunk scan must not come back.
    src = Path(contextualizer.__file__).read_text(encoding="utf-8")
    assert "run.index(" not in src, "run.index(i) re-introduced the O(n^2) scan (P2-16)"


# ---------------------------------------------------------------------------
# P2-15 -- coverage counts visible
# ---------------------------------------------------------------------------


def test_p2_15_coverage_counts_are_aggregated_into_the_stats_outparam() -> None:
    vlm = _ScriptedVLM(["ctx-one", "ctx-two", RuntimeError("vlm down"), ""])  # last: empty completion
    docs = [
        {"text": "real text one", "source": "/a.md"},
        {"text": "real text two", "source": "/b.md"},
        {"text": "real text three", "source": "/c.md"},
        {"text": "real text four", "source": "/d.md"},
        {"text": "[Image: x.jpg]", "image": ["file:///x.jpg"]},  # skipped: no real text
        {"text": "memory body", "memory_kind": "episodic", "source": "/mem.md"},  # skipped: memory
    ]
    stats: dict[str, int] = {}
    out = asyncio.run(contextualizer.acontextualize_docs(docs, vlm, stats=stats))

    assert stats == {
        "contextualized": 2,
        "context_failed": 1,
        "context_empty": 1,
        "context_skipped": 2,
        "context_eligible": 4,
    }
    assert out[0]["text"].startswith(contextualizer.DOC_CONTEXT_MARKER)
    assert out[2][contextualizer.CONTEXTUALIZED_META_KEY] is False, "a failed chunk stores plain"
    assert out[2]["text"] == "real text three", "a failed chunk keeps its own text"
    assert out[3][contextualizer.CONTEXTUALIZED_META_KEY] is False, "an empty completion stores plain"


def test_p2_15_stats_untouched_when_the_feature_is_off() -> None:
    doc = {"text": "t", "source": "/a.md"}
    stats: dict[str, int] = {}
    out = asyncio.run(contextualizer.acontextualize_docs([doc], None, stats=stats))
    assert out[0] is doc, "no VLM: the input list is returned untouched (the module's third gate)"
    assert contextualizer.CONTEXTUALIZED_META_KEY not in out[0]
    assert stats == {}, "feature off must stay distinguishable from 'nothing survived'"


def test_p2_15_partial_contextual_coverage_surfaces_an_ingest_warning() -> None:
    rag = MultimodalRAG(  # type: ignore[call-arg]
        embedder=_StubEmbedder(), preprocess=False, vlm=_FailingVLM(), contextualize=True
    )
    docs = [
        {"text": "real text one", "source": "/a.md"},
        {"text": "real text two", "source": "/b.md"},
    ]
    bucket: list[str] = []
    token = _ingest_warnings.set(bucket)
    try:
        ids = asyncio.run(rag.aadd_to_vector_store([dict(d) for d in docs]))
    finally:
        _ingest_warnings.reset(token)

    assert len(ids) == 2, "the ingest itself still succeeds (fail-open per chunk)"
    assert any("Contextualisation coverage" in w and "PARTIALLY contextualized" in w for w in bucket), (
        f"the partial-coverage summary is missing from the ingest warnings: {bucket}"
    )


def test_p2_15_full_coverage_records_no_warning() -> None:
    rag = MultimodalRAG(  # type: ignore[call-arg]
        embedder=_StubEmbedder(), preprocess=False, vlm=_ScriptedVLM(["ctx-one", "ctx-two"]), contextualize=True
    )
    docs = [
        {"text": "real text one", "source": "/a.md"},
        {"text": "real text two", "source": "/b.md"},
    ]
    bucket: list[str] = []
    token = _ingest_warnings.set(bucket)
    try:
        asyncio.run(rag.aadd_to_vector_store([dict(d) for d in docs]))
    finally:
        _ingest_warnings.reset(token)

    assert not any("Contextualisation coverage" in w for w in bucket), (
        "a fully covered ingest must not raise the coverage warning"
    )
