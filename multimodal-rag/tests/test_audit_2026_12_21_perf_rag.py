"""Audit 2026-12-21 — fix-rag zone regression tests (perf + security/feature).

Covers the changes in this zone:
* perf H2 — memory-synthesis apply batches cards into few ingest calls while
  preserving per-card coverage/deletion accounting and per-chunk fallback.
* perf H1 — consumer batch embed/files helper maps stored ids back per file and
  falls back to per-file calls on a batch failure.
* perf M6 — bounded concurrent VLM/ASR calls (MODEL_VLM_MAX_CONCURRENCY).
* perf M3 — producer-sized image data URLs skip the second decode/re-encode.
* feat — unknown dataset PATCH keys are rejected with ValueError.
* Qdrant API key support (QDRANT_API_KEY).
* EMBED_BATCHER_TOKEN on the /embed server and the shared-batcher client.
* keep_point_ids on aretrieve keeps the private _point_id key only when asked.
"""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from multimodal_rag import memory_synthesis
from multimodal_rag.dataset_manager import DatasetManager, _batch_embed_files
from multimodal_rag.rag_system import MultimodalRAG, _describe_doc, _transcribe_media

# ---------------------------------------------------------------------------
# perf H2 — batched apply_synthesis
# ---------------------------------------------------------------------------


def _card(index: int, source_ids: list[str] | None = None) -> dict:
    return memory_synthesis.build_merged_record(
        text=f"merged card {index}",
        project="proj",
        merged_from_ids=source_ids or [f"src{index}"],
        memory_ts="2026-12-21T00:00:00+00:00",
        pass_id="pass1",
    )


class _OldDM:
    """Legacy per-card manager: add_documents has no return_report param."""

    def __init__(self, skip: set[tuple[str, ...]] | None = None) -> None:
        self.calls: list[list[dict]] = []
        self.added: list[dict] = []
        self.deleted: list[str] = []
        self._n = 0
        self.skip = skip or set()

    def _store_one(self, doc: dict) -> list[str]:
        key = tuple(doc.get("merged_from_ids") or [])
        if key in self.skip:
            return []
        self._n += 1
        self.added.append(doc)
        return [f"new-{self._n}"]

    def add_documents(self, dataset: str, documents: list[dict]) -> list[str]:
        self.calls.append(list(documents))
        return [pid for doc in documents for pid in self._store_one(doc)]

    def delete_documents(self, dataset: str, ids: list[str]) -> int:
        self.deleted.extend(ids)
        return len(ids)


class _NewDM(_OldDM):
    """Reporting manager: accepts return_report and maps ids per input doc."""

    def __init__(self, skip: set[tuple[str, ...]] | None = None, fail_batch_once: bool = False) -> None:
        super().__init__(skip=skip)
        self.fail_batch_once = fail_batch_once

    def add_documents(self, dataset: str, documents: list[dict], *, return_report: bool = False) -> Any:
        self.calls.append(list(documents))
        if self.fail_batch_once and len(documents) > 1:
            self.fail_batch_once = False
            raise RuntimeError("chunk boom")
        ids: list[str] = []
        per: list[list[str]] = []
        for doc in documents:
            stored = self._store_one(doc)
            ids.extend(stored)
            per.append(stored)
        if return_report:
            return {"ids": ids, "per_document": per}
        return ids


def test_apply_synthesis_batches_cards_with_identical_accounting() -> None:
    n = 70
    additions = [_card(i) for i in range(n)]
    deletions = [f"src{i}" for i in range(n)]
    old_dm, new_dm = _OldDM(), _NewDM()
    old = memory_synthesis.apply_synthesis(old_dm, "mem", additions=additions, deletions=deletions, dry_run=False)
    new = memory_synthesis.apply_synthesis(new_dm, "mem", additions=additions, deletions=deletions, dry_run=False)
    # 70 cards -> 3 add_documents calls (32 + 32 + 6), not 70.
    assert len(new_dm.calls) == 3
    assert len(old_dm.calls) == n
    assert [len(call) for call in new_dm.calls] == [32, 32, 6]
    assert new["added_ids"] == old["added_ids"]
    assert new["deleted"] == old["deleted"] == n
    assert new["skipped_uncovered"] == old["skipped_uncovered"] == []
    assert new["errors"] == old["errors"] == []


def test_apply_synthesis_partial_dedup_keeps_exactly_the_skipped_sources() -> None:
    additions = [_card(i) for i in range(40)]
    deletions = [f"src{i}" for i in range(40)]
    skip = {("src5",), ("src33",)}
    old_dm, new_dm = _OldDM(skip=skip), _NewDM(skip=skip)
    old = memory_synthesis.apply_synthesis(old_dm, "mem", additions=additions, deletions=deletions, dry_run=False)
    new = memory_synthesis.apply_synthesis(new_dm, "mem", additions=additions, deletions=deletions, dry_run=False)
    assert len(new_dm.calls) == 2
    assert new["added_ids"] == old["added_ids"]
    assert new["deleted"] == old["deleted"] == 38
    assert new["skipped_uncovered"] == old["skipped_uncovered"]
    assert set(new["skipped_uncovered"]) == {"src5", "src33"}
    assert set(new_dm.deleted) == set(deletions) - {"src5", "src33"}  # only covered sources deleted
    assert "src5" not in new_dm.deleted and "src33" not in new_dm.deleted


def test_apply_synthesis_failed_chunk_falls_back_per_card_for_that_chunk() -> None:
    additions = [_card(i) for i in range(40)]
    deletions = [f"src{i}" for i in range(40)]
    old_dm, new_dm = _OldDM(), _NewDM(fail_batch_once=True)
    old = memory_synthesis.apply_synthesis(old_dm, "mem", additions=additions, deletions=deletions, dry_run=False)
    new = memory_synthesis.apply_synthesis(new_dm, "mem", additions=additions, deletions=deletions, dry_run=False)
    # 1 failed chunk attempt + 32 per-card retries for that chunk + 8-card chunk.
    assert len(new_dm.calls) == 1 + 32 + 1
    assert new["added_ids"] == old["added_ids"]
    assert new["deleted"] == old["deleted"] == 40
    assert new["errors"] == old["errors"] == []


def test_add_documents_report_maps_ids_per_document_for_memory_cards(base_path: str, embedder: Any, monkeypatch) -> None:
    dm = DatasetManager(base_path=base_path, qdrant_host="", embedder=embedder)
    dm.create_dataset("mem")
    dm.update_dataset("mem", {"contextual": True})
    # Memory cards are skipped by the contextualizer, so the exact Qdrant
    # before/after coverage scans must not be paid for them.
    def _no_counts(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("contextual coverage counts must be skipped for memory_kind docs")

    monkeypatch.setattr(DatasetManager, "_contextual_counts", _no_counts)
    # Keep this test hermetic: the real ingest path touches the BM25 sidecar,
    # whose SIGTERM hook registration is process-global and unrelated here.
    monkeypatch.setattr("multimodal_rag.rag_system._bm25_ingest_context", lambda _vs: None)
    cards = [_card(i) for i in range(3)]
    report = dm.add_documents("mem", cards, return_report=True)
    assert isinstance(report, dict)
    assert len(report["ids"]) == 3
    assert len(report["per_document"]) == 3
    assert all(len(entry) == 1 for entry in report["per_document"])
    assert [pid for entry in report["per_document"] for pid in entry] == report["ids"]


def test_aadd_to_vector_store_report_maps_twins_to_parent_origin_and_leaks_nothing() -> None:
    """The real ingest path maps a parent AND its twin to the same input doc."""
    from multimodal_rag.utils.model_adapters import MultiModalEmbeddings

    class _Emb:
        allowable_modalities: tuple[str, ...] = ("text", "image", "video")
        model_name = "stub-embedder"
        base_url = "http://stub/v1"
        mm_processor_kwargs: ClassVar[dict[str, Any]] = {}
        chunk_size = 2048
        chunk_overlap = 0
        text_splitter = None

        def __init__(self) -> None:
            self.model = MultiModalEmbeddings(self)

            async def _aembed(docs: Any) -> list[list[float]]:
                return [[float(len(str(d))) / 100.0, 0.5] for d in docs]

            self.model.aembed_documents = _aembed  # type: ignore[assignment]

    rag = MultimodalRAG(embedder=_Emb(), vector_store=None)  # type: ignore[arg-type]
    # In-memory store: no BM25 sidecar work is under test here.
    img = "data:image/png;base64," + base64.b64encode(b"img").decode()
    docs = [
        {"text": "[Image: x]\n[Image description]: a red car", "image": img, "source": "/tmp/x.jpg"},
        {"text": "plain text document", "source": "/tmp/y.txt"},
    ]
    report = asyncio.run(rag.aadd_to_vector_store(docs, deduplicate=False, return_report=True))
    assert isinstance(report, dict)
    assert len(report["per_document"]) == 2
    assert len(report["per_document"][0]) == 2, "parent + caption twin both map to input doc 0"
    assert len(report["per_document"][1]) == 1
    flat = [pid for entry in report["per_document"] for pid in entry]
    assert sorted(flat) == sorted(report["ids"]), "every stored id maps to exactly one input doc"
    # The private origin marker must never reach stored metadata, and the
    # per-document mapping must point at the right source.
    store = rag.vector_store.store  # type: ignore[union-attr]
    for pid in report["per_document"][0]:
        assert store[pid]["document"].metadata["source"] == "/tmp/x.jpg"
    for pid in report["per_document"][1]:
        assert store[pid]["document"].metadata["source"] == "/tmp/y.txt"
    for entry in store.values():
        meta = entry["document"].metadata
        assert "_ingest_origin" not in meta and "_tier3_ready" not in meta


# ---------------------------------------------------------------------------
# perf M6 — bounded VLM/ASR concurrency
# ---------------------------------------------------------------------------


def test_vlm_max_concurrency_env_parsing(monkeypatch) -> None:
    from multimodal_rag.rag_system import _vlm_max_concurrency

    monkeypatch.delenv("MODEL_VLM_MAX_CONCURRENCY", raising=False)
    assert _vlm_max_concurrency() == 8
    monkeypatch.setenv("MODEL_VLM_MAX_CONCURRENCY", "3")
    assert _vlm_max_concurrency() == 3
    monkeypatch.setenv("MODEL_VLM_MAX_CONCURRENCY", "0")
    assert _vlm_max_concurrency() == 1, "values < 1 clamp to 1"
    monkeypatch.setenv("MODEL_VLM_MAX_CONCURRENCY", "nope")
    assert _vlm_max_concurrency() == 8


class _SlowVLM:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0

    async def llm_async_chat_function_call(self, messages: Any) -> Any:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.02)
        self.active -= 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="caption"))])


def test_describe_doc_is_bounded_by_vlm_semaphore(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_VLM_MAX_CONCURRENCY", "2")
    vlm = _SlowVLM()

    async def _run() -> None:
        await asyncio.gather(*[_describe_doc({"text": f"doc {i}"}, None, vlm, "sys") for i in range(6)])

    asyncio.run(_run())
    assert vlm.max_active == 2


class _SlowASR:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0

    async def asr_async_function_call(self, file: Any) -> Any:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.02)
        self.active -= 1
        return SimpleNamespace(text="transcript")


def test_transcribe_media_is_bounded_by_vlm_semaphore(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_VLM_MAX_CONCURRENCY", "2")
    asr = _SlowASR()
    url = "data:audio/mpeg;base64," + base64.b64encode(b"abc").decode()

    async def _run() -> None:
        await asyncio.gather(*[_transcribe_media(url, asr) for _ in range(5)])

    asyncio.run(_run())
    assert asr.max_active == 2


# ---------------------------------------------------------------------------
# perf M3 — producer-sized image data URLs skip the second decode/encode
# ---------------------------------------------------------------------------


def _rag_for_resize(max_px: int) -> tuple[MultimodalRAG, list[tuple[Any, ...]]]:
    calls: list[tuple[Any, ...]] = []

    def _fake_resize(raw: bytes, mime: str, max_pixels: int) -> bytes:
        calls.append((raw, mime, max_pixels))
        return b"RESIZED"

    rag = MultimodalRAG.__new__(MultimodalRAG)
    rag.embedder = SimpleNamespace(mm_processor_kwargs={"max_pixels": max_px, "fps": 1.0}, chunk_size=64)
    rag.embed = SimpleNamespace(input_conversion=SimpleNamespace(_resize_image=_fake_resize))
    return rag, calls


DATA_URL = "data:image/png;base64," + base64.b64encode(b"ORIGINAL").decode()


def test_tier3_ready_data_url_skips_second_resize_and_marker_is_stripped() -> None:
    rag, calls = _rag_for_resize(720 * 720)
    out = rag._resize_media_in_docs([{"text": "t", "image": DATA_URL, "_tier3_ready": True}])
    assert calls == [], "producer-sized image must not be decoded/PIL-re-encoded again"
    assert out[0]["image"] == DATA_URL
    assert "_tier3_ready" not in out[0]
    # And the marker can never leak into a stored payload.
    docs = MultimodalRAG._to_documents([{"text": "t", "_tier3_ready": True}])
    assert "_tier3_ready" not in docs[0].metadata


def test_unflagged_data_url_still_resizes() -> None:
    rag, calls = _rag_for_resize(720 * 720)
    out = rag._resize_media_in_docs([{"text": "t", "image": DATA_URL}])
    assert len(calls) == 1
    assert out[0]["image"] == "data:image/png;base64," + base64.b64encode(b"RESIZED").decode()


def test_marker_stripped_even_when_max_pixels_is_zero() -> None:
    rag, calls = _rag_for_resize(0)
    out = rag._resize_media_in_docs([{"text": "t", "image": DATA_URL, "_tier3_ready": True}])
    assert calls == []
    assert out[0]["image"] == DATA_URL and "_tier3_ready" not in out[0]


# ---------------------------------------------------------------------------
# feat — unknown PATCH keys rejected
# ---------------------------------------------------------------------------


def test_update_dataset_rejects_unknown_keys(base_path: str, embedder: Any) -> None:
    dm = DatasetManager(base_path=base_path, qdrant_host="", embedder=embedder)
    dm.create_dataset("patched")
    with pytest.raises(ValueError, match="contextul"):
        dm.update_dataset("patched", {"contextul": True})
    # A typo must not have written anything.
    assert dm._read_meta("patched").get("contextul") is None
    # Known keys still work.
    dm.update_dataset("patched", {"description": "new description"})
    assert dm._read_meta("patched")["description"] == "new description"


# ---------------------------------------------------------------------------
# Qdrant API key
# ---------------------------------------------------------------------------


def test_qdrant_client_passes_api_key_only_when_set(monkeypatch) -> None:
    import qdrant_client

    captured: list[dict[str, Any]] = []

    class _RecordingClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)
            raise RuntimeError("stop-after-construct")

    monkeypatch.setattr(qdrant_client, "QdrantClient", _RecordingClient)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="stop-after-construct"):
        MultimodalRAG._build_qdrant_vector_store(embedding=SimpleNamespace(embed_query=lambda _q: [0.0]), qdrant_host="qdrant", qdrant_port=6333)
    assert captured[0]["api_key"] is None

    monkeypatch.setenv("QDRANT_API_KEY", "  secret-key  ")
    with pytest.raises(RuntimeError, match="stop-after-construct"):
        MultimodalRAG._build_qdrant_vector_store(embedding=SimpleNamespace(embed_query=lambda _q: [0.0]), qdrant_host="qdrant", qdrant_port=6333)
    assert captured[1]["api_key"] == "secret-key"


# ---------------------------------------------------------------------------
# EMBED_BATCHER_TOKEN
# ---------------------------------------------------------------------------


class _FakeBatcher:
    async def submit(self, text: str) -> list[float]:
        return [0.25, 0.75]


def test_embed_batcher_requires_token_when_configured(monkeypatch) -> None:
    from fastapi import HTTPException

    from multimodal_rag import embed_batcher as eb

    monkeypatch.setenv("EMBED_BATCHER_TOKEN", "s3cret")
    monkeypatch.setattr(eb._state, "batcher", _FakeBatcher())
    monkeypatch.setattr(eb._state, "error", None)
    monkeypatch.setattr(eb._state, "model_name", "m-token-test")
    eb._query_vec_cache.clear()
    req = eb.EmbedRequest(text="token-test-one")

    async def _run() -> None:
        with pytest.raises(HTTPException) as excinfo:
            await eb.embed(req, SimpleNamespace(headers={}))
        assert excinfo.value.status_code == 401
        with pytest.raises(HTTPException) as excinfo2:
            await eb.embed(req, SimpleNamespace(headers={"x-embed-batcher-token": "wrong"}))
        assert excinfo2.value.status_code == 401
        ok = await eb.embed(req, SimpleNamespace(headers={"x-embed-batcher-token": "s3cret"}))
        assert ok["embedding"] == [0.25, 0.75]

    asyncio.run(_run())
    eb._query_vec_cache.clear()


def test_embed_batcher_open_when_token_unset(monkeypatch) -> None:
    from multimodal_rag import embed_batcher as eb

    monkeypatch.delenv("EMBED_BATCHER_TOKEN", raising=False)
    monkeypatch.setattr(eb._state, "batcher", _FakeBatcher())
    monkeypatch.setattr(eb._state, "error", None)
    monkeypatch.setattr(eb._state, "model_name", "m-open-test")
    eb._query_vec_cache.clear()
    ok = asyncio.run(eb.embed(eb.EmbedRequest(text="open-one"), SimpleNamespace(headers={})))
    assert ok["embedding"] == [0.25, 0.75]
    eb._query_vec_cache.clear()


def test_shared_batcher_client_sends_token_header_when_configured(monkeypatch) -> None:
    from multimodal_rag.utils.model_adapters import MultiModalEmbeddings

    posted: list[dict[str, Any]] = []

    class _Resp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"embedding": [0.5]}

    class _Client:
        async def post(self, url: str, json: Any = None, headers: Any = None) -> _Resp:
            posted.append({"url": url, "json": json, "headers": headers})
            return _Resp()

    emb = MultiModalEmbeddings.__new__(MultiModalEmbeddings)
    emb._batch_url = "http://batcher:8002/embed"
    emb._batch_http_client = lambda: _Client()  # type: ignore[method-assign]

    monkeypatch.setenv("EMBED_BATCHER_TOKEN", "tok-123")
    assert asyncio.run(emb._aembed_query_remote("hello")) == [0.5]
    assert posted[0]["headers"] == {"X-Embed-Batcher-Token": "tok-123"}

    monkeypatch.delenv("EMBED_BATCHER_TOKEN", raising=False)
    assert asyncio.run(emb._aembed_query_remote("hello")) == [0.5]
    assert posted[1]["headers"] is None


# ---------------------------------------------------------------------------
# perf H1 — consumer batch helper
# ---------------------------------------------------------------------------


def _files(n: int) -> list[tuple[str, int, str, str, str]]:
    return [(f"f{i}", 2, "pdf", f"hash{i}", f"/stored/f{i}") for i in range(n)]


class _ReportingRAG:
    def __init__(self) -> None:
        self.calls: list[list[Any]] = []

    def add_to_vector_store(self, docs: list[Any], dataset_lifetime: Any = None, return_report: bool = False) -> Any:
        self.calls.append(list(docs))
        if not return_report:
            return [f"id-{d['tag']}" for d in docs]
        ids: list[str] = []
        per: list[list[str]] = []
        for d in docs:
            tag = d["tag"]
            if tag == "f1b":
                per.append([])  # dropped / dedup-skipped document
                continue
            stored = [f"id-{tag}"] + ([f"twin-{tag}"] if tag == "f0a" else [])
            ids.extend(stored)
            per.append(stored)
        return {"ids": ids, "per_document": per}


def test_batch_embed_files_one_call_and_exact_per_file_mapping() -> None:
    rag = _ReportingRAG()
    docs = [{"tag": "f0a"}, {"tag": "f0b"}, {"tag": "f1a"}, {"tag": "f1b"}, {"tag": "f2a"}]
    records: list[tuple[str, str, str, str, list[str], str | None]] = []

    def _record(fname, file_type, content_hash, stored_path, ids, err):
        records.append((fname, file_type, content_hash, stored_path, list(ids), err))

    _batch_embed_files(rag, "ds", docs, _files(3)[:2] + [("f2", 1, "pdf", "hash2", "/stored/f2")], None, _record)
    assert len(rag.calls) == 1, "all files' docs must ride ONE add_to_vector_store call"
    assert [len(c) for c in rag.calls] == [5]
    assert records == [
        ("f0", "pdf", "hash0", "/stored/f0", ["id-f0a", "twin-f0a", "id-f0b"], None),
        ("f1", "pdf", "hash1", "/stored/f1", ["id-f1a"], None),
        ("f2", "pdf", "hash2", "/stored/f2", ["id-f2a"], None),
    ]


class _FailingBatchRAG:
    def __init__(self) -> None:
        self.calls: list[list[Any]] = []

    def add_to_vector_store(self, docs: list[Any], dataset_lifetime: Any = None, return_report: bool = False) -> Any:
        self.calls.append(list(docs))
        if len(docs) == 4:  # the whole-batch call fails; per-file calls succeed
            raise RuntimeError("batch down")
        return [f"id-{d['tag']}" for d in docs]


def test_batch_embed_files_falls_back_per_file_on_batch_failure(monkeypatch) -> None:
    import multimodal_rag.dataset_manager as dm_mod

    # No retry/backoff in the test: exercise the batch-failure -> per-file
    # fallback path directly.
    monkeypatch.setattr(dm_mod, "_ingest_retry_call", lambda fn, **_kw: fn())
    rag = _FailingBatchRAG()
    docs = [{"tag": "f0a"}, {"tag": "f0b"}, {"tag": "f1a"}, {"tag": "f1b"}]
    records: list[tuple[str, list[str], str | None]] = []

    def _record(fname, file_type, content_hash, stored_path, ids, err):
        records.append((fname, list(ids), err))

    _batch_embed_files(rag, "ds", docs, _files(2), None, _record)
    # 1 failed batch attempt + 2 per-file fallback calls.
    assert [len(c) for c in rag.calls] == [4, 2, 2]
    assert records == [
        ("f0", ["id-f0a", "id-f0b"], None),
        ("f1", ["id-f1a", "id-f1b"], None),
    ]


class _LegacyRAG:
    def __init__(self) -> None:
        self.calls: list[list[Any]] = []

    def add_to_vector_store(self, docs: list[Any], dataset_lifetime: Any = None) -> Any:
        self.calls.append(list(docs))
        return [f"id-{d['tag']}" for d in docs]


def test_batch_embed_files_legacy_rag_uses_per_file_calls() -> None:
    rag = _LegacyRAG()
    docs = [{"tag": "f0a"}, {"tag": "f0b"}]
    records: list[tuple[str, list[str], str | None]] = []

    def _record(fname, file_type, content_hash, stored_path, ids, err):
        records.append((fname, list(ids), err))

    _batch_embed_files(rag, "ds", docs, _files(1), None, _record)
    assert [len(c) for c in rag.calls] == [2]
    assert records == [("f0", ["id-f0a", "id-f0b"], None)]


# ---------------------------------------------------------------------------
# keep_point_ids contract
# ---------------------------------------------------------------------------


def test_aretrieve_keep_point_ids_controls_stripping() -> None:
    """Default strips _point_id; keep_point_ids=True keeps it, nothing else."""
    rag = MultimodalRAG.__new__(MultimodalRAG)
    rag.reranker = None

    async def _aembed_docs(docs: Any) -> list[list[float]]:
        return [[1.0, 0.0] if i == 0 else [0.0, 1.0] for i in range(len(docs))]

    async def _aembed_query(_query: Any) -> list[float]:
        return [1.0, 0.0]

    rag.embed = SimpleNamespace(aembed_documents=_aembed_docs, aembed_query=_aembed_query)
    docs = [
        {"text": "alpha", "source": "s1", "_point_id": "p1"},
        {"text": "beta", "source": "s2", "_point_id": "p2"},
    ]
    default = asyncio.run(rag.aretrieve("alpha", documents=docs, top_k=2, use_reranker=False))
    kept = asyncio.run(rag.aretrieve("alpha", documents=docs, top_k=2, use_reranker=False, keep_point_ids=True))
    assert all("_point_id" not in d for d, _ in default), "default must strip the private transport key"
    assert [d.get("_point_id") for d, _ in kept] == ["p1", "p2"]
    # Nothing else about the result changes.
    assert [(d.get("text"), round(sc, 6)) for d, sc in default] == [(d.get("text"), round(sc, 6)) for d, sc in kept]
