"""Remediation tests — data zone (audit 2026-11-20).

Pins the dataset_manager.py findings from documentation/Audits/AUDIT-2026-11-20.md:

* **P2-19** — (a) _strip_media_payloads read every point of a file back in ONE
  unbounded retrieve with the full payload (tier-3 base64 included) just to
  discover the refs were already stripped; it now probes the inspected keys in
  256-id chunks with a projected payload and re-reads full payloads only for
  the points that need rewriting.  (d) the batch consumer called
  _increment_count once per file / per 64-chunk PDF segment (a locked
  meta.json read-modify-write each); counts are accumulated and flushed once.
* **P2-17** — the contextual cost preview computed
  chunk_count = points * 2 for hybrid collections, but points already includes
  twins and a twin adds no LLM call: a 2x-4x overstatement.  It now counts
  real-text chunks (points minus twin points).
* **P2-15** — a VLM failure mid-corpus stores plain chunks and only warns per
  chunk, so a half-contextualised corpus had no dataset-level signal.  The
  ingest result and meta.json now carry contextual coverage counts.
* **P2-6** — delete_documents returns a count, so the MCP tool fabricated its
  deleted-id list by slicing the request; delete_documents_report returns the
  ids that ACTUALLY existed.
* **P2-18** — the STM reaper is a fourth delete door that skipped all three
  bookkeeping steps; delete_points_with_bookkeeping is the one call it must
  make instead.
* **P2-13** — inspect_media serialised every VLM/ASR call through the single
  sync-wrapper background loop; adescribe_media / atranscribe_media are the
  awaitable seam that keeps calls concurrent on the caller's loop.
* **P3** — a multi-segment PDF appeared once per embed batch in the ingest
  result with partial chunk counts; results are coalesced by file.

Offline: embedded local Qdrant, stub embedder/VLM/ASR, no model endpoints.

Run::

    timeout 180 .venv/bin/python -m pytest -q tests/test_remediation_data_20261120.py -p no:cacheprovider
"""

import asyncio
import hashlib
import inspect
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from multimodal_rag import dataset_manager as dm_module
from multimodal_rag.dataset_manager import DatasetManager, _aggregate_file_results
from multimodal_rag.vector_store import QdrantVectorStore

DIM = 8


# ---------------------------------------------------------------------------
# Stubs / helpers
# ---------------------------------------------------------------------------


class _StubEmbedderModel:
    """Deterministic stub embedder model (house pattern)."""

    allowable_modalities: tuple[str, ...] = ("text", "image", "video")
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
        from multimodal_rag.utils.model_adapters import MultiModalEmbeddings

        self.model = MultiModalEmbeddings(self)
        self.model.aembed_documents = self._aembed_documents  # type: ignore[assignment]
        self.model.aembed_query = self._aembed_query  # type: ignore[assignment]
        self.model.embed_query = self._embed_query  # type: ignore[assignment]

    def remote(self) -> None:
        """No-op stand-in for the real model's remote-mode switch."""

    @staticmethod
    def _hash_vector(text: str) -> list[float]:
        return [float(b) / 255.0 for b in hashlib.sha256(text.encode("utf-8")).digest()[:DIM]]

    async def _aembed_documents(self, docs: Any) -> list[list[float]]:
        return [self._hash_vector(d if isinstance(d, str) else (d.get("text") or "")) for d in docs]

    async def _aembed_query(self, query: Any) -> list[float]:
        return self._hash_vector(query if isinstance(query, str) else (query.get("text") or ""))

    def _embed_query(self, query: Any) -> list[float]:
        return self._hash_vector(query if isinstance(query, str) else (query.get("text") or ""))


class _StubVLM:
    """ChatModel surface the contextualizer / media-inspection seam uses."""

    model_name = "stub-vlm"
    url_remote = "http://stub"
    model = None

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.inflight = 0
        self.max_inflight = 0

    def remote(self) -> None:
        """No-op stand-in for the real model's remote-mode switch."""

    async def llm_async_chat_function_call(self, messages: Any, **kwargs: Any) -> Any:
        self.prompts.append(str(messages))
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            await asyncio.sleep(0.01)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="This chunk belongs to the test document."))]
            )
        finally:
            self.inflight -= 1


class _StubASR:
    model_name = "stub-asr"

    def __init__(self) -> None:
        self.calls = 0

    async def asr_async_function_call(self, file: Any = None, **kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(text="hello from asr")


def _bare_manager(tmp_path: Path) -> DatasetManager:
    """A DatasetManager without model wiring, rooted at tmp_path."""
    import threading
    from collections import OrderedDict

    dm = DatasetManager.__new__(DatasetManager)
    dm.datasets_path = tmp_path
    dm.embedder = _StubEmbedderModel()
    dm._rag_cache = OrderedDict()
    dm._rag_cache_lock = threading.Lock()
    dm._rag_cache_max = 4
    dm._embedder_verified = set()
    dm._embedder_dim_cache = {}
    return dm


def _raw_store(coll: str, metas: list[dict[str, Any]], text: str = "same chunk text") -> Any:
    """A local Qdrant collection seeded with one point per metadata dict."""
    client = QdrantClient(":memory:")
    client.create_collection(coll, vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))
    ids = [str(uuid.uuid4()) for _ in metas]
    if metas:
        client.upsert(
            coll,
            points=[
                PointStruct(id=pid, vector=[0.1] * DIM, payload={"page_content": text, "metadata": meta})
                for pid, meta in zip(ids, metas)
            ],
        )
    store = QdrantVectorStore(client=client, collection_name=coll, embedding=_StubEmbedderModel().model)
    rag = SimpleNamespace(vector_store=store)
    return client, rag, ids


def _real_manager(base_path: str, embedder: Any, **kwargs: Any) -> DatasetManager:
    return DatasetManager(base_path=base_path, qdrant_host="", embedder=embedder, **kwargs)


@pytest.fixture
def media_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point MEDIA_ALLOW_PATH_PREFIXES at tmp so file:// media refs validate.

    media_paths freezes its prefix tuple at import, so patch the module
    attributes (the house pattern from test_zone_d_media_remediation.py).
    """
    import multimodal_rag.utils.media_paths as mp

    datasets = tmp_path / "datasets"
    staging = tmp_path / "staging"
    datasets.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    monkeypatch.delenv("MEDIA_ALLOW_PATH_PREFIXES", raising=False)
    monkeypatch.setattr(mp, "_MEDIA_ALLOW_PATH_PREFIXES", (str(datasets), str(staging)))
    monkeypatch.setattr(mp, "_MEDIA_ALLOW_ANY", False)
    return tmp_path


# ---------------------------------------------------------------------------
# P2-19 (a) — _strip_media_payloads: bounded, projected reads
# ---------------------------------------------------------------------------


def _spy_retrieve(client: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    original = client.retrieve

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return original(*args, **kwargs)

    client.retrieve = spy
    return calls


def test_strip_media_payloads_reads_in_bounded_projected_batches(tmp_path: Path) -> None:
    src = tmp_path / "doc.pdf"
    src.write_bytes(b"%PDF-1.4 fake")
    metas = [
        {
            "source": str(src),
            "preprocessed_image": "data:image/png;base64,AAAA",
            "chunk_index": i,
            "page": 1,
        }
        for i in range(260)
    ]
    client, rag, ids = _raw_store("strip", metas)
    dm = _bare_manager(tmp_path)
    calls = _spy_retrieve(client)

    dm._strip_media_payloads(rag, ids, source_url=str(src))

    sizes = [len(call["ids"]) for call in calls]
    assert sizes, "the strip must read the points back"
    assert max(sizes) <= 256, f"retrieve must be chunked at 256 ids, saw batch sizes {sizes}"
    assert len(calls) >= 2, "260 points must not be read in one request"

    from qdrant_client.models import PayloadSelectorInclude

    projected = [call for call in calls if isinstance(call.get("with_payload"), PayloadSelectorInclude)]
    full = [call for call in calls if call.get("with_payload") is True]
    assert projected, "the decision pass must project only the inspected keys"
    assert full, "only the points needing a rewrite get a full-payload read"

    points = client.retrieve("strip", ids=ids, with_payload=True, with_vectors=False)
    for pt in points:
        meta = (pt.payload or {})["metadata"]
        assert meta["preprocessed_image"] == f"file://{src}", "heavy data URL must be replaced"
        assert meta["chunk_index"] is not None and meta["page"] == 1, "other metadata must survive"
        assert (pt.payload or {})["page_content"] == "same chunk text"


def test_strip_media_payloads_skips_the_rewrite_read_when_nothing_to_strip(tmp_path: Path) -> None:
    src = tmp_path / "doc.pdf"
    src.write_bytes(b"%PDF-1.4 fake")
    ref = f"file://{src}"
    metas = [{"source": str(src), "preprocessed_image": ref, "chunk_index": i} for i in range(300)]
    client, rag, ids = _raw_store("strip2", metas)
    dm = _bare_manager(tmp_path)
    calls = _spy_retrieve(client)
    writes: list[dict[str, Any]] = []
    original_set = client.set_payload

    def spy_set(*args: Any, **kwargs: Any) -> Any:
        writes.append(dict(kwargs))
        return original_set(*args, **kwargs)

    client.set_payload = spy_set

    dm._strip_media_payloads(rag, ids, source_url=str(src))

    assert len(calls) == 2, "300 already-stripped points are read in two 256-id probe chunks"
    assert max(len(call["ids"]) for call in calls) <= 256
    assert writes == [], "no point needs rewriting, so no set_payload may run"


# ---------------------------------------------------------------------------
# P2-19 (d) — deferred meta.json count writes in the batch consumer
# ---------------------------------------------------------------------------


def test_batch_ingest_defers_meta_count_writes_to_one_locked_update(
    base_path: str, embedder: Any, media_allowlist: Path
) -> None:
    from PIL import Image

    dm = _real_manager(base_path, embedder)
    dm.create_dataset("imgs")
    entries: list[tuple[str, str]] = []
    for i in range(3):
        p = Path(base_path) / f"img{i}.png"
        Image.new("RGB", (32, 32), (i * 50, 10, 10)).save(p)
        entries.append((str(p), f"img{i}.png"))

    acquisitions: list[str] = []
    original_lock = dm._get_meta_lock

    def spy_lock(name: str) -> Any:
        acquisitions.append(name)
        return original_lock(name)

    dm._get_meta_lock = spy_lock  # type: ignore[method-assign]

    result = dm.add_files_batch("imgs", entries)

    assert result["status"] == "ok", result
    assert all("error" not in f for f in result["files"]), result["files"]
    assert len(acquisitions) == 1, (
        "a 3-file batch must take the meta lock ONCE (deferred count flush), "
        f"saw {len(acquisitions)} locked read-modify-write cycles"
    )
    meta = dm._read_meta("imgs")
    assert meta["document_count"] == 3
    assert meta["file_type_counts"] == {"image": 3}


# ---------------------------------------------------------------------------
# P2-17 — the preview counts real-text chunks, not stored points
# ---------------------------------------------------------------------------


def test_preview_counts_real_text_chunks_not_stored_points(base_path: str, embedder: Any) -> None:
    dm = _real_manager(base_path, embedder)
    dm.create_dataset("preview_ds")
    ids = dm.add_documents("preview_ds", ["alpha text", "beta text", "gamma text"])
    rag = dm._get_rag("preview_ds")
    vs = rag.vector_store
    client = vs._client
    coll = vs.collection_name
    # Two real-text chunks + one twin point for the first chunk.  A twin adds
    # a stored point but NO context LLM call.
    client.set_payload(coll, payload={"metadata": {"contextualized": True}}, points=[ids[0]])
    client.set_payload(coll, payload={"metadata": {"contextualized": True}}, points=[ids[1]])
    client.set_payload(coll, payload={"metadata": {"contextualized": True, "_twin": True}}, points=[ids[2]])

    out = dm.contextualize_preview("preview_ds")

    assert out["point_count"] == 3
    assert out["twin_point_count"] == 1
    assert out["estimated_chunk_count"] == 2, "one context call per real-text chunk, twins excluded"
    assert out["estimated_llm_calls"] == 2
    per_chunk = out["estimated_input_tokens_per_chunk"] + out["estimated_output_tokens_per_chunk"]
    assert out["estimated_total_tokens"] == 2 * per_chunk
    assert "2 stored point(s) minus" not in out["estimate_basis"]
    assert "minus 1 twin point(s)" in out["estimate_basis"]


# ---------------------------------------------------------------------------
# P2-15 — contextual coverage is counted, recorded in meta and reported
# ---------------------------------------------------------------------------


def test_contextual_counts_exclude_twins_and_record_coverage(base_path: str, embedder: Any) -> None:
    dm = _real_manager(base_path, embedder)
    dm.create_dataset("cov_ds")
    ids = dm.add_documents("cov_ds", ["one text", "two text", "three text"])
    rag = dm._get_rag("cov_ds")
    vs = rag.vector_store
    client = vs._client
    coll = vs.collection_name
    client.set_payload(coll, payload={"metadata": {"contextualized": True}}, points=[ids[0]])
    client.set_payload(coll, payload={"metadata": {"contextualized": False}}, points=[ids[1]])
    client.set_payload(coll, payload={"metadata": {"contextualized": True, "_twin": True}}, points=[ids[2]])

    counts = dm._contextual_counts(rag)
    assert counts == {"contextualized": 1, "plain": 1}, "twins are not chunks and must not be counted"

    summary = dm._record_contextual_coverage(
        "cov_ds", {"contextualized": 1, "plain": 0}, {"contextualized": 1, "plain": 1}
    )
    assert summary is not None
    assert summary["last_ingest"] == {"contextualized": 0, "plain": 1}
    assert summary["coverage"] == 0.5
    stored = dm._read_meta("cov_ds")["contextual_coverage"]
    assert stored["contextualized"] == 1 and stored["plain"] == 1
    assert dm.get_dataset("cov_ds")["contextual_coverage"]["coverage"] == 0.5


def test_batch_ingest_reports_and_records_contextual_coverage(
    base_path: str, embedder: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    vlm = _StubVLM()
    dm = _real_manager(base_path, embedder, vlm=vlm)
    dm.create_dataset("ctx_ds", contextual=True)
    entries = []
    for i in range(2):
        p = Path(base_path) / f"doc{i}.txt"
        p.write_text(f"Document {i} body with real extracted text about testing.", encoding="utf-8")
        entries.append((str(p), f"doc{i}.txt"))

    result = dm.add_files_batch("ctx_ds", entries)

    assert result["status"] == "ok", result
    assert all("error" not in f for f in result["files"]), result["files"]
    assert vlm.prompts, "contextual retrieval must actually run for this dataset"
    contextual = result.get("contextual")
    assert contextual is not None, "the ingest result must report contextual coverage"
    assert contextual["plain"] == 0, "every real-text chunk got its context line"
    assert contextual["contextualized"] >= 2
    assert contextual["coverage"] == 1.0
    assert contextual["last_ingest"]["plain"] == 0
    meta = dm._read_meta("ctx_ds")
    assert meta["contextual_coverage"]["contextualized"] == contextual["contextualized"]


# ---------------------------------------------------------------------------
# P2-6 — delete_documents reports the ids that actually existed
# ---------------------------------------------------------------------------


def test_delete_documents_report_returns_the_ids_that_existed(base_path: str, embedder: Any) -> None:
    dm = _real_manager(base_path, embedder)
    dm.create_dataset("del_ds")
    ids = dm.add_documents("del_ds", ["first text", "second text"])
    missing = uuid.uuid4().hex

    report = dm.delete_documents_report("del_ds", [ids[0], missing, ids[1]])

    assert report["exact"] is True
    assert report["deleted"] == [ids[0], ids[1]], "only the ids that really existed are reported deleted"
    assert report["not_found"] == [missing]
    assert report["requested"] == [ids[0], missing, ids[1]]
    # The historical int contract is unchanged for existing callers.
    assert dm.delete_documents("del_ds", [missing]) == 1


# ---------------------------------------------------------------------------
# P2-18 — the shared delete-door bookkeeping helper
# ---------------------------------------------------------------------------


def test_delete_points_with_bookkeeping_runs_bm25_count_and_sidecar(
    base_path: str, embedder: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from multimodal_rag import late_interaction as late_lane

    dm = _real_manager(base_path, embedder)
    dm.create_dataset("door_ds")
    ids = dm.add_documents("door_ds", ["first text", "second text"])

    forgotten: list[list[Any]] = []
    decremented: list[int] = []
    sidecar: list[list[str]] = []
    monkeypatch.setattr(dm, "forget_bm25_documents", lambda name, doc_ids: forgotten.append(list(doc_ids)))
    monkeypatch.setattr(dm, "_decrement_count", lambda name, n, file_type=None: decremented.append(n))
    monkeypatch.setattr(
        late_lane, "delete_late_sidecar_points", lambda client, coll, point_ids: sidecar.append(list(point_ids))
    )

    charged = dm.delete_points_with_bookkeeping("door_ds", ids, assume_exists=True)

    assert charged == 2
    assert forgotten == [ids], "BM25 df must be decremented for the deleted texts"
    assert decremented == [2], "document_count must be charged"
    assert sidecar == [ids], "the late-interaction sidecar mirror must be dropped"
    rag = dm._get_rag("door_ds")
    assert rag.vector_store._client.count(rag.vector_store.collection_name, exact=True).count == 0


def test_delete_points_with_bookkeeping_never_raises_on_sidecar_failure(
    base_path: str, embedder: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from multimodal_rag import late_interaction as late_lane

    dm = _real_manager(base_path, embedder)
    dm.create_dataset("door2_ds")
    ids = dm.add_documents("door2_ds", ["first text"])

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("sidecar unavailable")

    monkeypatch.setattr(late_lane, "delete_late_sidecar_points", _boom)
    assert dm.delete_points_with_bookkeeping("door2_ds", ids, assume_exists=True) == 1


# ---------------------------------------------------------------------------
# P2-13 — awaitable media-inspection seam (no single background loop)
# ---------------------------------------------------------------------------


def test_media_inspection_helpers_are_awaitable_and_concurrent(tmp_path: Path) -> None:
    dm = _bare_manager(tmp_path)
    vlm = _StubVLM()
    asr = _StubASR()
    dm.vlm = vlm  # type: ignore[attr-defined]
    dm.asr = asr  # type: ignore[attr-defined]

    assert inspect.iscoroutinefunction(DatasetManager.adescribe_media)
    assert inspect.iscoroutinefunction(DatasetManager.atranscribe_media)

    async def _run() -> tuple[str, str, str]:
        return await asyncio.gather(
            dm.adescribe_media({"text": "one"}, query="what is this"),
            dm.adescribe_media({"text": "two"}, query="and this"),
            dm.atranscribe_media("data:audio/mpeg;base64,QUJD"),
        )

    first, second, transcript = asyncio.run(_run())
    assert first.startswith("This chunk belongs")
    assert second.startswith("This chunk belongs")
    assert transcript == "hello from asr"
    assert vlm.max_inflight == 2, "two concurrent describe calls must overlap, not serialize"
    assert asr.calls == 1


def test_media_inspection_helpers_raise_without_models(tmp_path: Path) -> None:
    dm = _bare_manager(tmp_path)
    dm.vlm = None  # type: ignore[attr-defined]
    dm.asr = None  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError):
        asyncio.run(dm.adescribe_media({"text": "x"}))
    with pytest.raises(RuntimeError):
        asyncio.run(dm.atranscribe_media("data:audio/mpeg;base64,QUJD"))


# ---------------------------------------------------------------------------
# P3 — a multi-segment PDF is reported once
# ---------------------------------------------------------------------------


def test_aggregate_file_results_coalesces_one_pdf_into_one_entry() -> None:
    segments = [{"file": "big.pdf", "chunks": 64} for _ in range(8)]
    segments.append({"file": "small.txt", "chunks": 3})
    segments.append({"file": "bad.pdf", "chunks": 0, "error": "boom"})
    segments.append({"file": "bad.pdf", "chunks": 7})
    merged = _aggregate_file_results(segments)

    assert [entry["file"] for entry in merged] == ["big.pdf", "small.txt", "bad.pdf"], "first-appearance order"
    assert merged[0]["chunks"] == 512
    assert merged[1]["chunks"] == 3
    assert merged[2]["chunks"] == 7 and merged[2]["error"] == "boom", "first error wins, chunks still summed"


def test_aggregate_file_results_keeps_same_basename_files_separate() -> None:
    # An S3 sync can ingest two DIFFERENT objects that share a basename (one
    # per prefix); only a file's own consecutive segments may be merged.
    entries = [
        {"file": "report.pdf", "chunks": 4},
        {"file": "other.pdf", "chunks": 2},
        {"file": "report.pdf", "chunks": 6},
    ]
    merged = _aggregate_file_results(entries)
    assert [entry["chunks"] for entry in merged] == [4, 2, 6]


def test_batch_ingest_reports_a_multisegment_pdf_once(
    base_path: str, embedder: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    dm = _real_manager(base_path, embedder)
    dm.create_dataset("pdf_ds")

    class _FakePDF:
        """130 chunks => three consumer windows (64/64/2) for ONE file."""

        def extract_chunks_iter(self, path: str, **kwargs: Any) -> Any:
            for i in range(130):
                yield {"text": f"chunk {i} with real text", "source": path, "page": i // 10}

    monkeypatch.setattr(dm_module, "PDFProcessor", _FakePDF)
    pdf = Path(base_path) / "multi.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    result = dm.add_files_batch("pdf_ds", [(str(pdf), "multi.pdf")])

    assert result["status"] == "ok", result
    assert result["file_count"] == 1
    assert len(result["files"]) == 1, f"one file must be reported once, got {result['files']}"
    assert result["files"][0]["file"] == "multi.pdf"
    assert result["files"][0]["chunks"] == 130, "the partial segment counts must be summed"
