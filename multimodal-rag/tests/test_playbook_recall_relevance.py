"""Playbook recall relevance (P3, 2026-12-18) — pure + tool-level tests.

Covers the quality-upgrade behaviours without a cluster:

* pure helpers — STOPWORDS/content_tokens, IDF coverage, Wilson confidence,
  relevance-weighted ranking (proven / unproven / failed), rendering labels,
  payload provenance (project etc.);
* recall_playbooks — stopword-only overlap does NOT match, exact-signature
  unproven is returned, relevant unproven beats irrelevant proven, failed
  sorts below unproven, semantic-only candidates are admitted (fake embedder
  + fake Qdrant client), semantic scores merge onto lexical candidates and
  fail soft, scan pagination past 500 up to RAG_PLAYBOOK_SCAN_MAX, project
  round-trip, cross-scope dedupe unchanged.

Run::

    pytest tests/test_playbook_recall_relevance.py -q
"""

import asyncio
import contextlib
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import multimodal_rag.mcp_server as mcp
from multimodal_rag import playbook

PERSONAL = "personal-ds"
SHARED = "shared-ds"


# ===========================================================================
# Fixtures / doubles for the MCP tool layer
# ===========================================================================


class _FakeClient:
    """Minimal Qdrant client: ordered scroll for lexical rows, query_points for semantics."""

    def __init__(self) -> None:
        self.lexical: dict[str, list[tuple[str, dict]]] = {}
        self.semantic: dict[str, list] = {}
        self.scroll_calls: list[dict] = []
        self.query_points_calls: list[dict] = []
        self.semantic_error: Exception | None = None

    def create_payload_index(self, *args, **kwargs) -> None:
        return None

    def scroll(
        self,
        collection_name: str,
        scroll_filter=None,
        limit: int = 500,
        order_by=None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ):
        self.scroll_calls.append(
            {"collection": collection_name, "limit": limit, "filter": scroll_filter}
        )
        rows = list(self.lexical.get(collection_name, []))[:limit]
        return [types.SimpleNamespace(id=pid, payload=payload) for pid, payload in rows], None

    def query_points(self, **kwargs):
        self.query_points_calls.append(kwargs)
        if self.semantic_error is not None:
            raise self.semantic_error
        rows = self.semantic.get(kwargs.get("collection_name"), [])
        return types.SimpleNamespace(points=list(rows))


class _PlaybookDM:
    """DatasetManager double for recall: per-dataset lexical rows + semantic hits."""

    def __init__(self, lexical=None, semantic=None, *, embed: bool = True) -> None:
        self.lexical = {key: list(value) for key, value in (lexical or {}).items()}
        self.semantic = {key: list(value) for key, value in (semantic or {}).items()}
        self.embed = embed
        self.client = _FakeClient()
        self.client.lexical = self.lexical
        self.client.semantic = self.semantic

    def get_dataset(self, name: str, sync_count: bool = True) -> dict:
        return {"name": name, "document_count": len(self.lexical.get(name, []))}

    def _get_rag(self, name: str, check_embedder: bool = True):
        if not self.embed:
            raise AttributeError("_get_rag unavailable in this double")
        rag = types.SimpleNamespace()
        rag.embed_query = lambda text: [0.1, 0.2, 0.3]
        rag.vector_store = types.SimpleNamespace(
            _client=self.client,
            collection_name=name,
            _dense_using=lambda: "dense",
        )
        return rag

    def scroll_documents(self, name: str, scroll_filter=None, limit: int = 500, **_kw):
        return list(self.lexical.get(name, []))[:limit]


@contextlib.contextmanager
def _recall_env(monkeypatch, dm, *, personal=PERSONAL, shared=SHARED, **env):
    """Patch the MCP tool layer to run against *dm* with fixed scope resolution."""
    monkeypatch.setattr(mcp, "_dm", dm, raising=False)
    monkeypatch.setattr(mcp, "get_manager", lambda: dm, raising=False)
    monkeypatch.setattr(mcp, "_require_dataset_acl", lambda name: None, raising=False)
    monkeypatch.setattr(mcp, "_resolve_and_unlock", lambda dm_, name, pw: None, raising=False)
    monkeypatch.setattr(mcp, "_resolve_memory_password", lambda pw: None, raising=False)
    monkeypatch.setattr(mcp, "_playbook_password_for", lambda pw, ds=None: None, raising=False)
    monkeypatch.setattr(mcp, "_resolve_memory_dataset_optional", lambda name=None: personal, raising=False)
    monkeypatch.setattr(mcp, "_resolve_playbook_dataset", lambda name=None, pw=None: shared, raising=False)
    monkeypatch.delenv("RAG_PLAYBOOK_SEMANTIC", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    yield


def _payload(signature, steps, *, success=0, fail=0, applies=None, project=None, ts="2026-12-18T00:00:00+00:00", **extra):
    meta = {
        "memory_kind": "playbook",
        "playbook_key": playbook.playbook_key(signature),
        "task_signature": signature,
        "applies_when": list(applies) if applies is not None else [],
        "steps": list(steps),
        "failure_modes": [],
        "outcome": "success",
        "outcome_source": "inferred",
        "success_count": success,
        "fail_count": fail,
        "memory_ts": ts,
    }
    if project is not None:
        meta["project"] = project
    meta.update(extra)
    return {"page_content": "## Playbook body", "metadata": meta}


def _recall(task, **kwargs):
    return json.loads(asyncio.run(mcp.recall_playbooks(task=task, **kwargs)))


def _ids(out):
    return [record["memory_id"] for record in out["records"]]


def _assert_recall_record_schema(record):
    """Pin the fields the gateway contract (parse_recall_records / records_matching) relies on."""
    assert isinstance(record["matched"], bool)
    assert isinstance(record["relevance"], float) and 0.0 <= record["relevance"] <= 1.0
    assert isinstance(record["lex_coverage"], float) and 0.0 <= record["lex_coverage"] <= 1.0
    assert isinstance(record["confidence"], float) and 0.0 <= record["confidence"] <= 1.0
    assert isinstance(record["score"], float)
    assert record["evidence"] in {"proven", "unproven", "failed"}
    assert record["semantic_score"] is None or isinstance(record["semantic_score"], float)
    assert isinstance(record["utility"], float)
    assert isinstance(record["memory_id"], str) and record["memory_id"]
    assert isinstance(record["steps"], list)


# ===========================================================================
# 1. Pure helpers
# ===========================================================================


def test_stopwords_and_content_tokens_drop_generic_words_only():
    assert "the" in playbook.STOPWORDS and "fix" in playbook.STOPWORDS
    for domain in ("pod", "gateway", "deploy", "memory", "search", "scoring", "project", "dataset", "kubernetes", "playbook"):
        assert domain not in playbook.STOPWORDS, f"{domain} must stay a content word"
    assert playbook.content_tokens("Fix the failing test") == {"failing", "test"}
    assert playbook.content_tokens("inspect the pod logs") == {"inspect", "pod", "logs"}
    assert playbook.content_tokens("the of and to in a") == set()
    assert playbook.content_tokens(None) == set()


def test_lexical_relevance_uses_content_tokens_and_idf_weights():
    records = [
        {"task_signature": "recover crashloopbackoff finalizer webhook", "applies_when": ["pod stuck"]},
        {"task_signature": "recover crashloopbackoff cache", "applies_when": ["pod stuck"]},
    ]
    task = "recover crashloopbackoff finalizer webhook"
    tokens = playbook.content_tokens(task)
    weights = playbook.idf_weights(tokens, records)
    # df: recover=2, crashloopbackoff=2, finalizer=1, webhook=0
    assert weights["finalizer"] > weights["recover"]
    assert weights["webhook"] >= weights["finalizer"]
    full = playbook.lexical_relevance(task, playbook.playbook_haystack(records[0]), weights)
    partial = playbook.lexical_relevance(task, playbook.playbook_haystack(records[1]), weights)
    assert full == pytest.approx(1.0)
    assert 0.34 <= partial < 0.5
    # Without an IDF map the same rule is plain content-token coverage.
    assert playbook.lexical_relevance("recover finalizer", "recover finalizer") == 1.0
    assert playbook.lexical_relevance("fix the failing test", "inspect the pod logs") == 0.0
    assert playbook.lexical_relevance("the of and", "the of and") == 0.0


def test_wilson_lower_reference_values():
    assert playbook.wilson_lower(0, 0) == 0.0
    assert playbook.wilson_lower(0, 5) == 0.0
    assert playbook.wilson_lower(1, 0) == pytest.approx(0.207, abs=0.002)
    assert playbook.wilson_lower(9, 2) == pytest.approx(0.523, abs=0.003)
    assert playbook.wilson_lower(60, 1) == pytest.approx(0.913, abs=0.003)
    assert playbook.wilson_lower(200, 0) == pytest.approx(0.981, abs=0.004)
    assert playbook.wilson_lower(9, 2) > playbook.wilson_lower(1, 0)


def test_rank_orders_by_relevance_weighted_wilson_confidence():
    records = [
        {"memory_id": "strong", "success_count": 9, "fail_count": 2, "relevance": 1.0},
        {"memory_id": "single", "success_count": 1, "fail_count": 0, "relevance": 1.0},
        {"memory_id": "weak", "success_count": 1, "fail_count": 4, "relevance": 1.0},
        {"memory_id": "unproven", "success_count": 0, "fail_count": 0, "relevance": 1.0},
        {"memory_id": "failed", "success_count": 0, "fail_count": 1, "relevance": 1.0},
    ]
    ranked = playbook.rank_playbooks(records)
    assert [row["memory_id"] for row in ranked] == ["strong", "single", "weak", "unproven", "failed"]
    by_id = {row["memory_id"]: row for row in ranked}
    assert by_id["strong"]["evidence"] == playbook.PROVEN
    assert by_id["single"]["evidence"] == playbook.PROVEN
    assert by_id["weak"]["evidence"] == playbook.PROVEN
    assert by_id["unproven"]["evidence"] == playbook.UNPROVEN
    assert by_id["failed"]["evidence"] == playbook.FAILED
    assert by_id["strong"]["confidence"] > by_id["single"]["confidence"]
    assert by_id["unproven"]["utility"] == 0.6
    assert by_id["failed"]["utility"] == 0.6
    assert "_sort_key" not in by_id["strong"]
    # score stays the smoothed rate for back-compat; it is not the ranking key.
    assert by_id["weak"]["score"] == pytest.approx(2 / 7, abs=1e-6)


def test_rank_relevance_overrides_proven_first():
    records = [
        {"memory_id": "irrelevant-proven", "success_count": 200, "fail_count": 0, "relevance": 0.4},
        {"memory_id": "relevant-unproven", "success_count": 0, "fail_count": 0, "relevance": 0.9},
    ]
    ranked = playbook.rank_playbooks(records)
    assert [row["memory_id"] for row in ranked] == ["relevant-unproven", "irrelevant-proven"]
    assert ranked[0]["utility"] == pytest.approx(0.54, abs=1e-6)
    assert ranked[1]["utility"] == pytest.approx(0.4 * (0.6 + 0.4 * 0.981154), abs=1e-4)
    assert ranked[1]["utility"] < 0.54


def test_rank_live_case_067_proven_loses_to_080_unproven():
    """7.2.0 live evidence: brand-surface (.659, 1/0) must lose to canon-dsh (.766, 0/0)."""
    records = [
        {"memory_id": "brand-surface", "success_count": 1, "fail_count": 0, "relevance": 0.659},
        {"memory_id": "canon-dsh", "success_count": 0, "fail_count": 0, "relevance": 0.766},
    ]
    ranked = playbook.rank_playbooks(records)
    assert [row["memory_id"] for row in ranked] == ["canon-dsh", "brand-surface"]
    assert ranked[0]["utility"] == pytest.approx(0.766 * 0.6, abs=1e-6)
    assert ranked[1]["utility"] == pytest.approx(0.659 * (0.6 + 0.4 * 0.206543), abs=1e-4)
    assert ranked[0]["utility"] > ranked[1]["utility"]
    # The 0.67 / 0.80 boundary: a 1/0 at .67 must lose to an unproven at .80.
    boundary = playbook.rank_playbooks(
        [
            {"memory_id": "proven-1-0", "success_count": 1, "fail_count": 0, "relevance": 0.67},
            {"memory_id": "unproven-0-0", "success_count": 0, "fail_count": 0, "relevance": 0.80},
        ]
    )
    assert [row["memory_id"] for row in boundary] == ["unproven-0-0", "proven-1-0"]
    # 1/0 boost over an unproven record is 1.138x (was 1.206x under 0.5 + 0.5).
    boost = (0.6 + 0.4 * playbook.wilson_lower(1, 0)) / 0.6
    assert boost == pytest.approx(1.1377, abs=0.001)
    assert boost < 1.206


def test_rank_zero_relevance_falls_back_to_evidence_order():
    records = [
        {"memory_id": "failed", "success_count": 0, "fail_count": 1, "relevance": 0.0},
        {"memory_id": "unproven", "success_count": 0, "fail_count": 0, "relevance": 0.0},
        {"memory_id": "proven", "success_count": 100, "fail_count": 0, "relevance": 0.0},
    ]
    ranked = playbook.rank_playbooks(records)
    assert [row["memory_id"] for row in ranked] == ["proven", "unproven", "failed"]
    assert [row["utility"] for row in ranked] == [0.0, 0.0, 0.0]


def test_rank_clamps_garbage_relevance_and_tolerates_missing():
    records = [
        {"memory_id": "missing"},
        {"memory_id": "too-high", "relevance": 7},
        {"memory_id": "negative", "relevance": -2},
        {"memory_id": "garbage", "relevance": "nope"},
    ]
    ranked = playbook.rank_playbooks(records)
    # All three defaulted/clamped-to-1.0 records tie on utility, confidence and
    # relevance, so the deterministic memory_id tie-break orders them.
    assert [row["memory_id"] for row in ranked] == ["garbage", "missing", "too-high", "negative"]
    assert [row["relevance"] for row in ranked] == [1.0, 1.0, 1.0, 0.0]


def test_format_recall_renders_proven_unproven_and_failed_labels():
    text = playbook.format_recall(
        [
            {"memory_id": "a", "task_signature": "recover a stuck pod", "steps": ["x"], "success_count": 6, "fail_count": 1},
            {"memory_id": "b", "task_signature": "rotate a token", "steps": ["y"], "success_count": 0, "fail_count": 0},
            {"memory_id": "c", "task_signature": "restart a service", "steps": ["z"], "success_count": 0, "fail_count": 2},
        ]
    )
    assert "proven (6 ok / 1 failed)" in text
    assert "unproven (0/0)" in text
    assert "failed (0 ok / 2 failed)" in text
    assert "ranked by relevance and empirical evidence" in text
    # Disagreement line keeps the raw counters and the never-collapse rule.
    disagree = playbook.format_recall(
        [
            {"memory_id": "a", "task_signature": "recover a stuck pod", "steps": ["x"], "success_count": 6, "fail_count": 1},
            {"memory_id": "b", "task_signature": "recover a stuck pod", "steps": ["y"], "success_count": 1, "fail_count": 4},
        ]
    )
    assert "DISAGREEMENT" in disagree and "must not collapse" in disagree
    assert "(6/1)" in disagree and "(1/4)" in disagree


def test_record_from_payload_carries_project_and_bounded_provenance():
    payload = {
        "page_content": "## Playbook",
        "metadata": {
            "task_signature": "recover a stuck pod",
            "steps": ["a"],
            "project": "  sqlhandler  ",
            "author_identity": "alice",
            "last_scored_by": "bob",
            "last_outcome": "success",
            "success_count": 2,
            "fail_count": 0,
        },
    }
    record = playbook.record_from_payload("pid-1", payload)
    assert record["project"] == "sqlhandler"
    assert record["author_identity"] == "alice"
    assert record["last_scored_by"] == "bob"
    assert record["last_outcome"] == "success"
    big = playbook.record_from_payload("pid-2", {"metadata": {"project": "x" * 1000, "task_signature": "t"}})
    assert len(big["project"]) == playbook._PROVENANCE_MAX_CHARS
    absent = playbook.record_from_payload("pid-3", {"metadata": {"task_signature": "t"}})
    assert "project" not in absent and "last_outcome" not in absent


# ===========================================================================
# 2. recall_playbooks — lexical relevance gate and ranking
# ===========================================================================


def test_recall_stopword_only_overlap_does_not_match(monkeypatch):
    """'fix the failing test' shared only 'the' with the pod-logs playbook."""
    dm = _PlaybookDM(
        lexical={
            SHARED: [
                ("stopword-only", _payload("inspect the pod logs for errors", ["check logs"])),
                ("relevant", _payload("failing test triage", ["run the failing test"])),
            ]
        },
        embed=False,
    )
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall("fix the failing test")
    assert _ids(out) == ["relevant"], "a stopword-only overlap must not match"
    assert "stopword-only" not in _ids(out)
    assert out["records"][0]["matched"] is True
    assert out["records"][0]["lex_coverage"] == 1.0
    assert "Ranked by relevance and evidence" in out["note"]


def test_recall_stopword_only_store_falls_back_with_unmatched_records(monkeypatch):
    dm = _PlaybookDM(
        lexical={SHARED: [("pod-logs", _payload("inspect the pod logs for errors", ["check logs"], success=200))]},
        embed=False,
    )
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall("fix the failing test")
    assert _ids(out) == ["pod-logs"]
    record = out["records"][0]
    assert record["matched"] is False
    assert record["relevance"] == 0.0
    assert record["lex_coverage"] == 0.0
    assert "matched this task lexically or semantically" in out["note"]


def test_recall_exact_signature_unproven_is_returned(monkeypatch):
    """An exact-signature untried playbook must be returned, not hidden by an unrelated proven one."""
    signature = "rotate the service token without downtime"
    dm = _PlaybookDM(
        lexical={
            SHARED: [
                ("unproven-exact", _payload(signature, ["drain traffic", "rotate token"])),
                ("proven-unrelated", _payload("compress archive volumes", ["tar the volume"], success=200)),
            ]
        },
        embed=False,
    )
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall(signature)
    assert _ids(out) == ["unproven-exact"]
    record = out["records"][0]
    assert record["matched"] is True
    assert record["evidence"] == "unproven"
    assert record["confidence"] == 0.0
    assert record["relevance"] == 1.0
    assert "proven-unrelated" not in _ids(out)


def test_recall_relevant_unproven_beats_irrelevant_proven(monkeypatch):
    task = "recover crashloopbackoff finalizer webhook"
    dm = _PlaybookDM(
        lexical={
            SHARED: [
                ("proven-partial", _payload("recover crashloopbackoff cache", ["flush cache"], success=200)),
                ("unproven-relevant", _payload(task, ["check finalizer", "check webhook"])),
            ]
        },
        embed=False,
    )
    # Near-dup collapse is pinned in section 6; disable it here so this test
    # isolates the utility ordering (the two records share 2/5 content tokens).
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0", RAG_PLAYBOOK_NEARDUP_JACCARD="0"):
        out = _recall(task)
    assert _ids(out) == ["unproven-relevant", "proven-partial"]
    by_id = {record["memory_id"]: record for record in out["records"]}
    relevant = by_id["unproven-relevant"]
    partial = by_id["proven-partial"]
    assert relevant["matched"] is True and partial["matched"] is True
    assert relevant["evidence"] == "unproven" and partial["evidence"] == "proven"
    assert relevant["relevance"] == 1.0
    assert 0.34 <= partial["relevance"] < 0.5
    assert relevant["utility"] > partial["utility"]
    assert "Ranked by relevance and evidence" in out["note"]


def test_recall_failed_sorts_below_unproven(monkeypatch):
    signature = "rotate the service token"
    dm = _PlaybookDM(
        lexical={
            SHARED: [
                ("failed", _payload(signature, ["restart the pod"], success=0, fail=1)),
                ("unproven", _payload(signature, ["drain traffic"], success=0, fail=0)),
            ]
        },
        embed=False,
    )
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall(signature)
    assert _ids(out) == ["unproven", "failed"]
    assert out["records"][0]["evidence"] == "unproven"
    assert out["records"][1]["evidence"] == "failed"
    assert out["records"][0]["confidence"] == 0.0
    assert out["records"][1]["confidence"] == 0.0
    assert out["records"][0]["utility"] == out["records"][1]["utility"] == 0.6
    assert "unproven (0/0)" in out["text"]
    assert "failed (0 ok / 1 failed)" in out["text"]
    assert out["conflicts"], "divergent steps for one signature are still a conflict"


# ===========================================================================
# 3. Semantic candidates (fake embedder + fake Qdrant client)
# ===========================================================================


def _sem_point(pid, signature, steps, *, score, success=0, fail=0, **extra):
    return types.SimpleNamespace(
        id=pid,
        payload=_payload(signature, steps, success=success, fail=fail, **extra),
        score=score,
    )


def test_recall_semantic_only_candidate_is_admitted(monkeypatch):
    task = "renew the ingress tls certificate"
    dm = _PlaybookDM(
        lexical={SHARED: [("lexical-unrelated", _payload("compress archive volumes", ["tar"]))]},
        semantic={SHARED: [_sem_point("semantic-only", "rotate a service token", ["drain", "rotate"], score=0.82)]},
    )
    with _recall_env(monkeypatch, dm):
        out = _recall(task)
    assert _ids(out) == ["semantic-only"]
    record = out["records"][0]
    assert record["matched"] is True
    assert record["lex_coverage"] == 0.0
    assert record["semantic_score"] == pytest.approx(0.82)
    assert record["relevance"] == pytest.approx(0.82)
    assert record["scope"] == "shared" and record["dataset"] == SHARED
    assert "lexical-unrelated" not in _ids(out), "unmatched lexical candidates are excluded"
    # The dense request used the task embedding, the dense lane, the env K and the playbook filter.
    shared_calls = [c for c in dm.client.query_points_calls if c["collection_name"] == SHARED]
    assert len(shared_calls) == 1
    call = shared_calls[0]
    assert call["query"] == [0.1, 0.2, 0.3]
    assert call["using"] == "dense"
    assert call["limit"] == 30
    assert call["with_payload"] is True
    must = call["query_filter"].must
    assert must[0].key == "metadata.memory_kind" and must[0].match.value == "playbook"


def test_recall_semantic_score_merges_onto_a_lexical_candidate(monkeypatch):
    """A lexical match that is also a dense hit carries both signals; relevance takes the max."""
    task = "rotate the service token from vault"
    payload = _payload("rotate the service token", ["drain", "rotate"])
    dm = _PlaybookDM(
        lexical={SHARED: [("pb-1", payload)]},
        semantic={SHARED: [types.SimpleNamespace(id="pb-1", payload=payload, score=0.95)]},
    )
    with _recall_env(monkeypatch, dm):
        out = _recall(task)
    assert _ids(out) == ["pb-1"]
    record = out["records"][0]
    assert record["matched"] is True
    # IDF over the one-record candidate set: the three shared tokens weigh
    # log(2) each, the unmatched "vault" weighs log(3), so lexical coverage is
    # 2.0794 / 3.1781 = 0.654313 — below the semantic 0.95.
    assert record["lex_coverage"] == pytest.approx(0.654313, abs=1e-5)
    assert record["semantic_score"] == pytest.approx(0.95)
    assert record["relevance"] == pytest.approx(0.95)
    assert len(dm.client.scroll_calls) >= 1, "lexical candidates still come from the ordered scroll"


def test_recall_semantic_below_floor_does_not_match(monkeypatch):
    task = "renew the ingress tls certificate"
    dm = _PlaybookDM(
        lexical={},
        semantic={SHARED: [_sem_point("weak-semantic", "rotate a service token", ["drain"], score=0.4)]},
    )
    with _recall_env(monkeypatch, dm):
        out = _recall(task)
    assert _ids(out) == ["weak-semantic"]
    record = out["records"][0]
    assert record["matched"] is False
    assert record["relevance"] == 0.0
    assert record["semantic_score"] == pytest.approx(0.4)
    assert "matched this task lexically or semantically" in out["note"]


def test_recall_semantic_failure_is_fail_soft(monkeypatch):
    task = "rotate the service token"
    dm = _PlaybookDM(
        lexical={SHARED: [("lexical-match", _payload(task, ["drain", "rotate"], success=3))]},
        semantic={SHARED: [_sem_point("never-seen", "other", ["x"], score=0.99)]},
    )
    dm.client.semantic_error = RuntimeError("qdrant unavailable")
    with _recall_env(monkeypatch, dm):
        out = _recall(task)
    assert _ids(out) == ["lexical-match"]
    assert dm.client.query_points_calls, "the semantic path was attempted"
    record = out["records"][0]
    assert record["matched"] is True
    assert record["semantic_score"] is None
    assert record["relevance"] == 1.0


def test_recall_semantic_disabled_by_env(monkeypatch):
    task = "renew the ingress tls certificate"
    dm = _PlaybookDM(
        lexical={SHARED: [("lexical-unrelated", _payload("compress archive volumes", ["tar"]))]},
        semantic={SHARED: [_sem_point("semantic-only", "rotate a service token", ["drain"], score=0.95)]},
    )
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall(task)
    assert dm.client.query_points_calls == [], "RAG_PLAYBOOK_SEMANTIC=0 must not query the dense lane"
    assert "semantic-only" not in _ids(out)
    assert "matched this task lexically or semantically" in out["note"]


# ===========================================================================
# 4. Scan pagination beyond 500, capped by RAG_PLAYBOOK_SCAN_MAX
# ===========================================================================


def _many_rows(count: int, match_at: int = 1100):
    rows = []
    for index in range(count):
        if index == match_at:
            signature = "zebra procedure"
        else:
            # Unique per row so the near-duplicate collapse never groups the
            # filler rows (this test pins the scan window, not the collapse).
            signature = f"filler{index} item{index}"
        rows.append(
            (
                f"id-{index}",
                _payload(signature, ["do the work"], ts=f"2026-12-18T00:{index // 60:02d}:{index % 60:02d}+00:00"),
            )
        )
    return rows


def _install_paged_scroll(monkeypatch, rows, calls):
    def _fake(dm, dataset, scroll_filter=None, *, limit, cursor=None):
        start = int(cursor or 0)
        end = min(start + limit, len(rows))
        page = rows[start:end]
        nxt = str(end) if end < len(rows) else None
        calls.append((start, limit, len(page)))
        return page, nxt

    monkeypatch.setattr(mcp, "_scroll_memory_rows", _fake)


def test_recall_paginates_past_500_to_scan_max(monkeypatch):
    rows = _many_rows(1201, match_at=1100)
    calls: list[tuple[int, int, int]] = []
    _install_paged_scroll(monkeypatch, rows, calls)
    dm = _PlaybookDM(embed=False)
    with _recall_env(monkeypatch, dm, personal=None, RAG_PLAYBOOK_SEMANTIC="0", RAG_PLAYBOOK_SCAN_MAX="2000"):
        out = _recall("zebra procedure")
    assert calls == [(0, 500, 500), (500, 500, 500), (1000, 500, 201)], "500-per-page paging until exhausted"
    assert _ids(out) == ["id-1100"], "a match beyond the old 500-point window is now visible"
    assert out["records"][0]["matched"] is True
    assert out["records"][0]["lex_coverage"] == 1.0


def test_recall_scan_stops_at_rag_playbook_scan_max(monkeypatch):
    rows = _many_rows(1201, match_at=1100)
    calls: list[tuple[int, int, int]] = []
    _install_paged_scroll(monkeypatch, rows, calls)
    dm = _PlaybookDM(embed=False)
    with _recall_env(monkeypatch, dm, personal=None, RAG_PLAYBOOK_SEMANTIC="0", RAG_PLAYBOOK_SCAN_MAX="700"):
        out = _recall("zebra procedure")
    assert calls == [(0, 500, 500), (500, 200, 200)], "the second page shrinks to the remaining budget"
    assert sum(page for _start, _limit, page in calls) == 700
    assert _ids(out) == ["id-699", "id-698", "id-697"], "fallback ranks the scanned window newest-first"
    assert "id-1100" not in _ids(out), "the match sits past the configured scan cap"
    assert "matched this task lexically or semantically" in out["note"]


def test_playbook_recall_env_knob_defaults_and_clamps(monkeypatch):
    for key in (
        "RAG_PLAYBOOK_SCAN_MAX",
        "RAG_PLAYBOOK_SEMANTIC_K",
        "RAG_PLAYBOOK_LEX_FLOOR",
        "RAG_PLAYBOOK_SEM_FLOOR",
        "RAG_PLAYBOOK_NEARDUP_JACCARD",
        "RAG_PLAYBOOK_SEMANTIC",
    ):
        monkeypatch.delenv(key, raising=False)
    assert mcp._playbook_scan_max() == 2000
    assert mcp._playbook_semantic_k() == 30
    assert mcp._playbook_lex_floor() == pytest.approx(0.34)
    assert mcp._playbook_sem_floor() == pytest.approx(0.55)
    assert mcp._playbook_neardup_jaccard() == pytest.approx(0.30)
    assert mcp._playbook_semantic_enabled() is True
    monkeypatch.setenv("RAG_PLAYBOOK_SCAN_MAX", "0")
    assert mcp._playbook_scan_max() == 1
    monkeypatch.setenv("RAG_PLAYBOOK_SCAN_MAX", "garbage")
    assert mcp._playbook_scan_max() == 2000
    monkeypatch.setenv("RAG_PLAYBOOK_LEX_FLOOR", "7")
    assert mcp._playbook_lex_floor() == 1.0
    monkeypatch.setenv("RAG_PLAYBOOK_SEM_FLOOR", "-3")
    assert mcp._playbook_sem_floor() == 0.0
    monkeypatch.setenv("RAG_PLAYBOOK_NEARDUP_JACCARD", "0")
    assert mcp._playbook_neardup_jaccard() == 0.0, "0 disables the near-dup collapse"
    monkeypatch.setenv("RAG_PLAYBOOK_NEARDUP_JACCARD", "5")
    assert mcp._playbook_neardup_jaccard() == 1.0
    monkeypatch.setenv("RAG_PLAYBOOK_NEARDUP_JACCARD", "garbage")
    assert mcp._playbook_neardup_jaccard() == pytest.approx(0.30)
    monkeypatch.setenv("RAG_PLAYBOOK_SEMANTIC", "0")
    assert mcp._playbook_semantic_enabled() is False


# ===========================================================================
# 5. project round-trip and cross-scope dedupe
# ===========================================================================


def test_recall_returns_project_provenance_without_filtering_on_it(monkeypatch):
    signature = "recover a stuck pod"
    dm = _PlaybookDM(
        lexical={
            SHARED: [
                ("proj-a", _payload(signature, ["check finalizers"], success=9, fail=2, project="sqlhandler")),
                ("proj-b", _payload(signature, ["restart the pod"], success=0, fail=0, project="gateway")),
                ("proj-c", _payload("compress archive volumes", ["tar"], success=200, project="gateway")),
            ]
        },
        embed=False,
    )
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall(signature)
    assert _ids(out) == ["proj-a", "proj-b"], "project is provenance, never a filter"
    by_id = {record["memory_id"]: record for record in out["records"]}
    assert by_id["proj-a"]["project"] == "sqlhandler"
    assert by_id["proj-b"]["project"] == "gateway"
    assert "proj-c" not in by_id
    # All matching projects are returned regardless of the caller's own project.
    assert {record["project"] for record in out["records"]} == {"sqlhandler", "gateway"}


class _AddMemoryDM:
    def __init__(self) -> None:
        self.docs: list[dict] = []

    def get_dataset(self, name: str, sync_count: bool = True) -> dict:
        return {"name": name, "document_count": len(self.docs)}

    def find_playbook_memories(self, name: str, key: str, limit: int = 100):
        return []

    def add_documents(self, name: str, docs: list) -> list:
        self.docs.extend(docs)
        return [f"stored-{index}" for index in range(len(docs))]

    def supersede_playbook_memory(self, name, key, new_counts=None, new_steps=None, new_text=None) -> dict:
        return {
            "deleted": 0,
            "replaced": [],
            "inherited": {"success_count": 0, "fail_count": 0},
            "snapshot": [],
            "diverged": False,
            "variants": [],
        }

    def restore_memory_snapshot(self, name: str, snapshot: list) -> list:
        return []


def test_add_memory_carries_project_metadata_through(monkeypatch):
    dm = _AddMemoryDM()
    monkeypatch.setattr(mcp, "_dm", dm, raising=False)
    monkeypatch.setattr(mcp, "get_manager", lambda: dm, raising=False)
    monkeypatch.setattr(mcp, "_require_dataset_acl", lambda name: None, raising=False)
    monkeypatch.setattr(mcp, "_require_playbook_write", lambda name: None, raising=False)
    monkeypatch.setattr(mcp, "_resolve_and_unlock", lambda dm_, name, pw: None, raising=False)
    monkeypatch.setattr(mcp, "_resolve_playbook_dataset", lambda name=None, password=None: "team-playbooks", raising=False)
    monkeypatch.setattr(mcp, "_playbook_password_for", lambda password=None, ds_name=None: None, raising=False)
    monkeypatch.setattr(mcp, "_playbook_caller_name", lambda: "alice", raising=False)
    signature = "deploy the gateway chart"
    result = json.loads(
        asyncio.run(
            mcp.add_memory(
                text="## Playbook\n1. run helm dependency update",
                metadata={
                    "kind": "playbook",
                    "source": "gateway:distiller",
                    "project": "sqlhandler",
                    "playbook_key": playbook.playbook_key(signature),
                    "task_signature": signature,
                    "steps": ["run helm dependency update"],
                    "success_count": 999,
                    "author_identity": "mallory",
                },
            )
        )
    )
    assert result["dataset"] == "team-playbooks"
    assert len(dm.docs) == 1
    doc = dm.docs[0]
    assert doc["project"] == "sqlhandler", "project is not server-owned and must survive"
    assert doc["memory_kind"] == "playbook"
    assert doc["author_identity"] == "alice", "server-derived provenance overrides a forged value"
    assert doc["success_count"] == 0 and doc["fail_count"] == 0


def test_recall_cross_scope_dedupe_still_prefers_shared_and_keeps_variants(monkeypatch):
    signature = "recover a stuck pod"
    dm = _PlaybookDM(
        lexical={
            SHARED: [
                ("shared-s1", _payload(signature, ["check finalizers", "check webhook"], success=2, fail=0)),
                ("shared-s2", _payload(signature, ["restart the pod"], success=1, fail=0)),
            ],
            PERSONAL: [
                ("personal-dup", _payload(signature, ["check finalizers", "check webhook"], success=9, fail=0)),
                ("personal-only", _payload("renew a tls cert", ["check expiry"], success=3, fail=0)),
            ],
        },
        embed=False,
    )
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall(signature)
    assert out["scopes"] == [{"scope": "shared", "dataset": SHARED}, {"scope": "personal", "dataset": PERSONAL}]
    assert out["dataset"] == PERSONAL and out["playbook_dataset"] == SHARED
    assert _ids(out) == ["shared-s1", "shared-s2"], "the shared copy wins the cross-scope dedupe even with worse counters"
    assert "personal-dup" not in _ids(out)
    assert all(record["scope"] == "shared" and record["dataset"] == SHARED for record in out["records"])
    assert out["conflicts"], "divergent procedures for one signature are kept and reported"
    assert {variant["memory_id"] for variant in out["conflicts"][0]["variants"]} == {"shared-s1", "shared-s2"}


def test_recall_record_schema_is_stable_on_matched_and_fallback_paths(monkeypatch):
    """Every returned record (matched and fallback) carries the gateway contract fields."""
    signature = "rotate the service token"
    dm = _PlaybookDM(
        lexical={
            SHARED: [
                ("proven", _payload(signature, ["drain", "rotate"], success=9, fail=2)),
                ("unproven", _payload(signature, ["drain", "rotate"], success=0, fail=0)),
                ("failed", _payload(signature, ["restart the pod"], success=0, fail=1)),
                ("unrelated", _payload("compress archive volumes", ["tar"], success=200)),
            ]
        },
        embed=False,
    )
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        matched = _recall(signature)
    assert matched["records"], "matched path must carry records"
    assert any(record["matched"] for record in matched["records"])
    assert "Ranked by relevance and evidence" in matched["note"]
    assert "at equal utility" in matched["note"]
    assert "unproven playbooks sort after proven" not in matched["note"], (
        "the note must not claim unproven always sorts after proven (ranking is utility-first)"
    )
    for record in matched["records"]:
        _assert_recall_record_schema(record)
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        fallback = _recall("zzz unrelated words")
    assert fallback["records"], "fallback path must carry records"
    assert all(record["matched"] is False for record in fallback["records"])
    assert all(record["relevance"] == 0.0 for record in fallback["records"])
    assert "matched this task lexically or semantically" in fallback["note"]
    for record in fallback["records"]:
        _assert_recall_record_schema(record)


def test_recall_cross_scope_dedupe_carries_dropped_personal_semantic_score(monkeypatch):
    """Reviewer F3: the else branch of cross-scope dedupe keeps the dropped personal
    duplicate's semantic_score on the surviving shared record (mirror of the shared-wins
    carry-over), so a procedure present in both scopes still matches on a dense-only signal."""
    task = "renew the ingress tls certificate"
    shared_payload = _payload("rotate a service token", ["drain traffic", "rotate token"])
    personal_payload = _payload("rotate a service token", ["drain traffic", "rotate token"])
    dm = _PlaybookDM(
        lexical={SHARED: [("shared-copy", shared_payload)], PERSONAL: [("personal-copy", personal_payload)]},
        semantic={
            SHARED: [],
            PERSONAL: [
                _sem_point(
                    "personal-copy",
                    "rotate a service token",
                    ["drain traffic", "rotate token"],
                    score=0.9,
                )
            ],
        },
    )
    with _recall_env(monkeypatch, dm):
        out = _recall(task)
    assert _ids(out) == ["shared-copy"], "shared copy wins the dedupe; the personal duplicate is dropped"
    record = out["records"][0]
    assert record["scope"] == "shared" and record["dataset"] == SHARED
    assert record["lex_coverage"] == 0.0
    assert record["semantic_score"] == pytest.approx(0.9), "dropped personal copy semantic score must carry over"
    assert record["relevance"] == pytest.approx(0.9)
    assert record["matched"] is True
    assert "Ranked by relevance and evidence" in out["note"]
    assert "personal-copy" not in _ids(out)


# ===========================================================================
# 6. 7.2.0 near-duplicate collapse (cross-session wave variants)
# ===========================================================================


def test_content_jaccard_and_collapse_threshold_boundaries():
    assert playbook.content_jaccard("alpha beta gamma", "alpha beta delta epsilon zeta") == pytest.approx(1 / 3)
    assert playbook.content_jaccard("alpha beta gamma", "alpha eta") == pytest.approx(0.25)
    assert playbook.content_jaccard("the of and", "the of and") == 0.0
    records = [
        {"memory_id": "a", "task_signature": "alpha beta gamma", "steps": ["x"]},
        {"memory_id": "b", "task_signature": "alpha beta delta epsilon zeta", "steps": ["y"]},
        {"memory_id": "c", "task_signature": "alpha eta", "steps": ["z"]},
    ]
    # a-b = 1/3 (>= .30) clusters; a-c = .25 and b-c = 1/6 stay separate.
    kept, dropped = playbook.collapse_near_duplicates(records, 0.30)
    assert [r["memory_id"] for r in kept] == ["a", "c"] and dropped == 1
    # At .25 the .25 edge joins transitively: a-b-c become one cluster.
    kept25, dropped25 = playbook.collapse_near_duplicates(records, 0.25)
    assert [r["memory_id"] for r in kept25] == ["a"] and dropped25 == 2
    assert playbook.collapse_near_duplicates(records, 0)[1] == 0
    # Conflict exemption: same playbook_key + different steps is a deliberate
    # same-signature disagreement, never collapsed even at Jaccard 1.0.
    conflict = [
        {"memory_id": "p", "task_signature": "recover a stuck pod", "steps": ["check finalizers"]},
        {"memory_id": "q", "task_signature": "recover a stuck pod", "steps": ["restart the pod"]},
    ]
    kept_c, dropped_c = playbook.collapse_near_duplicates(conflict, 0.30)
    assert [r["memory_id"] for r in kept_c] == ["p", "q"] and dropped_c == 0
    # Same key + same steps (chunk / duplicate copies) DO collapse.
    chunks = [
        {"memory_id": "c1", "task_signature": "recover a stuck pod", "steps": ["check finalizers"]},
        {"memory_id": "c2", "task_signature": "recover a stuck pod", "steps": ["  CHECK   finalizers "]},
    ]
    kept_ch, dropped_ch = playbook.collapse_near_duplicates(chunks, 0.30)
    assert [r["memory_id"] for r in kept_ch] == ["c1"] and dropped_ch == 1


def _near_dup_dm():
    """3 wave variants (pairwise content-Jaccard 1/3) + 2 distinct records (~.09).

    Task "gateway" matches all five (every signature contains it), so ranking is
    evidence-first: v1 9/2 > d1 3/0 > v2 1/0 > v3 0/0 > d2 0/1 (failed last).
    """
    rows = [
        ("v1", _payload("gateway istio mesh sidecar ingress egress", ["step one"], success=9, fail=2)),
        ("v2", _payload("gateway istio mesh policy canary telemetry", ["step two"], success=1, fail=0)),
        ("v3", _payload("gateway mesh sidecar policy virtualservice jaeger", ["step three"], success=0, fail=0)),
        ("d1", _payload("gateway sourdough recipe baking crust flour", ["step four"], success=3, fail=0)),
        ("d2", _payload("gateway postgres backup restore wal vacuum", ["step five"], success=0, fail=1)),
    ]
    return _PlaybookDM(lexical={SHARED: rows}, embed=False)


def test_recall_collapses_near_duplicate_variants_to_best_ranked_member(monkeypatch):
    dm = _near_dup_dm()
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall("gateway")
    assert _ids(out) == ["v1", "d1", "d2"], "v2/v3 collapse into v1; distinct d1/d2 survive"
    assert out["count"] == 3
    assert out["collapsed_variants"] == 2
    assert out["conflicts"] == [], "no conflicts among the returned records"
    assert "; 2 near-duplicate variant(s) collapsed to the best-ranked member" in out["note"]
    assert all(record["matched"] is True for record in out["records"])
    assert "v2" not in _ids(out) and "v3" not in _ids(out)


def test_recall_fallback_path_also_collapses_near_duplicates(monkeypatch):
    dm = _near_dup_dm()
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall("zzz unrelated words")
    assert _ids(out) == ["v1", "d1", "d2"]
    assert out["count"] == 3
    assert out["collapsed_variants"] == 2
    assert all(record["matched"] is False and record["relevance"] == 0.0 for record in out["records"])
    assert "matched this task lexically or semantically" in out["note"]
    assert "; 2 near-duplicate variant(s) collapsed to the best-ranked member" in out["note"]


def test_recall_neardup_env_zero_disables_collapse(monkeypatch):
    dm = _near_dup_dm()
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0", RAG_PLAYBOOK_NEARDUP_JACCARD="0"):
        out = _recall("gateway", k=10)
    assert _ids(out) == ["v1", "d1", "v2", "v3", "d2"], "0 disables the collapse: all five returned"
    assert out["collapsed_variants"] == 0
    assert "near-duplicate variant(s) collapsed" not in out["note"]


def test_recall_pairs_at_or_below_025_are_not_collapsed_by_default(monkeypatch):
    """Jaccard 0.25 (alpha beta vs alpha gamma delta) is below the .30 default."""
    dm = _PlaybookDM(
        lexical={
            SHARED: [
                ("low-a", _payload("alpha beta", ["x"])),
                ("low-b", _payload("alpha gamma delta", ["y"])),
            ]
        },
        embed=False,
    )
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0"):
        out = _recall("alpha")
    assert sorted(_ids(out)) == ["low-a", "low-b"], "a .25 pair must never collapse at the .30 default"
    assert out["collapsed_variants"] == 0
    assert "near-duplicate variant(s) collapsed" not in out["note"]
    # Raising nothing, lowering the threshold to exactly .25 does collapse it.
    with _recall_env(monkeypatch, dm, RAG_PLAYBOOK_SEMANTIC="0", RAG_PLAYBOOK_NEARDUP_JACCARD="0.25"):
        collapsed = _recall("alpha")
    assert _ids(collapsed) == ["low-a"]
    assert collapsed["collapsed_variants"] == 1
    assert "; 1 near-duplicate variant(s) collapsed to the best-ranked member" in collapsed["note"]

