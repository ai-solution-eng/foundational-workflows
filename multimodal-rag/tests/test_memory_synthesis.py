"""Tests for memory_synthesis — the pure planner and the guarded executor."""

from __future__ import annotations

import pytest

from multimodal_rag import memory_consolidation, memory_synthesis


def _record(
    memory_id: str, project: str, body: str = "", kind: str = "project-summary", ts: str = "2026-11-01T00:00:00+00:00"
) -> dict:
    header = f"[MEMORY INDEX | project: {project} | type: session-summary | topics: alpha,beta]"
    text = header + "\n" + (body or f"## What we did\nbody {memory_id}")
    return {"memory_id": memory_id, "page_content": text, "metadata": {"memory_kind": kind, "memory_ts": ts}}


class FakeDM:
    """Minimal DatasetManager stand-in: records adds and deletes."""

    def __init__(self, store_nothing: bool = False, fail_add: bool = False) -> None:
        self.store_nothing = store_nothing
        self.fail_add = fail_add
        self.added: list[dict] = []
        self.deleted: list[str] = []

    def add_documents(self, dataset: str, documents: list[dict]) -> list[str]:
        if self.fail_add:
            raise RuntimeError("boom")
        self.added.extend(documents)
        if self.store_nothing:
            return []
        return [f"new-{len(self.added)}"]

    def delete_documents(self, dataset: str, ids: list[str]) -> int:
        self.deleted.extend(ids)
        return len(ids)


# ---------------------------------------------------------------------------
# Headers and index
# ---------------------------------------------------------------------------


def test_parse_memory_header_splits_the_index_line() -> None:
    parsed = memory_synthesis.parse_memory_header(
        "[MEMORY INDEX | project: pcai-llm-gateway | type: session-summary | topics: routing, dns-error]\nbody"
    )
    assert parsed["project"] == "pcai-llm-gateway"
    assert parsed["type"] == "session-summary"
    assert parsed["topics"] == ["routing", "dns-error"]


def test_parse_memory_header_missing_returns_empty() -> None:
    assert memory_synthesis.parse_memory_header("no header here") == {"project": "", "type": "", "topics": []}


def test_build_index_clusters_unheadered_records_under_unknown() -> None:
    index = memory_synthesis.build_index([{"memory_id": "a", "page_content": "plain", "metadata": {}}])
    assert index[0]["project"] == memory_synthesis.UNKNOWN_PROJECT
    assert index[0]["chars"] == len("plain")


def test_build_index_skips_non_dicts() -> None:
    assert memory_synthesis.build_index([None, "x", {"memory_id": "a"}]) == [
        {
            "memory_id": "a",
            "project": memory_synthesis.UNKNOWN_PROJECT,
            "type": "",
            "topics": [],
            "kind": "",
            "memory_ts": "",
            "session_id": "",
            "chars": 0,
            "protected": False,
        }
    ]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def test_plan_groups_by_project_and_skips_small_clusters() -> None:
    records = [_record(f"big{i}", "big") for i in range(10)]
    records += [_record("small0", "small")]
    plan = memory_synthesis.plan_synthesis(memory_synthesis.build_index(records), config={"min_cluster_size": 8})
    assert [cluster["project"] for cluster in plan["clusters"]] == ["big"]
    assert plan["clusters"][0]["member_count"] == 10
    assert plan["skipped"] == [{"project": "small", "reason": "below-min-cluster-size", "member_count": 1}]


def test_plan_never_includes_protected_records() -> None:
    records = [_record(f"s{i}", "proj") for i in range(9)]
    records.append(_record("pb", "proj", kind="playbook"))
    plan = memory_synthesis.plan_synthesis(memory_synthesis.build_index(records), config={"min_cluster_size": 2})
    members = {memory_id for cluster in plan["clusters"] for memory_id in cluster["member_ids"]}
    assert "pb" not in members
    assert plan["stats"]["protected_records"] == 1


def test_plan_splits_a_cluster_by_char_budget() -> None:
    # max_cluster_chars is clamped to a 10k floor on purpose (a config must not
    # be able to make absurdly small calls), so the budget has to be >= 10000.
    records = [_record(f"r{i}", "proj", body="x" * 4000) for i in range(6)]
    plan = memory_synthesis.plan_synthesis(
        memory_synthesis.build_index(records),
        config={"min_cluster_size": 2, "max_cluster_chars": 10_000},
    )
    assert len(plan["clusters"]) == 3
    assert all(cluster["chars"] <= 10_000 for cluster in plan["clusters"])


def test_plan_card_count_is_bounded() -> None:
    records = [_record(f"r{i}", "proj") for i in range(100)]
    plan = memory_synthesis.plan_synthesis(
        memory_synthesis.build_index(records),
        config={"min_cluster_size": 2, "records_per_card": 10, "max_cards_per_cluster": 3},
    )
    assert plan["clusters"][0]["target_cards"] == 3


def test_plan_reports_ignored_config_keys() -> None:
    plan = memory_synthesis.plan_synthesis([], config={"not_a_knob": 1})
    assert plan["ignored_config_keys"] == ["not_a_knob"]


def test_plan_is_deterministic() -> None:
    records = [_record(f"r{i}", "proj") for i in range(12)]
    index = memory_synthesis.build_index(records)
    assert memory_synthesis.plan_synthesis(index) == memory_synthesis.plan_synthesis(index)


def test_protected_kinds_match_the_lifecycle_module() -> None:
    assert memory_synthesis.PROTECTED_KINDS == memory_consolidation.PROTECTED_KINDS


# ---------------------------------------------------------------------------
# JSON extraction


def test_extract_json_object_handles_prose_and_fences() -> None:
    assert memory_synthesis.extract_json_object('sure: {"cards": []} done') == {"cards": []}
    assert memory_synthesis.extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_object_returns_none_on_garbage() -> None:
    assert memory_synthesis.extract_json_object("no json at all") is None
    assert memory_synthesis.extract_json_object('{"broken": ') is None


# ---------------------------------------------------------------------------
# Record builders


def test_build_merged_record_requires_provenance() -> None:
    with pytest.raises(ValueError):
        memory_synthesis.build_merged_record(
            text="x", project="p", merged_from_ids=[], memory_ts="2026-11-01T00:00:00+00:00", pass_id="pass1"
        )


def test_build_merged_record_carries_the_audit_trail() -> None:
    record = memory_synthesis.build_merged_record(
        text="merged",
        project="proj",
        merged_from_ids=["a", "b"],
        memory_ts="2026-11-20T00:00:00+00:00",
        pass_id="pass1",
    )
    meta = record
    assert meta["merged_from_ids"] == ["a", "b"]
    assert meta["merged_from"] == "2 sessions proj 2026-11-20"
    assert meta["pass_id"] == "pass1"
    assert meta["prompt_version"] == memory_synthesis.PROMPT_VERSION


def test_playbook_candidate_is_unproven_and_not_a_playbook() -> None:
    record = memory_synthesis.build_playbook_candidate(
        task_signature="redeploy the gateway",
        applies_when=["after a values change"],
        steps=["helm upgrade", "watch rollout"],
        failure_modes=["stale image tag"],
        evidence_ids=["a"],
        project="proj",
        memory_ts="2026-11-20T00:00:00+00:00",
        pass_id="pass1",
    )
    meta = record
    assert meta["memory_kind"] == memory_synthesis.PLAYBOOK_CANDIDATE_KIND
    assert meta["memory_kind"] != "playbook"
    assert meta["success_count"] == 0 and meta["fail_count"] == 0
    assert meta["outcome_source"] == "inferred"
    assert "UNPROVEN" in record["text"]


def test_build_playbook_candidate_requires_a_signature() -> None:
    with pytest.raises(ValueError):
        memory_synthesis.build_playbook_candidate(
            task_signature="   ",
            applies_when=[],
            steps=[],
            failure_modes=[],
            evidence_ids=[],
            project="p",
            memory_ts="2026-11-20T00:00:00+00:00",
            pass_id="pass1",
        )


# ---------------------------------------------------------------------------
# The deletion invariant


def _addition(ids: list[str]) -> dict:
    return memory_synthesis.build_merged_record(
        text="merged card",
        project="proj",
        merged_from_ids=ids,
        memory_ts="2026-11-20T00:00:00+00:00",
        pass_id="pass1",
    )


def test_dry_run_touches_nothing() -> None:
    dm = FakeDM()
    result = memory_synthesis.apply_synthesis(dm, "mem", additions=[_addition(["a"])], deletions=["a"])
    assert dm.added == [] and dm.deleted == []
    assert result["would_add"] == 1
    assert result["would_delete"] == ["a"]


def test_deletion_requires_coverage_by_a_merged_card() -> None:
    dm = FakeDM()
    result = memory_synthesis.apply_synthesis(
        dm, "mem", additions=[_addition(["a"])], deletions=["a", "orphan"], dry_run=False
    )
    assert "orphan" in result["skipped_uncovered"]
    assert dm.deleted == ["a"]


def test_protected_ids_are_never_deleted() -> None:
    dm = FakeDM()
    result = memory_synthesis.apply_synthesis(
        dm, "mem", additions=[_addition(["a", "pb"])], deletions=["a", "pb"], dry_run=False, protected_ids=["pb"]
    )
    assert result["skipped_protected"] == ["pb"]
    assert dm.deleted == ["a"]


def test_sources_survive_when_the_add_stored_nothing() -> None:
    dm = FakeDM(store_nothing=True)
    result = memory_synthesis.apply_synthesis(dm, "mem", additions=[_addition(["a"])], deletions=["a"], dry_run=False)
    assert dm.deleted == []
    assert any("near-duplicate" in error for error in result["errors"])


def test_sources_survive_when_the_add_raises() -> None:
    dm = FakeDM(fail_add=True)
    result = memory_synthesis.apply_synthesis(dm, "mem", additions=[_addition(["a"])], deletions=["a"], dry_run=False)
    assert dm.deleted == []
    assert result["errors"]


def test_addition_without_provenance_is_rejected() -> None:
    dm = FakeDM()
    result = memory_synthesis.apply_synthesis(
        dm, "mem", additions=[{"page_content": "x", "metadata": {}}], deletions=[], dry_run=False
    )
    assert result["rejected_additions"][0]["reason"] == "no-merged-from-ids"
    assert dm.added == []


def test_empty_text_addition_is_rejected() -> None:
    dm = FakeDM()
    bad = {"page_content": "   ", "metadata": {"merged_from_ids": ["a"]}}
    result = memory_synthesis.apply_synthesis(dm, "mem", additions=[bad], deletions=[], dry_run=False)
    assert result["rejected_additions"][0]["reason"] == "empty-text"


def test_a_built_card_is_ingestible_by_the_real_pipeline() -> None:
    """The 2026-12-01 regression: a nested {page_content, metadata} card is
    dropped by rag_system._normalize_doc/_has_embeddable_content, so
    add_documents returned [] and a 303-card plan applied to 0 additions.
    This pins the card shape against the ACTUAL normaliser, not a fake."""
    from multimodal_rag.rag_system import MultimodalRAG, _has_embeddable_content

    card = memory_synthesis.build_merged_record(
        text="[MEMORY INDEX | project: p | type: session-summary]\nbody",
        project="p",
        merged_from_ids=["a", "b"],
        memory_ts="2026-12-01T00:00:00+00:00",
        pass_id="pass1",
    )
    normalized = MultimodalRAG._normalize_doc(card)
    assert _has_embeddable_content(normalized, {"text"}) is True
    # Provenance must survive normalisation into the stored payload.
    assert normalized["merged_from_ids"] == ["a", "b"]
    assert normalized["memory_kind"] == "project-summary"


def test_a_legacy_nested_card_is_flattened_before_ingest() -> None:
    legacy = {
        "page_content": "[MEMORY INDEX | project: p]\nbody",
        "metadata": {"merged_from_ids": ["a"], "memory_kind": "project-summary"},
    }
    flat = memory_synthesis._flatten_addition(legacy)
    assert flat["text"].startswith("[MEMORY INDEX")
    assert flat["merged_from_ids"] == ["a"]
    assert "page_content" not in flat and "metadata" not in flat


def test_card_target_is_per_part_not_per_project() -> None:
    """A project split into parts must not multiply its card target.

    The 2026-12-01 run planned 389 cards for 1,027 records because the
    project-wide target was reused for EVERY part; splitting a project into 14
    parts asked for 14x the cards, which is why the store only shrank 3.4x
    instead of ~7x.
    """
    records = [_record(f"r{i}", "proj", body="x" * 4000) for i in range(6)]
    plan = memory_synthesis.plan_synthesis(
        memory_synthesis.build_index(records),
        config={
            "min_cluster_size": 2,
            "max_cluster_chars": 10_000,
            "records_per_card": 2,
            "max_cards_per_cluster": 6,
        },
    )
    # 6 records split into 3 parts of 2; each part asks ceil(2/2)=1 card.
    # The old behaviour asked min(ceil(6/2)=3, part size 2) = 2 per part = 6.
    assert len(plan["clusters"]) == 3
    assert [cluster["target_cards"] for cluster in plan["clusters"]] == [1, 1, 1]
    assert plan["stats"]["cards_planned"] == 3
