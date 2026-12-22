"""Memory synthesis — rewrite a growing store into a smaller, curated one.

The lifecycle pass in :mod:`multimodal_rag.memory_consolidation` decides what a
memory is worth *later*: it scores, archives on access evidence, and reports
contradictions.  It deliberately never MERGES, because merging needs a model
that can read and write prose.  This module is that second half.

Why merging is the right operation here
---------------------------------------
Measured on the 2026-11-16 store (965 docs): 890 of them are one
``project-summary`` per session, and pairwise text similarity across the 393
summaries of the largest project is p50 0.097, max 0.231.  They are not
duplicates — they are a fragmented history of the same project.  Dedupe and
decay both leave that untouched; only rewriting N sessions into one card
reduces it.

Two stages, because the whole store does not fit in one call
-----------------------------------------------------------
* **stage 1 — plan from headers.**  Every memory opens with
  ``[MEMORY INDEX | project: <p> | type: <t> | topics: a,b,c]``.  The headers
  of the whole store are cheap (a few tens of thousands of tokens), so the
  grouping decision is made on headers, never on full text.
* **stage 2 — rewrite one cluster at a time.**  Only the clusters chosen in
  stage 1 are expanded to full text, and each is rewritten by its own call.

This is the same map-reduce shape the session distiller already uses on
transcripts, applied one level up: over memories instead of messages.

Guards that are NOT negotiable
------------------------------
* ``plan_synthesis`` is pure: no clock, no I/O, no network.  The LLM calls and
  the store live in the executor, so the policy is testable with fixed input.
* a record may be deleted ONLY if some new card names it in
  ``metadata.merged_from_ids``.  Nothing is dropped that the merged set does
  not cover — that invariant is what makes a lossy rewrite auditable.
* ``playbook`` records are never deleted here (they are protected: their value
  is their empirical counters), and a generated procedure is born
  ``playbook-candidate`` with 0/0 counters and ``outcome_source: "inferred"``.
  A model writing a playbook is a model grading itself; the store ranks by
  evidence, so an unproven candidate must sort last, not masquerade as proven.
"""

from __future__ import annotations

import inspect
import json
import math
import re
from typing import Any

#: Bumped whenever the prompts change.  Stored on every card this pass writes,
#: so a re-run that produces different output is distinguishable from a run
#: that merely re-did the same work.
PROMPT_VERSION = "memory-synthesis-v1"

#: Kinds a synthesis pass must never delete.  Mirrors
#: :data:`multimodal_rag.memory_consolidation.PROTECTED_KINDS`; duplicated here
#: rather than imported so this module stays dependency-free, and a test pins
#: the two lists equal.
PROTECTED_KINDS = ("playbook",)

#: ``memory_kind`` written for a generated procedure.  NEVER "playbook": that
#: kind is protected from decay and is ranked by empirical counters, so a
#: machine-written guess must not enter it.
PLAYBOOK_CANDIDATE_KIND = "playbook-candidate"

#: ``metadata.outcome_source`` for anything this pass infers.  The store's
#: playbook module treats "assessed" as a model grading itself, which is the
#: exact failure mode this value exists to prevent.
INFERRED_SOURCE = "inferred"

#: ``metadata.source`` for merged cards, matching the October curation wave so
#: provenance stays one vocabulary.
CURATION_SOURCE = "dsh-curation"

#: Cards per batched ingest call in :func:`apply_synthesis`.  A 300-card pass
#: used to run one full ingest per card (~300 embed calls, ~300 locked
#: meta.json writes); 32 cards per call cuts that ~32x while keeping each
#: chunk's failure domain small enough to fall back per-card.
APPLY_CHUNK_SIZE = 32

DEFAULT_CONFIG: dict[str, Any] = {
    #: A cluster smaller than this is left alone — merging four summaries saves
    #: little and costs a full call.
    "min_cluster_size": 8,
    #: Roughly how many source summaries one merged card should absorb.  The
    #: card count for a cluster is ceil(n / this), bounded by max_cards.
    "records_per_card": 12,
    "max_cards_per_cluster": 6,
    #: Chars of full text per rewrite call.  Deliberately far below the
    #: distiller's 200k: the distiller reads 200k chars to write ~2k tokens,
    #: whereas a rewrite must ingest the same 200k AND write several dense
    #: cards.  A real run on 2026-12-01 stalled on a 198k-char cluster and
    #: produced 6 cards where 20 were asked for, so 60k is the default and the
    #: caller can raise it per plan.
    "max_cluster_chars": 60_000,
    "header_preview_chars": 160,
    "max_headers_per_plan_call": 400,
}

_HEADER = re.compile(
    r"\[MEMORY INDEX\s*\|\s*project:\s*([^|\]]+?)\s*\|\s*type:\s*([^|\]]+?)\s*\|\s*topics:\s*([^|\]]*)\]",
    re.IGNORECASE,
)
_WS = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Reading the store
# ---------------------------------------------------------------------------


def _meta_of(record: dict) -> dict:
    meta = record.get("metadata")
    return meta if isinstance(meta, dict) else record


def _text_of(record: dict) -> str:
    for key in ("page_content", "text", "content"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _kind_of(record: dict) -> str:
    meta = _meta_of(record)
    return str(meta.get("memory_kind") or meta.get("kind") or "").strip().lower()


def parse_memory_header(text: str) -> dict[str, Any]:
    """Split the store's index header into ``{project, type, topics}``.

    The header is embedded, so it is the cheapest clustering key the store has.
    A record without one returns empty fields and clusters under
    ``UNKNOWN_PROJECT`` rather than being guessed at.
    """
    match = _HEADER.search(text or "")
    if not match:
        return {"project": "", "type": "", "topics": []}
    topics = [part.strip().lower() for part in (match.group(3) or "").split(",")]
    return {
        "project": _WS.sub(" ", match.group(1).strip().lower()),
        "type": _WS.sub(" ", match.group(2).strip().lower()),
        "topics": [topic for topic in topics if topic],
    }


UNKNOWN_PROJECT = "unknown"


def build_index(records: list[dict]) -> list[dict[str, Any]]:
    """Project raw records into the rows the planner reasons over.

    Pure: no clock, no I/O.  ``chars`` is the full text length, which is what
    the executor uses to split a cluster into bounded calls.
    """
    index: list[dict[str, Any]] = []
    for record in records or []:
        if not isinstance(record, dict):
            continue
        meta = _meta_of(record)
        text = _text_of(record)
        header = parse_memory_header(text)
        kind = _kind_of(record)
        index.append(
            {
                "memory_id": str(record.get("memory_id") or record.get("id") or ""),
                "project": header["project"] or UNKNOWN_PROJECT,
                "type": header["type"],
                "topics": header["topics"],
                "kind": kind,
                "memory_ts": str(meta.get("memory_ts") or ""),
                "session_id": str(meta.get("session_id") or ""),
                "chars": len(text),
                "protected": kind in PROTECTED_KINDS,
            }
        )
    return index


# ---------------------------------------------------------------------------
# Planning (pure)
# ---------------------------------------------------------------------------


def _clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, number))


def _config(config: dict | None) -> tuple[dict[str, Any], list[str]]:
    """Merge *config* over DEFAULT_CONFIG, reporting keys that were ignored.

    An unknown key is echoed rather than silently accepted: a typo in a config
    knob must not look like policy that took effect (same rule as
    :func:`memory_consolidation.plan_consolidation`).
    """
    cfg = dict(DEFAULT_CONFIG)
    ignored: list[str] = []
    for key, value in (config or {}).items():
        if key in cfg:
            cfg[key] = value
        else:
            ignored.append(str(key))
    cfg["min_cluster_size"] = _clamp_int(cfg["min_cluster_size"], 8, 2, 10_000)
    cfg["records_per_card"] = _clamp_int(cfg["records_per_card"], 12, 1, 1_000)
    cfg["max_cards_per_cluster"] = _clamp_int(cfg["max_cards_per_cluster"], 6, 1, 1_000)
    cfg["max_cluster_chars"] = _clamp_int(cfg["max_cluster_chars"], 60_000, 10_000, 2_000_000)
    cfg["header_preview_chars"] = _clamp_int(cfg["header_preview_chars"], 160, 20, 4_000)
    cfg["max_headers_per_plan_call"] = _clamp_int(cfg["max_headers_per_plan_call"], 400, 10, 5_000)
    return cfg, ignored


def plan_synthesis(index: list[dict], *, config: dict | None = None) -> dict:
    """Group indexed memories into rewrite clusters.

    Returns::

        {"clusters": [...], "skipped": [...], "stats": {...}, "ignored_config_keys": [...]}

    Each cluster is one project (the store's own ``project:`` slug) whose
    membership is then split into parts bounded by ``max_cluster_chars``, so no
    single rewrite call is unbounded.  A cluster smaller than
    ``min_cluster_size`` is skipped: merging four summaries saves little and
    costs a full call.

    ``protected`` records (playbooks) are excluded from every cluster.  Their
    value is their empirical counters, so they are never rewritten away.

    This function performs NO LLM call and reads no clock — it is the
    deterministic half of the pass, and the whole policy is testable against
    fixed input.
    """
    cfg, ignored = _config(config)
    rows = [row for row in index or [] if isinstance(row, dict) and row.get("memory_id")]
    by_project: dict[str, list[dict]] = {}
    skipped: list[dict[str, Any]] = []
    protected_count = 0
    for row in rows:
        if row.get("protected"):
            protected_count += 1
            continue
        by_project.setdefault(str(row.get("project") or UNKNOWN_PROJECT), []).append(row)

    clusters: list[dict[str, Any]] = []
    for project in sorted(by_project):
        members = by_project[project]
        members.sort(key=lambda row: str(row.get("memory_ts") or ""))
        if len(members) < cfg["min_cluster_size"]:
            skipped.append({"project": project, "reason": "below-min-cluster-size", "member_count": len(members)})
            continue
        for part, chunk in enumerate(_split_by_chars(members, cfg["max_cluster_chars"]), start=1):
            # The card target belongs to the PART, not the project.  Reusing the
            # project-wide target for every part multiplied the plan by the
            # number of parts: the 2026-12-01 run planned 389 cards for 1,027
            # records (2.6 per card) where records_per_card=12 implies ~86, and
            # so reduced the store only 3.4x instead of ~7x.
            part_cards = math.ceil(len(chunk) / cfg["records_per_card"])
            part_cards = max(1, min(part_cards, cfg["max_cards_per_cluster"]))
            clusters.append(
                {
                    "project": project,
                    "part": part,
                    "member_ids": [str(row["memory_id"]) for row in chunk],
                    "member_count": len(chunk),
                    "chars": sum(int(row.get("chars") or 0) for row in chunk),
                    "target_cards": part_cards,
                    "topic_hint": _topic_hint(chunk),
                }
            )

    stats = {
        "total_records": len(rows),
        "clusters": len(clusters),
        "records_to_merge": sum(cluster["member_count"] for cluster in clusters),
        "records_skipped": sum(entry["member_count"] for entry in skipped),
        "protected_records": protected_count,
        "chars_in": sum(cluster["chars"] for cluster in clusters),
        "cards_planned": sum(cluster["target_cards"] for cluster in clusters),
        "projects_merged": len({cluster["project"] for cluster in clusters}),
        "min_cluster_size": cfg["min_cluster_size"],
        "records_per_card": cfg["records_per_card"],
        "max_cluster_chars": cfg["max_cluster_chars"],
    }
    return {"clusters": clusters, "skipped": skipped, "stats": stats, "ignored_config_keys": ignored}


def _split_by_chars(rows: list[dict], limit: int) -> list[list[dict]]:
    """Greedily pack *rows* into parts no larger than *limit* characters.

    A single row bigger than the limit still gets its own part rather than
    being dropped: the executor splits the CALL, never the input.
    """
    parts: list[list[dict]] = []
    current: list[dict] = []
    size = 0
    for row in rows:
        chars = int(row.get("chars") or 0)
        if current and size + chars > limit:
            parts.append(current)
            current = []
            size = 0
        current.append(row)
        size += chars
    if current:
        parts.append(current)
    return parts


def _topic_hint(rows: list[dict]) -> list[str]:
    """Most frequent topics in a cluster — a cheap hint for the rewrite prompt."""
    counts: dict[str, int] = {}
    for row in rows:
        for topic in row.get("topics") or []:
            counts[str(topic)] = counts.get(str(topic), 0) + 1
    return [topic for topic, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:12]]


# ---------------------------------------------------------------------------
# Prompts (pure string builders — the caller owns the model call)
# ---------------------------------------------------------------------------


def header_plan_prompt(rows: list[dict], *, project: str, config: dict | None = None) -> str:
    """Stage 1: ask the model to group one project's HEADERS into themes.

    Only headers are sent, never bodies — the whole store's headers cost a few
    tens of thousands of tokens, so the expensive text is expanded only for the
    groups this call chooses.  The reply is advisory: :func:`plan_synthesis`
    already produced a deterministic fallback grouping, and a malformed reply
    simply leaves it in place.
    """
    cfg, _ = _config(config)
    limit = cfg["max_headers_per_plan_call"]
    lines: list[str] = []
    for row in rows[:limit]:
        lines.append(
            "  - id={id} ts={ts} topics={topics}".format(
                id=row.get("memory_id"),
                ts=row.get("memory_ts") or "?",
                topics=",".join(row.get("topics") or []) or "-",
            )
        )
    return "\n".join(
        [
            f"You are consolidating a personal long-term memory store. Project: {project}.",
            f"Below are {len(rows[:limit])} session summaries, headers only.",
            "Group them into themes that a single card could cover, and say how many",
            "cards each theme deserves. Group by SUBJECT MATTER, not by date.",
            'Reply with JSON only: {"groups": [{"label": str, "memory_ids": [str], "cards": int}]}',
            "",
            *lines,
        ]
    )


def cluster_rewrite_prompt(rows: list[dict], *, project: str, target_cards: int, text_of: Any) -> str:
    """Stage 2: rewrite one cluster of full texts into *target_cards* cards.

    ``text_of(row)`` supplies each body, so this stays pure and the caller
    decides how bodies are fetched.  The instructions that matter are the
    preservation rules: exact paths, digests, versions and error strings must
    survive verbatim, and the model must not invent.  Every card must name the
    ids it replaces — that list becomes ``merged_from_ids``, the audit trail
    and the only thing that can authorise a delete.
    """
    blocks: list[str] = []
    for row in rows:
        body = str(text_of(row) or "")
        blocks.append(f"=== memory_id={row.get('memory_id')} ts={row.get('memory_ts') or '?'} ===\n{body}")
    return "\n".join(
        [
            f"You are rewriting {len(rows)} session summaries of the project {project}",
            f"into exactly {target_cards} durable memory card(s).",
            "",
            "Rules:",
            "1. Keep every durable fact: exact paths, file names, versions, digests,",
            "   error strings, hostnames and numbers VERBATIM. Never paraphrase these.",
            "2. Never invent a fact. If the sources do not say it, omit it.",
            "3. Drop superseded detail and one-off narration; keep decisions, gotchas,",
            "   and how-to-proceed knowledge.",
            "4. Start each card with: [MEMORY INDEX | project: <p> | type: <t> | topics: a,b,c]",
            '5. Each card lists the source memory_ids it replaces in "supersedes".',
            "   Every source id must appear in exactly one card.",
            "",
            "Reply with JSON only:",
            '{"cards": [{"text": str, "topics": [str], "supersedes": [str]}]}',
            "",
            *blocks,
        ]
    )


def playbook_candidate_prompt(rows: list[dict], *, text_of: Any) -> str:
    """Ask for reusable procedures implied by a cluster.

    The reply is a CANDIDATE list, never a playbook.  A generated procedure is
    a hypothesis: it has never been executed, so it carries no counters and
    must not enter the protected ``playbook`` kind, where the store ranks by
    evidence and never decays a record.
    """
    blocks = [f"=== memory_id={row.get('memory_id')} ===\n{text_of(row)}" for row in rows]
    return "\n".join(
        [
            "Read the summaries below and extract any REUSABLE PROCEDURE that",
            "recurred. Only report a procedure that at least two summaries show.",
            "You are proposing candidates, not validated playbooks: never claim a",
            "success rate, never claim a procedure was verified.",
            "",
            "Reply with JSON only:",
            '{"candidates": [{"task_signature": str, "applies_when": [str],',
            '  "steps": [str], "failure_modes": [str], "evidence_ids": [str]}]}',
            "",
            *blocks,
        ]
    )


def extract_json_object(text: str) -> dict | None:
    """First balanced JSON object in *text*, or None.

    Models wrap JSON in prose or fences often enough that a bare json.loads is
    not a plan: this scans for the first brace and returns the first balanced
    object that parses.  A malformed reply returns None and the caller falls
    back to the deterministic plan rather than failing the pass.
    """
    source = str(text or "")
    start = source.find("{")
    while start != -1:
        depth = 0
        for position in range(start, len(source)):
            char = source[position]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(source[start : position + 1])
                    except (ValueError, TypeError):
                        break
                    return parsed if isinstance(parsed, dict) else None
        start = source.find("{", start + 1)
    return None


# ---------------------------------------------------------------------------
# Building the replacement records (pure)
# ---------------------------------------------------------------------------


def build_merged_record(
    *,
    text: str,
    project: str,
    merged_from_ids: list[str],
    memory_ts: str,
    pass_id: str,
    topics: list[str] | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> dict:
    """Build the payload for one merged card.

    ``merged_from_ids`` is mandatory and non-empty: it is the audit trail that
    makes a lossy rewrite reversible in review, and it is the ONLY thing that
    can authorise deleting the sources.
    """
    ids = [str(memory_id) for memory_id in merged_from_ids or [] if str(memory_id)]
    if not ids:
        raise ValueError("build_merged_record: merged_from_ids must be non-empty")
    # FLAT shape, not {"page_content": ..., "metadata": {...}}.  The ingest
    # pipeline normalises documents with rag_system._normalize_doc, which only
    # lifts a "content" key, then decides embeddability from a "text" key
    # (_has_embeddable_content).  A nested payload therefore reaches
    # add_documents as a document with NO text, is silently dropped, and the
    # write returns [] -- which is exactly how a 303-card plan applied to
    # 0 additions and 0 deletions on 2026-12-01.
    record: dict[str, Any] = {
        "text": str(text),
        "memory_kind": "project-summary",
        "memory_ts": memory_ts,
        "source": CURATION_SOURCE,
        "prompt_version": prompt_version,
        "pass_id": pass_id,
        "merged_from_ids": ids,
        "merged_from": f"{len(ids)} sessions {project} {str(memory_ts)[:10]}",
    }
    if topics:
        record["memory_tags"] = [str(topic) for topic in topics]
    return record


def build_playbook_candidate(
    *,
    task_signature: str,
    applies_when: list[str],
    steps: list[str],
    failure_modes: list[str],
    evidence_ids: list[str],
    project: str,
    memory_ts: str,
    pass_id: str,
    prompt_version: str = PROMPT_VERSION,
) -> dict:
    """Build a CANDIDATE procedure record.

    Counters are 0/0 and ``outcome_source`` is ``inferred`` by construction, so
    the store's empirical ranking sorts it last until a real session outcome
    stamps it.  The kind is ``playbook-candidate``, never ``playbook``: the
    latter is protected from decay, and a machine guess must not become
    permanently un-removable advice.
    """
    signature = str(task_signature or "").strip()
    if not signature:
        raise ValueError("build_playbook_candidate: task_signature must be non-empty")
    body = "\n".join(
        [
            f"[MEMORY INDEX | project: {project} | type: playbook-candidate | topics: procedure,candidate]",
            f"## Task signature\n{signature}",
            "## Applies when\n" + "\n".join(f"- {item}" for item in applies_when or []),
            "## Steps\n" + "\n".join(f"{index}. {step}" for index, step in enumerate(steps or [], start=1)),
            "## Failure modes\n" + "\n".join(f"- {item}" for item in failure_modes or []),
            "",
            "UNPROVEN: inferred from session summaries, never executed or verified.",
        ]
    )
    return {
        "text": body,
        "memory_kind": PLAYBOOK_CANDIDATE_KIND,
        "memory_ts": memory_ts,
        "source": CURATION_SOURCE,
        "prompt_version": prompt_version,
        "pass_id": pass_id,
        "task_signature": signature,
        "applies_when": [str(item) for item in applies_when or []],
        "steps": [str(item) for item in steps or []],
        "failure_modes": [str(item) for item in failure_modes or []],
        "evidence_ids": [str(item) for item in evidence_ids or []],
        "outcome": "inferred",
        "outcome_source": INFERRED_SOURCE,
        "success_count": 0,
        "fail_count": 0,
    }


# ---------------------------------------------------------------------------
# Applying (thin executor — the only place with a store)
# ---------------------------------------------------------------------------


def _flatten_addition(addition: Any) -> Any:
    """Rewrite the legacy {page_content, metadata} shape into the flat one.

    The ingest pipeline reads a document text from its "text" key, so a nested
    card is dropped as un-embeddable and the write returns no ids.  Proposals
    persisted by an older build carry that shape; flattening them here keeps an
    already-paid-for plan usable instead of applying to nothing.
    """
    if not isinstance(addition, dict):
        return addition
    meta = addition.get("metadata")
    if not isinstance(meta, dict):
        return addition
    text = addition.get("page_content")
    if not isinstance(text, str) or not text.strip():
        return addition
    flat = dict(meta)
    flat["text"] = text
    return flat


def apply_synthesis(
    dm: Any,
    dataset: str,
    *,
    additions: list[dict],
    deletions: list[str],
    dry_run: bool = True,
    protected_ids: Any = (),
    chunk_groups: dict[str, list[str]] | None = None,
) -> dict:
    """Write merged cards and delete exactly the sources they supersede.

    ``dry_run=True`` is the DEFAULT and touches nothing.

    The deletion invariant, enforced here and not only in the planner:

    * an id may be deleted ONLY if some addition names it in
      ``metadata.merged_from_ids`` — nothing is dropped that the merged set does
      not cover, so a rewrite can never quietly lose a memory;
    * a protected id (a ``playbook``) is never deleted, even if a hand-edited
      plan asks for it;
    * in a real run, ids are deleted only when the card covering them actually
      stored.  ``add_documents`` silently skips a near-duplicate (cosine >=
      ``RAG_DEDUP_THRESHOLD``), so a "successful" add that stored nothing must
      not authorise a delete — that is how a pass eats its own sources.

    Per-record failures are collected and do not abort the pass: a partial
    synthesis whose errors are reported beats an all-or-nothing run that loses
    the whole batch to one bad card.
    """
    protected = {str(memory_id) for memory_id in (protected_ids or ()) if str(memory_id)}

    # Accept proposals persisted BEFORE the flat-shape fix: flatten them here so
    # a plan built by an older build can still be applied rather than silently
    # writing nothing (which is what happened to a 303-card plan).
    additions = [_flatten_addition(addition) for addition in (additions or [])]

    valid_additions: list[tuple[dict, list[str]]] = []
    rejected_additions: list[dict[str, Any]] = []
    for addition in additions or []:
        if not isinstance(addition, dict):
            rejected_additions.append({"reason": "not-a-dict"})
            continue
        meta = _meta_of(addition)
        ids = [str(memory_id) for memory_id in (meta.get("merged_from_ids") or []) if str(memory_id)]
        if not _text_of(addition).strip():
            rejected_additions.append({"reason": "empty-text", "merged_from_ids": ids})
            continue
        if not ids:
            rejected_additions.append({"reason": "no-merged-from-ids"})
            continue
        valid_additions.append((addition, ids))

    requested = [str(memory_id) for memory_id in (deletions or []) if str(memory_id)]
    covered = {memory_id for _, ids in valid_additions for memory_id in ids}
    blocked_protected = [memory_id for memory_id in requested if memory_id in protected]
    uncovered = [memory_id for memory_id in requested if memory_id not in covered]
    deletable = [memory_id for memory_id in requested if memory_id in covered and memory_id not in protected]
    # SPLIT MEMORIES (fail closed).  A memory longer than MEMORY_MAX_TOKENS is
    # stored as several chunk points sharing one memory_ts.  Deleting a strict
    # subset of a chunk group orphans the remainder and breaks the provenance
    # of the card that claims to supersede it, so a partial group is kept
    # whole.  chunk_groups maps every id to its whole group (itself included);
    # when the caller cannot supply groups the pass behaves as before, which
    # is why the API layer re-derives them from a fresh scan at apply time.
    skipped_partial_split: list[str] = []
    if chunk_groups:
        requested_set = set(requested)
        kept: list[str] = []
        for memory_id in deletable:
            siblings = set(chunk_groups.get(memory_id) or ())
            if siblings and not siblings.issubset(requested_set):
                skipped_partial_split.append(memory_id)
                continue
            kept.append(memory_id)
        deletable = kept

    result: dict[str, Any] = {
        "applied": not dry_run,
        "dataset": dataset,
        "would_add": len(valid_additions),
        "would_delete": deletable if dry_run else [],
        "added_ids": [],
        "deleted": 0,
        "not_found": [],
        "rejected_additions": rejected_additions,
        "skipped_protected": blocked_protected,
        "skipped_uncovered": uncovered,
        "skipped_partial_split": skipped_partial_split,
        "errors": [],
    }
    if dry_run:
        return result

    successfully_covered: set[str] = set()

    def _add_per_card(chunk: list[tuple[dict, list[str]]]) -> None:
        """Per-card ingest path: full isolation, identical to the old loop."""
        for addition, ids in chunk:
            try:
                stored = dm.add_documents(dataset, [addition])
            except Exception as exc:  # reported, never fatal
                result["errors"].append(f"add_documents: {exc}")
                continue
            stored_ids = [str(point_id) for point_id in (stored or [])]
            if not stored_ids:
                # The dedup gate skipped it as a near-duplicate.  Nothing new
                # exists to replace the sources, so they must survive.
                result["errors"].append("add_documents: nothing stored (near-duplicate skipped) — sources kept")
                continue
            result["added_ids"].extend(stored_ids)
            successfully_covered.update(ids)

    # Batched apply (audit 2026-12-21 perf H2): cards are independent documents,
    # so a chunk of them can ride ONE ingest call.  Per-card coverage stays
    # exact because add_documents(return_report=True) maps stored point ids
    # back to each input document; a chunk that raises falls back to per-card
    # calls for THAT chunk only, and a manager without return_report support
    # (test doubles / older managers) keeps the historical per-card path.
    try:
        _supports_report = "return_report" in inspect.signature(dm.add_documents).parameters
    except (TypeError, ValueError):
        _supports_report = False

    if _supports_report:
        for start in range(0, len(valid_additions), APPLY_CHUNK_SIZE):
            chunk = valid_additions[start : start + APPLY_CHUNK_SIZE]
            try:
                report = dm.add_documents(dataset, [addition for addition, _ in chunk], return_report=True)
            except Exception:
                # Chunk failed: isolate per card for this chunk only.  Per-card
                # errors are reported exactly as before.
                _add_per_card(chunk)
                continue
            per_document = report.get("per_document") if isinstance(report, dict) else None
            if not isinstance(per_document, list) or len(per_document) != len(chunk):
                # Manager did not honour return_report per input (e.g. returned
                # a bare id list): fall back to per-card rather than guess a
                # stored-id -> source mapping.
                _add_per_card(chunk)
                continue
            for index, (addition, ids) in enumerate(chunk):
                stored_ids = [str(point_id) for point_id in (per_document[index] or [])]
                if not stored_ids:
                    result["errors"].append("add_documents: nothing stored (near-duplicate skipped) — sources kept")
                    continue
                result["added_ids"].extend(stored_ids)
                successfully_covered.update(ids)
    else:
        _add_per_card(valid_additions)

    final_deletions = [memory_id for memory_id in deletable if memory_id in successfully_covered]
    withheld = [memory_id for memory_id in deletable if memory_id not in successfully_covered]
    if withheld:
        result["skipped_uncovered"] = list(result["skipped_uncovered"]) + withheld
    if final_deletions:
        # Count what was ACTUALLY there.  ``delete_documents`` returns the number
        # of ids SUBMITTED, so re-applying an old plan reported "888 deleted"
        # over ids an earlier apply had already removed — and the response is the
        # only audit trail the admin gets, so it must not invent deletions.
        try:
            if hasattr(dm, "delete_documents_report"):
                report = dm.delete_documents_report(dataset, final_deletions)
                result["deleted"] = len(report.get("deleted") or [])
                result["not_found"] = list(report.get("not_found") or [])
            else:  # a test double, or an older manager
                result["deleted"] = int(dm.delete_documents(dataset, final_deletions) or 0)
        except Exception as exc:  # reported, never fatal
            result["errors"].append(f"delete_documents: {exc}")
    return result
