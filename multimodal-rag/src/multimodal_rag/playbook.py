"""Playbook records — procedural memory for the playbook store.

A playbook is a *reusable procedure* tagged with the class of task it applies
to.  It is stored as an ordinary memory document with ``memory_kind =
"playbook"`` and structured fields in the payload metadata, so it can be
retrieved on demand (recall_playbooks) instead of being injected into every
session preamble.

Why this module is pure
-----------------------
Everything here is a function over already-fetched record dicts: no Qdrant, no
network, no clock.  The store lives in multimodal_rag.dataset_manager, the MCP
surface in multimodal_rag.mcp_server.  Keeping ranking, conflict detection and
rendering pure is what makes the empirical ordering testable without a cluster.

The record shape
----------------
A record is a flat dict (the same shape record_from_payload returns):

    {"memory_id": str,
     "playbook_key": str,            # sha256 of the normalized task signature
     "task_signature": str,
     "applies_when": [str],
     "steps": [str],
     "failure_modes": [str],
     "outcome": "success" | "abandoned",
     "outcome_source": "inferred",   # never "assessed": a model grading itself
                                     # is the failure mode this field exists to
                                     # avoid
     "success_count": int,
     "fail_count": int,
     "last_validated": str,          # ISO-8601
     "last_note": str,
     "evidence_inherited": bool,      # counters inherited from a superseded record
     "inherited_text_changed": bool}  # ... whose procedure prose was rewritten

Ranking combines EMPIRICAL evidence with the relevance the retrieval call
computed: utility = relevance x (0.6 + 0.4 x Wilson lower bound of the success
rate) (7.2.0: evidence is weighted 0.4, so one lucky success cannot outweigh a
clearly more relevant untried procedure).  Evidence labels are proven (at least
one success), unproven (never scored, 0/0) and failed (no successes, one or
more failures); relevance is supplied by the MCP tool (a direct caller that
supplies none gets the default relevance 1.0, so ranking falls back to evidence
alone).  At equal relevance proven sorts before unproven and failed sorts last.
This module only orders what it is given; lexical/semantic matching and
near-duplicate collapse belong to the retrieval call.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import UTC, datetime
from typing import Any

#: ``metadata.memory_kind`` of a playbook memory document.  The store keys its
#: supersession rule on this value, so it is exported rather than inlined.
PLAYBOOK_MEMORY_KIND = "playbook"

#: Evidence labels attached by rank_playbooks().
#: proven   — at least one recorded success (failed attempts may also exist)
#: failed   — no successes and at least one recorded failure
#: unproven — never scored (0/0)
PROVEN = "proven"
UNPROVEN = "unproven"
FAILED = "failed"

_SIGNATURE_WS = re.compile(r"\s+")
_CONTENT_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")

#: Bound on provenance strings carried from a stored payload into a recall record.
_PROVENANCE_MAX_CHARS = 200

#: Words with no topical content for playbook matching.  A shared stopword must
#: never be the reason a playbook matches (the old raw-token rule matched on
#: "the"/"in").  Mirrored by the gateway's requireMatch fallback — keep the two
#: lists identical.  Domain words (pod, gateway, deploy, memory, search, scoring,
#: project, dataset, k8s, kubernetes, playbook) are deliberately NOT here.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "actually", "add", "added", "after", "ain", "all", "already", "also", "an",
        "and", "answer", "any", "are", "aren", "as", "at", "be", "been", "before", "being", "best",
        "better", "between", "both", "build", "but", "by", "can", "cannot", "cant", "check",
        "correctly", "could", "couldn", "create", "current", "currently", "did", "didn", "do", "does",
        "doesn", "doing", "done", "dont", "during", "each", "ensure", "etc", "even", "ever", "explain",
        "few", "first", "fix", "fixed", "for", "from", "further", "get", "good", "had", "hadn",
        "handle", "has", "hasn", "have", "haven", "having", "he", "help", "her", "here", "hers", "him",
        "his", "how", "i", "if", "in", "into", "is", "isn", "it", "its", "just", "know", "less",
        "like", "look", "looking", "made", "main", "make", "manage", "may", "maybe", "me", "might",
        "more", "most", "must", "my", "need", "needs", "never", "new", "no", "nor", "not", "now", "of",
        "off", "on", "once", "one", "ones", "only", "or", "other", "our", "out", "over", "own", "per",
        "please", "properly", "question", "quick", "quickly", "read", "really", "run", "running",
        "safely", "same", "see", "set", "shall", "she", "should", "shouldn", "simple", "so", "some",
        "still", "such", "t", "task", "tasks", "tell", "than", "thank", "thanks", "that", "the",
        "their", "them", "then", "there", "these", "they", "thing", "things", "think", "this", "those",
        "three", "through", "to", "today", "tomorrow", "too", "try", "trying", "two", "under", "until",
        "up", "update", "updated", "use", "used", "using", "very", "via", "vs", "want", "wants", "was",
        "wasn", "way", "ways", "we", "were", "weren", "what", "when", "where", "which", "while", "who",
        "whom", "why", "will", "with", "within", "without", "won", "work", "working", "would",
        "wouldn", "write", "yesterday", "you", "your", "yours",
    }
)


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def _normalize_signature(task_signature: Any) -> str:
    """Canonical form of a task signature: strip, lowercase, collapse whitespace.

    MUST stay byte-identical to the gateway overlay's implementation
    (integrations/pcai_llm_playbook/playbook.py): the distiller computes the
    ``playbook_key`` it writes, the store computes it again to decide what to
    supersede, and a normalization mismatch silently turns every re-emission
    into a new playbook with a fresh 0/0 counter set.
    """
    return _SIGNATURE_WS.sub(" ", str(task_signature or "").strip().lower())


def steps_fingerprint(steps: Any) -> str:
    """Stable identity of a PROCEDURE: sha256 over its normalized step list.

    playbook_key identifies the class of TASK; this identifies the procedure
    used to solve it.  Supersession needs BOTH (feature B cross-validation
    finding F10, 2026-11-10): two sessions can attack the same task signature
    with genuinely different procedures, and the design note requires both to
    be kept and surfaced as a disagreement.  Only a re-emission of the SAME
    procedure (same key AND same fingerprint) may replace and inherit.

    Normalization matches _normalized_steps: strip, lowercase, collapse every
    whitespace run, drop blank steps.  The steps are joined with a newline
    before hashing so ["a b", "c"] and ["a", "b c"] cannot collide.  An empty
    or missing step list hashes the empty string (never raises).
    """
    normalized = _normalized_steps(steps)
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def playbook_key(task_signature: str) -> str:
    """Stable identity of a playbook's task class.

    sha256 (lowercase hex) of the normalized signature — see
    _normalize_signature.  Two sessions that solved the same class of task
    therefore share one key, which is what makes supersession and counter
    inheritance possible; an empty signature hashes the empty string (never
    raises).
    """
    return hashlib.sha256(_normalize_signature(task_signature).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------


def _count(value: Any) -> int:
    """Non-negative int from a stored counter; garbage reads as 0, never raises."""
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _parse_ts(value: Any) -> float | None:
    """Epoch seconds from an ISO-8601 string or a numeric epoch; None if unusable."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _recency_epoch(record: dict[str, Any], now: float | None) -> float:
    """Recency tie-break value: newest known timestamp, 0.0 when undated.

    ``now`` (when given) clamps future timestamps and lets a record that
    describes its age relatively (``age_days``, as consolidation plans do) be
    ordered against absolute ones.
    """
    for key in ("last_validated", "memory_ts", "created_at"):
        ts = _parse_ts(record.get(key))
        if ts is not None:
            return min(ts, now) if now is not None else ts
    age_days = record.get("age_days")
    if age_days is not None and now is not None:
        try:
            return float(now) - float(age_days) * 86400.0
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _normalized_steps(steps: Any) -> tuple[str, ...]:
    """Comparable form of a step list (strip/lower/collapse; blanks dropped)."""
    if not steps:
        return ()
    if isinstance(steps, str):
        steps = [steps]
    try:
        items = list(steps)
    except TypeError:
        return ()
    out: list[str] = []
    for step in items:
        norm = _SIGNATURE_WS.sub(" ", str(step).strip().lower())
        if norm:
            out.append(norm)
    return tuple(out)


# ---------------------------------------------------------------------------
# Relevance and confidence
# ---------------------------------------------------------------------------


def content_tokens(text: Any) -> set[str]:
    """Content-bearing lowercase tokens of *text*.

    Same token alphabet/floor as the historical matcher — ``[a-z0-9_]{2,}`` —
    minus STOPWORDS.  A word with no topical content (``the``, ``to``, ``fix``,
    ``task`` ...) can therefore never be the reason a playbook matches.
    """
    return set(_CONTENT_TOKEN_RE.findall(str(text or "").lower())) - STOPWORDS


def playbook_haystack(record: dict[str, Any]) -> str:
    """The text a playbook is matched on: task_signature + every applies_when entry."""
    applies = record.get("applies_when") if isinstance(record, dict) else None
    if isinstance(applies, str):
        applies = [applies]
    elif applies is not None and not isinstance(applies, (list, tuple)):
        applies = [str(applies)]
    parts = [str((record or {}).get("task_signature") or "")]
    parts.extend(str(item) for item in (applies or []))
    return " ".join(parts)


def idf_weights(task_tokens: Any, records: Any) -> dict[str, float]:
    """IDF weight per task content token over the candidate *records*.

    ``idf(t) = log(1 + (N + 1) / (df(t) + 1))`` where ``N`` is the number of
    record dicts surveyed and ``df(t)`` counts record haystacks (task_signature
    + applies_when) containing *t*.  A token only one record uses is worth more
    than one every record uses; the +1 smoothing keeps unseen tokens finite.
    """
    tokens = {str(token) for token in (task_tokens or []) if str(token)}
    record_list = [record for record in (records or []) if isinstance(record, dict)]
    haystacks = [content_tokens(playbook_haystack(record)) for record in record_list]
    total = len(haystacks)
    weights: dict[str, float] = {}
    for token in tokens:
        df = sum(1 for haystack in haystacks if token in haystack)
        weights[token] = math.log(1.0 + (total + 1.0) / (df + 1.0))
    return weights


def lexical_relevance(task: Any, haystack: Any, idf: dict[str, float] | None = None) -> float:
    """IDF-weighted content-token coverage of *task* by *haystack* (0.0–1.0).

    ``lex_cov = sum(idf of task content tokens present in haystack) / sum(idf of
    all task content tokens)``; 0.0 when the task has no content tokens.  When
    *idf* is omitted every token weighs 1.0, i.e. plain content-token coverage —
    callers holding the candidate set should pass :func:`idf_weights`.
    """
    task_tokens = content_tokens(task)
    if not task_tokens:
        return 0.0
    haystack_tokens = content_tokens(haystack)
    weights = idf if isinstance(idf, dict) else {}
    total_weight = 0.0
    matched_weight = 0.0
    for token in task_tokens:
        raw = weights.get(token, 1.0)
        try:
            weight = float(raw)
        except (TypeError, ValueError):
            weight = 1.0
        if not math.isfinite(weight) or weight <= 0.0:
            weight = 1.0
        total_weight += weight
        if token in haystack_tokens:
            matched_weight += weight
    if total_weight <= 0.0:
        return 0.0
    return max(0.0, min(1.0, matched_weight / total_weight))


def content_jaccard(haystack_a: Any, haystack_b: Any) -> float:
    """Jaccard similarity of two playbook haystacks' content-token sets.

    Used by the recall-side near-duplicate collapse: two records whose
    ``task_signature`` + ``applies_when`` content tokens overlap this strongly
    describe the same task class even when their wording (and therefore their
    ``playbook_key``) differs.  0.0 when both sets are empty (never a match).
    """
    set_a = content_tokens(haystack_a)
    set_b = content_tokens(haystack_b)
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def collapse_near_duplicates(records: list[dict], threshold: float = 0.30) -> tuple[list[dict], int]:
    """Collapse near-duplicate task signatures to the best-ranked member.

    *records* must already be ranked best-first.  Records are union-find
    clustered by :func:`content_jaccard` over their haystacks when the
    similarity is >= *threshold*; the first (best-ranked) member of each
    cluster is kept and every other member is dropped from the returned list
    (the caller leaves them stored).  Transitive links form one cluster.

    EXEMPTION: two records with the SAME ``playbook_key`` and DIFFERENT steps
    are a deliberate same-signature disagreement (conflict), not a duplicate —
    they are never clustered together, so recall keeps returning both variants
    and reports the disagreement.  Same-key/same-steps records (chunk copies)
    and different-key rewordings (7.2.0's cross-session wave variants) DO
    collapse.  ``threshold <= 0`` disables the pass.  Returns
    ``(kept, collapsed_count)``.
    """
    ordered = [record for record in (records or []) if isinstance(record, dict)]
    if threshold <= 0 or len(ordered) < 2:
        return ordered, 0
    count = len(ordered)
    token_sets = [content_tokens(playbook_haystack(record)) for record in ordered]
    keys = [
        str(record.get("playbook_key") or "").strip()
        or playbook_key(str(record.get("task_signature") or ""))
        for record in ordered
    ]
    step_lists = [_normalized_steps(record.get("steps")) for record in ordered]
    parent = list(range(count))

    def _find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(count):
        set_i = token_sets[i]
        if not set_i:
            continue
        for j in range(i + 1, count):
            if keys[i] and keys[i] == keys[j] and step_lists[i] != step_lists[j]:
                # Deliberate same-signature conflict: both variants are kept.
                continue
            set_j = token_sets[j]
            union = set_i | set_j
            if not union:
                continue
            if len(set_i & set_j) / len(union) < threshold:
                continue
            root_i, root_j = _find(i), _find(j)
            if root_i != root_j:
                parent[root_j] = root_i
    best: dict[int, int] = {}
    for index in range(count):
        root = _find(index)
        if root not in best:
            best[root] = index
    kept = [ordered[index] for index in sorted(best.values())]
    return kept, count - len(kept)


def wilson_lower(success: Any, fail: Any, z: float = 1.96) -> float:
    """Lower bound of the Wilson score interval for ``success / (success + fail)``.

    0.0 when there are no trials or no successes (a failure-only record has no
    positive evidence).  Unlike the Laplace-smoothed rate — kept as ``score``
    for back-compat — this shrinks small samples hard: at z=1.96, 1/0 ≈ 0.207,
    9/2 ≈ 0.523, 60/1 ≈ 0.913, 200/0 ≈ 0.981, so one lucky success cannot
    outrank a sustained record.
    """
    successes = _count(success)
    failures = _count(fail)
    trials = successes + failures
    if trials <= 0 or successes <= 0:
        return 0.0
    phat = successes / trials
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / trials
    centre = phat + z2 / (2.0 * trials)
    margin = float(z) * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * trials)) / trials)
    return max(0.0, min(1.0, (centre - margin) / denom))


def _clamped_relevance(value: Any) -> float:
    """A record's relevance clamped to [0.0, 1.0]; missing/garbage means 1.0."""
    if value is None:
        return 1.0
    try:
        relevance = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(relevance):
        return 1.0
    return max(0.0, min(1.0, relevance))


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def rank_playbooks(records: list[dict], *, now: float | None = None) -> list[dict]:
    """Order playbook records by relevance-weighted empirical evidence.

    Each record may carry ``relevance`` (0..1; default 1.0 for direct callers).
    The score is UTILITY, not raw rate:

        utility = relevance * (0.6 + 0.4 * confidence)

    where ``confidence`` is the Wilson lower bound of ``success/(success+fail)``
    (:func:`wilson_lower`).  Evidence is weighted 0.4 (was 0.5 before 7.2.0):
    at equal relevance one 1/0 success lifts utility by 1.138x over an unproven
    record (0.6 + 0.4*0.207 = 0.683 vs 0.600; previously 1.206x), so a strongly
    relevant untried procedure can outrank a moderately relevant 1/0 record
    (e.g. 0.67 x 0.683 = 0.457 loses to 0.80 x 0.6 = 0.480).  Equal-relevance
    ordering is unchanged: proven > unproven > failed.  Equal-utility ties are
    ordered: never-failed before failed (a 0/1 record has no positive evidence
    and sorts after an unproven 0/0 record), then higher confidence, then higher
    relevance, then newer
    ``last_validated``/``memory_ts``/``created_at``, then ``memory_id``.

    Evidence labels: ``proven`` when success > 0, ``failed`` when success == 0
    and fail > 0, ``unproven`` when both are 0.  ``score`` remains the smoothed
    rate ``(success + 1) / (success + fail + 2)`` for back-compat (the gateway's
    ``min_success_rate`` filter); it is NOT the ranking key.

    Returns new dicts (the input records are not mutated) carrying: ``score``,
    ``confidence``, ``evidence`` ("proven" | "unproven" | "failed"),
    ``relevance`` and ``utility``.  The internal ``_sort_key`` is popped.
    """
    ranked: list[dict[str, Any]] = []
    for record in records or []:
        if not isinstance(record, dict):
            continue
        row = dict(record)
        success = _count(row.get("success_count"))
        fail = _count(row.get("fail_count"))
        trials = success + fail
        confidence = round(wilson_lower(success, fail), 6)
        relevance = round(_clamped_relevance(row.get("relevance")), 6)
        if success > 0:
            evidence = PROVEN
        elif fail > 0:
            evidence = FAILED
        else:
            evidence = UNPROVEN
        failed_flag = 1 if (success == 0 and fail > 0) else 0
        row["success_count"] = success
        row["fail_count"] = fail
        row["score"] = round((success + 1.0) / (trials + 2.0), 6)
        row["confidence"] = confidence
        row["evidence"] = evidence
        row["relevance"] = relevance
        row["utility"] = round(relevance * (0.6 + 0.4 * confidence), 6)
        row["_sort_key"] = (
            -float(row["utility"]),
            failed_flag,
            -confidence,
            -relevance,
            -_recency_epoch(row, now),
            str(row.get("memory_id") or row.get("playbook_key") or ""),
        )
        ranked.append(row)
    ranked.sort(key=lambda row: row["_sort_key"])
    for row in ranked:
        row.pop("_sort_key", None)
    return ranked


# ---------------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------------


def detect_conflicts(records: list[dict]) -> list[dict]:
    """Group records by ``playbook_key`` and report the ones with divergent steps.

    Two playbooks for the same task signature with different procedures is a
    REAL state, not an error: one may have worked while the other was
    abandoned.  This function never picks a winner — it reports the variants
    with their counts so the caller can show the disagreement.  Records sharing
    a key but carrying identical (normalized) steps are not a conflict; neither
    is a record with no steps at all (that is an incomplete record, not
    opposite advice).
    """
    groups: dict[str, list[dict]] = {}
    for record in records or []:
        if not isinstance(record, dict):
            continue
        key = str(record.get("playbook_key") or "").strip() or playbook_key(str(record.get("task_signature") or ""))
        groups.setdefault(key, []).append(record)

    conflicts: list[dict] = []
    for key, group in groups.items():
        if len(group) < 2:
            continue
        variants: list[dict] = []
        seen: set[tuple[str, ...]] = set()
        for record in rank_playbooks(group):
            steps = _normalized_steps(record.get("steps"))
            if not steps or steps in seen:
                continue
            seen.add(steps)
            variants.append(
                {
                    "memory_id": record.get("memory_id"),
                    "steps": list(record.get("steps") or []),
                    "outcome": record.get("outcome"),
                    "outcome_source": record.get("outcome_source"),
                    "success_count": _count(record.get("success_count")),
                    "fail_count": _count(record.get("fail_count")),
                    "evidence": record.get("evidence"),
                    "last_validated": record.get("last_validated"),
                }
            )
        if len(variants) < 2:
            continue
        conflicts.append(
            {
                "playbook_key": key,
                "task_signature": str(group[0].get("task_signature") or ""),
                "variants": variants,
                "count": len(group),
                "reason": "same task signature, divergent steps",
            }
        )
    return conflicts


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _steps_phrase(steps: Any, *, limit: int = 3, width: int = 120) -> str:
    """Short one-line rendering of a step list, for the disagreement line."""
    try:
        items = [str(step).strip() for step in (steps or []) if str(step).strip()]
    except TypeError:
        items = []
    if not items:
        return "(no steps)"
    phrase = " -> ".join(items[:limit])
    if len(items) > limit:
        phrase += " -> …"
    return phrase if len(phrase) <= width else phrase[: width - 1] + "…"


def format_recall(records: list[dict]) -> str:
    """Human-readable recall: the ranked playbooks plus an explicit disagreement line.

    The disagreement line is not decoration.  Two procedures for one task
    signature are a real state, and the design forbids a summarizer from
    collapsing them into one confident answer — so the rendering states the
    disagreement and each variant's empirical record instead of silently
    picking the top-ranked one.
    """
    ranked = rank_playbooks(records)
    if not ranked:
        return "No playbooks matched."

    lines = [f"{len(ranked)} playbook(s), ranked by relevance and empirical evidence:"]
    for index, record in enumerate(ranked, 1):
        success = record["success_count"]
        fail = record["fail_count"]
        if success > 0:
            rate = f"proven ({success} ok / {fail} failed)"
        elif fail > 0:
            rate = f"failed (0 ok / {fail} failed)"
        else:
            rate = "unproven (0/0)"
        lines.append("")
        lines.append(f"{index}. {record.get('task_signature') or '(no task signature)'} — {rate}")
        applies_when = record.get("applies_when") or []
        if applies_when:
            lines.append(f"   applies when: {'; '.join(str(item) for item in applies_when)}")
        steps = record.get("steps") or []
        if steps:
            lines.append("   steps:")
            for number, step in enumerate(steps, 1):
                lines.append(f"     {number}. {step}")
        failure_modes = record.get("failure_modes") or []
        if failure_modes:
            lines.append(f"   failure modes: {'; '.join(str(item) for item in failure_modes)}")
        facts: list[str] = []
        if record.get("evidence_inherited"):
            # Counters transferred by supersession belong to the PRIOR wording;
            # say so instead of letting a rewritten procedure read as if it had
            # earned the evidence itself.
            inherited = "evidence inherited from a superseded record"
            if record.get("inherited_text_changed"):
                inherited += " (text changed)"
            facts.append(inherited)
        if record.get("outcome"):
            facts.append(f"outcome: {record['outcome']} ({record.get('outcome_source') or 'unknown'})")
        if record.get("last_validated"):
            facts.append(f"last validated: {record['last_validated']}")
        if record.get("memory_id"):
            facts.append(f"memory_id: {record['memory_id']}")
        if facts:
            lines.append("   " + " | ".join(facts))

    conflicts = detect_conflicts(ranked)
    if conflicts:
        lines.append("")
        for conflict in conflicts:
            variants = conflict.get("variants") or []
            described = "; ".join(
                f'"{_steps_phrase(variant.get("steps"))}" ({variant["success_count"]}/{variant["fail_count"]})'
                for variant in variants
            )
            lines.append(
                f"DISAGREEMENT: {len(variants)} playbooks share the task signature "
                f'"{conflict["task_signature"]}" with divergent steps — {described}. '
                "Keep both: the empirical rate is the tie-break, and a summarizer must not "
                "collapse them into one answer."
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Supersession
# ---------------------------------------------------------------------------


def _merge_counter_pair(old_pair: tuple[int, int], new_pair: tuple[int, int]) -> tuple[int, int]:
    """Merge two (success, fail) histories without inventing one.

    Playbook counters are MONOTONE per record, so a legitimate re-emission's
    pair is always pointwise <= the stored one (a stale snapshot) or equal;
    the pointwise max of a comparable pair is then exactly the real history
    and stays idempotent under re-application.  When the two pairs are
    INCOMPARABLE (e.g. stored 5/0 vs incoming 0/3) no run ever produced the
    merged pair — max() per counter would fabricate a 5/3 record out of two
    5/0 and 0/3 histories (P2-11, audit 2026-11-20) — so the pair with the
    GREATER TOTAL evidence wins, and a tie goes to the stored record (in
    supersession the stored counters are the authoritative history).
    """
    old_dominates = old_pair[0] >= new_pair[0] and old_pair[1] >= new_pair[1]
    new_dominates = new_pair[0] >= old_pair[0] and new_pair[1] >= old_pair[1]
    if new_dominates and not old_dominates:
        return new_pair
    if old_dominates:
        # covers the equal pair too — byte-identical re-application
        return old_pair
    old_total = old_pair[0] + old_pair[1]
    new_total = new_pair[0] + new_pair[1]
    return old_pair if old_total >= new_total else new_pair


def merge_counts(old: dict, new: dict) -> dict:
    """Lifecycle fields for a superseding playbook record: counters are inherited.

    Supersession replaces the *procedure*; it must never replace the
    *evidence*.  A re-emitted playbook arrives with 0/0 (a fresh emission has
    no history), so the store inherits the old totals instead of resetting
    them — otherwise "this worked 6 times, failed once" is erased every time
    the distiller improves the wording.

    The counters merge as ONE pair, never max() per counter independently:
    see :func:`_merge_counter_pair` (P2-11).  For every comparable history —
    a fresh 0/0 emission, a stale snapshot, an equal re-application — the
    result is identical to the old per-counter max(); only the impossible
    fabricated pair is gone.  The merge is still IDEMPOTENT: re-applying it
    (a retried write, a re-emitted playbook that already carried inherited
    counts) cannot inflate the numbers, which a sum would.
    ``last_validated`` takes the later ISO-8601 value and ``last_note``
    the newer record's note when it has one.  Keys with no value on either
    side are omitted, so the returned patch never nulls a stored field.
    """
    old = old if isinstance(old, dict) else {}
    new = new if isinstance(new, dict) else {}
    merged_pair = _merge_counter_pair(
        (_count(old.get("success_count")), _count(old.get("fail_count"))),
        (_count(new.get("success_count")), _count(new.get("fail_count"))),
    )
    patch: dict[str, Any] = {
        "success_count": merged_pair[0],
        "fail_count": merged_pair[1],
    }
    validated = [
        str(value)
        for value in (new.get("last_validated"), old.get("last_validated"))
        if value is not None and str(value).strip()
    ]
    if validated:
        patch["last_validated"] = max(validated)
    note = new.get("last_note") or old.get("last_note")
    if note:
        patch["last_note"] = str(note)
    return patch


# ---------------------------------------------------------------------------
# Payload -> record
# ---------------------------------------------------------------------------


def record_from_payload(memory_id: str, payload: dict | None) -> dict:
    """Normalize a stored memory payload into a playbook record.

    Qdrant memory documents keep their structured fields under
    ``payload["metadata"]`` and the human-readable body under
    ``payload["page_content"]`` (see MultimodalRAG._to_documents).  Both flat
    records (already normalized) and raw payloads are accepted, so callers and
    tests can hand in either.

    Missing fields are filled with the empty/zero defaults — a malformed record
    is rendered as incomplete, never raised on.
    """
    payload = payload if isinstance(payload, dict) else {}
    meta = payload.get("metadata")
    if not isinstance(meta, dict):
        meta = payload
    record: dict[str, Any] = {"memory_id": str(memory_id)}
    for key in (
        "playbook_key",
        "task_signature",
        "outcome",
        "outcome_source",
        "last_validated",
        "last_note",
        # Supersession provenance (2026-12-17): when a re-emitted procedure
        # inherits the prior record's counters, the store stamps these two
        # markers.  Dropping them here hid from recall that a playbook's
        # "proven" counts may belong to a DIFFERENT (earlier) wording — keep
        # them on the record so format_recall can say so.
        "evidence_inherited",
        "inherited_text_changed",
        "evidence_thread",
        # B6 (2026-11-23): the gateway writes an evidence_ref naming the exact turn
        # that produced the playbook. Without it here, recall_playbooks DROPS the
        # field on the way out and the gateway never sees what it stored.
        "evidence_ref",
        "memory_ts",
    ):
        value = meta.get(key)
        if value is not None and value != "":
            record[key] = value
    # Provenance carried for callers (P3, 2026-12-18): project is optional
    # emission provenance (never a filter or ranking input); author/scorer/
    # outcome identity are bounded strings so a hostile payload cannot bloat a
    # recall record.
    for key in ("project", "author_identity", "last_scored_by", "last_outcome"):
        value = meta.get(key)
        if value is not None and str(value).strip():
            record[key] = " ".join(str(value).split())[:_PROVENANCE_MAX_CHARS]
    for key in ("applies_when", "steps", "failure_modes"):
        value = meta.get(key)
        if value is None:
            value = []
        elif isinstance(value, str):
            value = [value]
        elif not isinstance(value, (list, tuple)):
            value = [str(value)]
        record[key] = list(value)
    record["success_count"] = _count(meta.get("success_count"))
    record["fail_count"] = _count(meta.get("fail_count"))
    body = payload.get("page_content")
    if isinstance(body, str) and body.strip():
        record["text"] = body
    if not record.get("playbook_key") and record.get("task_signature"):
        record["playbook_key"] = playbook_key(str(record["task_signature"]))
    return record
