"""Runner — drives a synthesis pass end to end.

:mod:`multimodal_rag.memory_synthesis` is deliberately pure: it plans, builds
prompts and builds records, but never calls a model and never touches a store.
This module is the thin orchestrator that joins those pieces to a chat model:

    index -> plan -> (per cluster: prompt -> model -> cards) -> additions

Nothing here writes to the store either.  The caller decides what to do with
the returned ``additions`` (preview them, or hand them to
:func:`memory_synthesis.apply_synthesis`), which keeps the destructive half
behind an explicit human action instead of inside the model loop.

The chat model is injected as ``chat(prompt) -> str``.  That one-method
surface is what makes the whole pass testable with a fake, and it is why this
module imports no model, no HTTP client and no dataset manager.

Failure policy: a cluster whose reply is unparseable, or whose cards do not
cover their sources, contributes NOTHING and is reported.  Because a source
can only be deleted when a card names it in ``merged_from_ids``, a failed
cluster simply leaves its memories alone — the pass degrades to "fewer
merges", never to "lost memories".
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Callable
from typing import Any

from multimodal_rag.memory_synthesis import (
    PROMPT_VERSION,
    build_index,
    build_merged_record,
    build_playbook_candidate,
    cluster_rewrite_prompt,
    extract_json_object,
    plan_synthesis,
    playbook_candidate_prompt,
)

logger = logging.getLogger(__name__)

#: ``chat(prompt) -> reply``.  May be sync or async; the runner awaits either.
ChatFn = Callable[[str], Any]


async def _ask(chat: ChatFn, prompt: str) -> str:
    """Call *chat* and coerce the reply to text.

    Sync callables are run in a worker thread so a slow model cannot block the
    event loop (the same rule the agentic judge follows).
    """
    if inspect.iscoroutinefunction(chat):
        reply = await chat(prompt)
    else:
        import asyncio

        reply = await asyncio.to_thread(chat, prompt)
    if inspect.isawaitable(reply):
        reply = await reply
    if isinstance(reply, str):
        return reply
    if isinstance(reply, dict):
        # A provider that returns the whole completion envelope.
        for key in ("content", "text", "message"):
            value = reply.get(key)
            if isinstance(value, str):
                return value
    return str(reply or "")


def _cards_from_reply(reply: str, *, allowed_ids: set[str]) -> tuple[list[dict], str | None]:
    """Parse one rewrite reply into cards, refusing ids outside the cluster.

    ``allowed_ids`` is the cluster boundary.  A model that names an id it was
    never shown is ignored rather than trusted: the card is kept (its prose is
    still useful) but the stray id grants no delete authority.
    """
    payload = extract_json_object(reply)
    if payload is None:
        return [], "reply was not a JSON object"
    raw_cards = payload.get("cards")
    if not isinstance(raw_cards, list) or not raw_cards:
        return [], "reply carried no cards"
    cards: list[dict] = []
    for raw in raw_cards:
        if not isinstance(raw, dict):
            continue
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        supersedes = raw.get("supersedes")
        ids = [str(item) for item in supersedes] if isinstance(supersedes, list) else []
        ids = [memory_id for memory_id in ids if memory_id in allowed_ids]
        if not ids:
            # A card that covers nothing is a rewrite of nothing: it would add
            # a duplicate without removing its sources.
            continue
        topics = raw.get("topics")
        cards.append(
            {
                "text": text,
                "topics": [str(topic) for topic in topics] if isinstance(topics, list) else [],
                "supersedes": ids,
            }
        )
    if not cards:
        return [], "reply cards covered none of the cluster ids"
    return cards, None


async def run_synthesis(
    *,
    records: list[dict],
    chat: ChatFn,
    pass_id: str,
    now_iso: str,
    plan_config: dict | None = None,
    extract_playbooks: bool = False,
    progress: Callable[[dict], None] | None = None,
    cluster_timeout_s: float = 180.0,
) -> dict:
    """Run one pass over *records* and return the proposed rewrite.

    Returns::

        {"plan", "additions", "playbook_candidates", "deletions",
         "clusters_total", "clusters_done", "errors", "prompt_version"}

    ``deletions`` is the union of every id some card claims to supersede — the
    only ids the caller may pass to ``apply_synthesis``.  It is derived from the
    cards, never from the plan, so a cluster the model failed on contributes no
    deletions at all.

    ``progress`` is called with a small dict per cluster so a job tracker can
    show movement on a pass that takes minutes.
    """
    index = build_index(records)
    plan = plan_synthesis(index, config=plan_config)
    texts: dict[str, str] = {}
    rows_by_id: dict[str, dict] = {}
    for record, row in zip([r for r in records if isinstance(r, dict)], index, strict=False):
        text = record.get("page_content") or record.get("text") or ""
        texts[row["memory_id"]] = text if isinstance(text, str) else ""
        rows_by_id[row["memory_id"]] = row

    additions: list[dict] = []
    playbook_candidates: list[dict] = []
    deletions: list[str] = []
    errors: list[dict] = []
    clusters = plan.get("clusters") or []
    done = 0

    def _text_of(row: dict) -> str:
        return texts.get(str(row.get("memory_id")), "")

    for cluster in clusters:
        member_ids = [str(memory_id) for memory_id in cluster.get("member_ids") or []]
        rows = [rows_by_id[memory_id] for memory_id in member_ids if memory_id in rows_by_id]
        if not rows:
            continue
        project = str(cluster.get("project") or "unknown")
        prompt = cluster_rewrite_prompt(
            rows,
            project=project,
            target_cards=int(cluster.get("target_cards") or 1),
            text_of=_text_of,
        )
        # Announce the cluster BEFORE the call.  A single rewrite can take
        # minutes, and without this a working pass is indistinguishable from a
        # dead one: the only other progress write is after each cluster.
        if progress is not None:
            try:
                progress(
                    {
                        "stage": "cluster_start",
                        "clusters_done": done,
                        "clusters_total": len(clusters),
                        "project": project,
                        "part": cluster.get("part"),
                        "chars": int(cluster.get("chars") or 0),
                    }
                )
            except Exception:
                pass  # a broken progress sink must not fail the pass
        logger.info(
            "memory synthesis %s: cluster %d/%d project=%s chars=%d",
            pass_id,
            done + 1,
            len(clusters),
            project,
            int(cluster.get("chars") or 0),
        )
        started = time.monotonic()
        try:
            # asyncio.wait_for is a TOTAL-duration cap.  The httpx read timeout
            # is per-read, so a slow stream never trips it -- that is how a
            # stalled cluster hung the whole pass silently.
            reply = await asyncio.wait_for(_ask(chat, prompt), timeout=cluster_timeout_s)
        except TimeoutError:
            errors.append(
                {
                    "project": project,
                    "part": cluster.get("part"),
                    "stage": "timeout",
                    "error": f"no reply within {cluster_timeout_s:.0f}s",
                }
            )
            logger.warning(
                "memory synthesis %s: cluster %d/%d TIMEOUT after %.0fs",
                pass_id,
                done + 1,
                len(clusters),
                cluster_timeout_s,
            )
            done += 1
            continue
        except Exception as exc:  # one bad cluster must not sink the pass
            errors.append({"project": project, "part": cluster.get("part"), "stage": "rewrite", "error": str(exc)})
            logger.warning("memory synthesis %s: cluster %d/%d failed: %s", pass_id, done + 1, len(clusters), exc)
            done += 1
            continue
        logger.info(
            "memory synthesis %s: cluster %d/%d rewritten in %.1fs",
            pass_id,
            done + 1,
            len(clusters),
            time.monotonic() - started,
        )
        cards, problem = _cards_from_reply(reply, allowed_ids=set(member_ids))
        if problem:
            errors.append({"project": project, "part": cluster.get("part"), "stage": "parse", "error": problem})
            done += 1
            continue
        for card in cards:
            additions.append(
                build_merged_record(
                    text=card["text"],
                    project=project,
                    merged_from_ids=card["supersedes"],
                    memory_ts=now_iso,
                    pass_id=pass_id,
                    topics=card["topics"],
                )
            )
            deletions.extend(card["supersedes"])

        if extract_playbooks:
            try:
                reply = await asyncio.wait_for(
                    _ask(chat, playbook_candidate_prompt(rows, text_of=_text_of)),
                    timeout=cluster_timeout_s,
                )
                payload = extract_json_object(reply) or {}
                for raw in payload.get("candidates") or []:
                    if not isinstance(raw, dict):
                        continue
                    try:
                        playbook_candidates.append(
                            build_playbook_candidate(
                                task_signature=str(raw.get("task_signature") or ""),
                                applies_when=[str(i) for i in raw.get("applies_when") or []],
                                steps=[str(i) for i in raw.get("steps") or []],
                                failure_modes=[str(i) for i in raw.get("failure_modes") or []],
                                evidence_ids=[str(i) for i in raw.get("evidence_ids") or []],
                                project=project,
                                memory_ts=now_iso,
                                pass_id=pass_id,
                            )
                        )
                    except ValueError as exc:
                        errors.append({"project": project, "stage": "playbook", "error": str(exc)})
            except Exception as exc:
                errors.append({"project": project, "stage": "playbook", "error": str(exc)})

        done += 1
        if progress is not None:
            try:
                progress(
                    {
                        "stage": "cluster_done",
                        "clusters_done": done,
                        "clusters_total": len(clusters),
                        "project": project,
                        "part": cluster.get("part"),
                        "additions": len(additions),
                        "errors": len(errors),
                    }
                )
            except Exception:
                pass  # a broken progress sink must not fail the pass

    return {
        "plan": plan,
        "additions": additions,
        "playbook_candidates": playbook_candidates,
        "deletions": sorted(set(deletions)),
        "clusters_total": len(clusters),
        "clusters_done": done,
        "errors": errors,
        "prompt_version": PROMPT_VERSION,
    }
