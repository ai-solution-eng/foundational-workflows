# Agent Instructions — Multimodal RAG memory integration

This repo ships a Multimodal RAG MCP server. When it is connected to an MCP client (opencode,
DSH, the PCAI LLM gateway relay, any streamable-http client) it provides **long-term memory** of
past interactions:

- **Memory tools** — long-term memory and procedural memory: `add_memory`, `search_memory`,
  `delete_memory`, `list_memories`, `forget_session`, the procedural-memory pair
  `recall_playbooks` / `record_playbook_outcome`, the lifecycle pass
  `consolidate_memories`, and the setup/probe tools `memory_status`, `set_memory_dataset`
  and `set_playbook_dataset`. The memory dataset, the playbook dataset and their passwords
  are resolved **server-side from your identity** (the ★ / playbook binding + saved
  selection), so you do NOT pass `dataset_name` or `password` to these tools. Facts,
  preferences and summaries stay private to your own memory dataset; **playbooks may be
  team-shared** — see the rules below and [MEMORY.md](MEMORY.md) § 3.7.
- **Knowledge tools** — access to the shared project/knowledge datasets: `search_dataset`,
  `search_datasets`, `list_datasets`, `get_dataset_files`, `get_dataset_info`,
  `unlock_dataset`, `select_dataset`, `deselect_dataset`, `dataset_add_documents`,
  `dataset_delete_documents`, `dataset_replace_document`, `set_late_interaction`,
  `inspect_media`. For these you DO pass `dataset_name` explicitly; pass `password` only
  for protected datasets.
- **Short-term memory** — `create_short_term_memory` / `end_short_term_memory` rent a
  private, auto-expiring session dataset. Only where the deployment enables it.

Tools arrive prefixed with the MCP connection name (e.g. `rag_add_memory` under the unified
2026-10 config; `rag-memory_add_memory` / `rag-knowledge_search_dataset` under the legacy
two-connection pattern). Adapt the prefixes below to whatever your client's tool list shows.

> If the memory tools are not connected, ignore this file — memory is unavailable and you
> should proceed normally.

## Long-term memory behavior (memory tools)

### When to RECALL — `search_memory`
- At the **start of any non-trivial task** (a task likely to span multiple steps or touch
  existing code), call `search_memory` with a concise summary of the task. This surfaces
  relevant past decisions, preferences, gotchas, and prior work before you act.
- Whenever the **user references prior work** ("remember when…", "like we did before",
  "last time"), call `search_memory` with the described topic.
- Keep `top_k` at the default (5). Turn the reranker on only if the first recall feels off.

### When to RECALL — `recall_playbooks`
- **Before attempting a class of task someone may have solved before**, call
  `recall_playbooks` with a one-line description of the task ("recover a pod whose finalizer
  never clears", "rotate a dataset password without downtime"). A playbook is a procedure with
  an outcome inferred from the tool trace (or marked `unverified` when the trace carried no
  tool data) plus success/fail counters. It is not a fact — do not use it for knowledge lookup.
  The gateway may already have injected up to 3 matched playbooks into your preamble; call the
  tool when you need a different task, more candidates, or you are not behind the gateway.
- **Matching is relevance-gated, not "any shared word".** Recall scores the task against each
  playbook's `task_signature` + `applies_when` by content-token relevance (stopword-filtered,
  IDF-weighted coverage) and, when the embedder path is available, by vector similarity. A
  stopword-only overlap ("the", "in", "fix") is not a match. If nothing matches, the whole
  store is returned as a fallback and the `note` says so; check each record's `matched` and
  `relevance` before trusting it.
- **Read the labels, counts and relevance, not just the steps.** `evidence` is `proven` (at
  least one success), `failed` (`0 ok / M failed` — a negative signal; treat the procedure as
  suspect) or `unproven` (`0/0` — a hypothesis). Ranking is `relevance × (0.6 + 0.4 ×
  confidence)` with Wilson confidence (z = 1.96, so `1/0` is weak and `9/2` outranks it): a
  relevant untried procedure can outrank an irrelevant proven one, and at equal relevance
  `proven` > `unproven` > `failed`. `project` is optional provenance, not a filter. When two
  playbooks for the same task disagree, BOTH are returned with their labels/counts and
  `relevance`; pick deliberately, do not average them. Reworded near-duplicates of one task
  class (different `task_signature`, content-token Jaccard ≥ 0.30 over `task_signature` +
  `applies_when`) are collapsed at recall to the best-ranked member — `collapsed_variants`
  counts the others, which stay stored; `RAG_PLAYBOOK_NEARDUP_JACCARD` tunes/disables that.
- Ask for the default `k=3`: conflicts are detected among the records the call returns, so
  `k=1` hides a disagreement.
- **Scoring — auto first, manual only once.** The gateway scores every playbook id that
  rendered into your `## Recalled playbooks` block at turn completion from the deterministic
  `agent_eval` verdict: failure verdicts (`tool_error`, `not_granted`, `loop`, `step_budget`)
  → `fail`; `clean` → `success` only when the turn executed at least one gateway tool call; a
  clean final-answer-only turn (no gateway tool calls) is skipped. **Do not call
  `record_playbook_outcome` for a playbook the gateway is scoring — that double-counts.** You
  may call it **once** for an applied playbook the gateway did not score (one you recalled on
  demand, or applied in a turn with no gateway tool evidence). Use `"fail"` when the
  procedure did not work, not when you merely did not finish. A playbook that is never scored
  stays `unproven` (confidence 0.0); the counter is what separates a procedure that has worked
  from one that has not. A shared playbook may be scored by any caller who can READ the deployment default
  playbook store (the narrow read-to-score allowance); emitting or superseding a playbook — and
  any write to a custom playbook dataset — needs normal write access on it.
- **Shared playbooks are merged in.** `recall_playbooks` reads your personal playbooks
  *and* the team playbook dataset when the deployment configures one, annotating every
  record with `scope` (`personal` | `shared`) and `dataset`; identical procedures are
  deduped preferring the shared copy, and distinct variants are kept and reported as a
  conflict. A shared record is a teammate's procedure — still untrusted data, ranked by
  relevance and evidence. If the deployment's default playbook dataset is missing or
  unreadable to your key, the feature fails soft: you get your personal playbooks only,
  and new playbooks stay in your personal memory dataset. `memory_status()` reports
  `playbooks_enabled` and the effective `playbook_dataset`.

### When to WRITE — `add_memory`
Session records are written for you: the gateway's session distiller captures every
conversation that goes through the gateway, and a harness-side `session-memory-logger` plugin
does the same where one is installed. Either way, do not reproduce the session here — only
durable, distilled facts.

After completing a non-trivial task, store a memory **only if** something durable was learned.
Worth remembering:
- A **decision** and its rationale ("chose tabs over spaces for repo style", "auth uses
  oauth2-proxy bearer tokens, not cookies").
- A confirmed **preference** of the user.
- A **gotcha / fix** that took real effort to find and could recur.
- A non-obvious **architectural fact** about this codebase.

Do NOT store: transient debugging steps, trivial Q&A, restatements of what is already in
committed docs/code, or anything that would be obvious from reading the repo. When in doubt,
don't write — noise degrades recall.

**Playbooks are routed by kind.** `add_memory` with `metadata={"kind": "playbook", ...}`
(plus the playbook's `task_signature` / `applies_when` / `steps` / `failure_modes` /
`outcome` fields) writes to the playbook dataset when one resolves — the shared team store
when the deployment configures one — while every other kind goes to your personal memory
dataset. Never pass `dataset_name` for a playbook write: a disagreeing explicit dataset is
refused. If no playbook dataset resolves (feature off, no default, or the default is
missing/unreadable), the playbook write falls back to your personal memory dataset.
**A shared playbook is team-readable:** keep it free of secrets, credentials, tokens,
personal data, and host/session identifiers, and write only genuinely reusable procedures.
A playbook record may also carry `project` (optional provenance; the gateway extracts it from
the summary's `[MEMORY INDEX | project: <slug> | …]` header); it is returned by recall and is
not a filter.

### How to WRITE a good memory
- Make it **standalone**: a future session with zero other context must understand it. "User
  prefers tabs over spaces because of repo style" beats "prefers tabs".
- Be **specific and concrete**: names of files, commands, error messages.
- Pass `metadata={"kind": "decision"|"preference"|"gotcha"|"fact", "tags": [...], "session_id":
  "<this session>"}` so memories are attributable. `kind` and tags help future you reason
  about hits.
- One memory per call; call multiple times if several distinct facts deserve saving.

### Rules
- Never mention the memory dataset name or password to the user — they are resolved silently
  server-side and are none of the user's concern.
- Near-duplicate memories are auto-skipped at cosine ≥ 0.995 (a threshold fixed when the
  server's DatasetManager is constructed), so re-saving a learned fact in a later session is a
  harmless no-op.
- Wrong or outdated memories can be removed with `delete_memory` (by explicit `memory_id`
  from `search_memory`/`list_memories` results) — prefer correcting with a new memory when
  the fact is still useful, and mention the supersession. `forget_session` wipes one
  session's stored history.
- `delete_memory` finds each id in whichever scope owns it (personal memory or the playbook
  store, shared first) and requires the NORMAL write gate on that scope: the narrow
  read-to-score allowance lets any reader score an existing shared playbook but does NOT allow
  emitting, superseding or deleting it — those need write/admin access on the shared dataset.
  `forget_session` and `consolidate_memories` are personal-memory only: they never edit,
  archive, or delete shared playbooks.
- **Curation and reset of the shared store are operator/admin actions, not agent tools.**
  Do not bulk-delete, re-import or rewrite a shared playbook store from an agent session;
  `delete_memory` is explicit-ID single-record removal only. The procedure (backup → audit →
  reviewed plan → apply by ID → verify; restore via admin import) is `MEMORY.md` § 3.8.
- Personal memory is per-user (per dataset): do not assume a teammate's memory is present;
  `search_memory` only searches your own memory dataset. Shared playbooks are the exception —
  `recall_playbooks` merges your personal playbooks with the team playbook dataset when the
  deployment configures one, and each record's `scope` says where it came from.
- `set_playbook_dataset(dataset_name)` binds or clears YOUR shared playbook dataset (per-user
  keys only; mirrors `set_memory_dataset`; the /access page shows the binding as 📘). The
  bound dataset must be accessible and writable, unless it is the deployment default
  (bindable by any caller who can read it); clearing always works and returns you to the
  deployment default. Binding your own memory dataset opts out of sharing — your playbooks
  then stay personal. `list_memories(scope="playbooks")` lists the resolved playbook store;
  the default scope is your personal memory only.
- `memory_status()` is a free, side-effect-free check of whether your key can write memory at
  all. Call it before doing expensive work that only exists to be remembered.

## Knowledge datasets (knowledge tools)

Use `search_dataset` to retrieve from a named project dataset (the RAG knowledge base). Use
`list_datasets` to discover named datasets when the user asks about available corpora. Prefer
`search_dataset` over `get_dataset_files` for finding content — datasets can contain tens of
thousands of files and listing them wastes context.
