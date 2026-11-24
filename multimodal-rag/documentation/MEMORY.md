# Long-term memory

This package is the memory **backend**: a memory is an ordinary document in a RAG dataset,
written with `add_memory` and read with `search_memory` — the same hybrid retrieval,
reranking and postprocessing as any other dataset. Which dataset a call writes to is decided
by the caller's identity (a server-side ★ binding, § 2.3), never by the prompt, so an agent
never passes a dataset name or password.

The **preferred writer is the PCAI LLM gateway's session distiller** (§ 2): it map-reduces a
quiet conversation into a structured summary, and optionally a reusable procedure, and writes
them with the caller's own RAG key. Nothing is installed in the harness, and every agent that
talks to the gateway is covered by the same pipeline. The harness-side writers — opencode,
Open WebUI, DSH — still work and are documented in § 4; they are optional, and they are not
needed for traffic that goes through the gateway.

| Kind (`memory_kind`) | What one record is | Written by | Read with |
|---|---|---|---|
| `project-summary` | one distilled session: what was done, decisions, gotchas, how to proceed | gateway distiller (§ 2) | `search_memory` |
| `decision`, `preference`, `gotcha`, `fact`, … | one durable fact in the model's own words | any client calling `add_memory` | `search_memory` |
| `playbook` | one procedure with an inferred outcome and success/fail counters | gateway distiller's optional section (§ 3) | `recall_playbooks` |
| `session_history` | a raw transcript (fallback path only) | a harness plugin, or the distiller's fallback | `search_memory`, `forget_session` |

The tools you will actually call:

| Tool | What it does |
|---|---|
| `add_memory(text, metadata)` | write one memory (a client or an agent calls this) |
| `search_memory(query, top_k=5)` | recall from your own store |
| `recall_playbooks(task, k=3)` | recall procedures for a task class (§ 3.4) |
| `record_playbook_outcome(memory_id, outcome)` | score a playbook you applied (§ 3.4) |
| `consolidate_memories(dry_run=True)` | plan (or apply) the lifecycle pass (§ 3.5) |
| `list_memories(limit=20, kind=…)` | list what is stored, newest first |
| `delete_memory(memory_ids)` / `forget_session(session_id)` | remove records by id / one session's history |
| `memory_status()` | report-only probe of your write capability (§ 1) |
| `set_memory_dataset(dataset_name)` | bind the ★ from MCP instead of the web page |

All kinds share one dataset per identity. Every record carries `source`, `memory_kind`,
`memory_ts`, `memory_tags` and `session_id` in its payload. `source` is whatever the
writer declares — `gateway:distiller`, `opencode:memory`, `dsh:memory`,
`openwebui:memory`, else `unknown:memory` — so a curation pass can tell where a memory
came from without re-reading a transcript. Memories written before 2026-10-17 all carry
`opencode:memory` regardless of the real writer (the server used to hardcode it); treat
`source` on those as unknown.

---

## 1. What the store guarantees

- **One current record per (session, kind).** Re-writing a `session_history` or
  `project-summary` for the same `session_id` deletes the previous chunks first, so a
  re-distilled session replaces its predecessor instead of appending. Curated memories
  without a `session_id` are never touched. (Before 2026-10-14, re-distilled summaries
  appended; one curation pass found ~87 duplicate pairs.)
- **Long records are chunked.** Text is split at `MEMORY_MAX_TOKENS` (default 8192, set on
  the MCP container) and the provenance header is prepended to **every** chunk, so any
  retrieved fragment is attributable (`memory_chunks` / `chunk_index` / `chunk_total` /
  `memory_truncated`). Keep the value at or below the embedder's context window.
- **Near-duplicates are skipped at ingest** at cosine ≥ `RAG_DEDUP_THRESHOLD` (default
  0.995, read once when the DatasetManager is constructed — changing it needs a pod
  restart). Raising it toward 0.998 keeps more distinct facts; lowering it to ~0.97
  collapses more aggressively and starts merging facts that merely resemble each other.
  The comparison is against every point in the collection, per chunk.
- **Deletion is explicit.** `delete_memory` takes `memory_id` values from a prior
  `search_memory` / `list_memories` result — there is no query-directed deletion, so an
  agent can only remove what it has seen listed. A read-only grant (D26) refuses the delete.
- **A write-capability probe exists for automated writers.** `memory_status()` reports
  `{memory_available, dataset, writable, unlocked, detail}` for the current caller with no
  side effects (no unlock-cache write, no password-throttle consumption, no dataset
  mutation). `memory_available && writable` is what the gateway treats as "attached".

Short-term memory (a private, auto-expiring session dataset) is a different mechanism with
its own lifecycle — see [FEATURES.md](FEATURES.md) § Short-Term Memory and
[`stmem/README.md`](../stmem/README.md). It is not part of the long-term store described here.

---

## 2. The preferred path: the gateway session distiller

### 2.1 The pipeline: capture → gate → map → reduce → write

1. **Capture.** The gateway's canonical conversation store is the substrate, and every
   harness that uses the gateway feeds it: relayed agents are saved before the tool loop,
   plain chat clients are captured on input and converge as they resend history.
   `X-PCAI-Conversation: raw` opts a request out entirely, title-generation requests are
   skipped, and a single-exchange row (fewer than 4 messages) is retired without a distill.
2. **Wait for quiet.** A conversation becomes due when it has been idle for the debounce
   window (default **5 min**, admin-tunable; there is no env key). The housekeeping loop runs
   every **60 s** per pod and takes up to 20 rows per store, oldest first. A cross-replica
   lease (**300 s**) stops two pods distilling the same row, and a per-pass budget (**120 s**,
   first row never cut, later rows up to **900 s** each) bounds one sweep's share of the loop.
3. **Probe the attachment.** Before spending a model token, the gateway calls
   `memory_status` on the memory server **with the caller key's own headers**. The backend
   answers about its own caller, so the gateway never guesses a dataset name. Cached per key
   for **60 s**, probe timeout **10 s**. `attached = memory_available AND writable`
   (`unlocked` is not required). Not attached → `200 {"ok": false, "inert": true}` and
   nothing runs.
4. **Map.** A transcript over **200,000 characters** is split on blank-line block boundaries
   into windows and each window is compressed on its own call. The window is
   `min(700_000, max(200_000, ceil(len / 23)))`, re-planned up to six times so the whole
   transcript fits in **24 chunks** — coverage is never traded for a chunk count. Each map
   call has a **700-token** budget. The rendered transcript truncates tool-call arguments at
   400 characters and tool results at 600, and is capped at 8,000,000 characters.
5. **Reduce.** One call reduces the map notes into the final document, output cap
   **4096 tokens** (admin range 512–32768; the cap is headroom, not a target). Two guards
   reject a partial document: a reply that hits the cap (`finish_reason: length`) is
   refused whole, and a document missing any required section fails the completeness check.
   Both leave the row due for the next sweep.
6. **Write.** `add_memory` on the memory server with
   `metadata: {kind: project-summary, session_id, source: gateway:distiller, prompt_version}`,
   write timeout **30 s**. Before the write, a `search_memory` probe suppresses a
   near-duplicate summary from a **different** session at 0.70 token containment (a
   re-distill of the same session is allowed through). A body floor (`minDocChars`, chart
   default 100) drops stub documents.
7. **Playbook (optional).** When the trace carries tool data and the session qualifies, a
   second document of kind `playbook` is written. The section is stripped from the summary
   either way, so the summary stays the four-section contract. § 3 has the gate.

The document contract:

    [MEMORY INDEX | project: <slug> | type: session-summary | topics: <a,b,c>]
    ## What we did
    ## Key decisions & rationale
    ## Gotchas
    ## How to proceed

Target length is 250–600 words total. A conversation that continues after distillation is
distilled again (canonical rows are due whenever the stored row changed; the conversations
store drops its marker on a new message), and supersede-in-place keeps one current summary
per session.

### 2.2 Setup: SSO → memory dataset → key → `X-API-Key`

Five steps across two deployments. Steps 1–3 are on the RAG server, step 4 is on the
gateway, step 5 is the operator switch.

**0. Preconditions.**

| Where | Setting | Default | Why |
|---|---|---|---|
| RAG chart | `security.accessStore` | `true` | the ★ binding and the key registry live here |
| RAG chart | `security.accessSelfMint` | `false` | self-service key minting; opt-in since the 2026-10-16 remediation |
| RAG chart | `oidc.enabled` or `security.trustProxyIdentity` | off | self-mint needs an SSO proof of identity |
| RAG chart | `security.datasetsCreateAllowed` | `true` | the one-click "Create memory dataset" button creates a dataset |
| Gateway chart | `settings.memory.distiller.enabled` | `false` | when false the distill routes are unmounted (404) |
| Gateway chart | `PCAI_LLM_SECRETS_MASTER_KEY` | — | per-key credential writes 503 without it |

**1. Create the memory dataset, signed in as yourself.** On the RAG homepage, when your
identity has no memory binding, a panel offers **Create memory dataset**. The button runs a
retryable four-step flow — `POST /api/datasets` (a 409 "exists" counts as done),
`POST /api/datasets/{name}/select`, `POST /api/access/memory-dataset {"dataset": name}`,
then a whoami refresh — so **the ★ is automatic**. The suggested name is
`<your-identity>-memory`.

The manual route is the same three states by hand: create the dataset (give it a password if
you want one), select it on `/access` (a protected dataset's password is entered once and
saved per identity), then click ☆ on its row. Only one dataset holds the ★ at a time, and
it must be **writable**: a read-only grant is refused with *"bind a dataset you can write"*
(D26). `POST /api/access/memory-dataset {}` clears the binding; clearing always works.

**2. Mint your key.** `/access` → **Your API key** → **Mint**
(`POST /api/access/mint-key`, optional body `{"rotate": true}`). The response is the only
time the full key is returned; every later read returns a masked view, even to its owner.

| Refusal | Meaning |
|---|---|
| 409 *"SSO self-mint is not enabled on this deployment"* | `security.accessSelfMint` is off |
| 403 *"Key minting is not a power an API key carries"* | you are signed in with a key, not SSO — a key can never mint a key |
| 403 for an admin | admins mint through the admin panel (D17), not self-service |

No SSO on the deployment? An admin mints for you on `/access` → admin panel → *Mint key…*,
with the same storage and semantics. Minting never changes grants: the key carries exactly
your current access (operator ACLs ∪ your selections).

**3. Point the dataset at the key.** The ★ is already attached to *your* identity, and the
key resolves to that identity — so there is nothing else to configure on the RAG side. The
dataset name and password are never sent anywhere: the backend resolves both from the
presented key (§ 2.3).

**4. Attach the key to your gateway key.** Gateway homepage → **MCP tools** → `mm-rag` →
header name `X-API-Key`, value = the key from step 2 → **Save cred**
(`PUT /v1/mcp/creds/mm-rag` with `{"server": "mm-rag", "headers": {"X-API-Key": "..."}}`).
Admin path: **Admin → Keys → creds** (`PUT /admin/keys/{key_id}/mcp-creds`, same body).

Why this works: the gateway authenticates to `mm-rag` with its own server-level credential,
and the per-key override is merged **last-wins** over it. The backend's delegation rule (D19)
makes `X-API-Key` outrank a co-presented `Authorization: Bearer`, so one request carries
both credentials and your identity wins. That is what lets many tenants share one registered
MCP server.

Rules for the credential row:

- **Write-only.** Values are Fernet-encrypted and no endpoint returns them; `GET` lists
  header *names* only.
- **Replaced wholesale per server.** Saving `{"X-API-Key": …}` replaces what that key had
  stored for `mm-rag`; to clear, `DELETE` (an empty `PUT` is refused).
- **Validated:** header names `[A-Za-z0-9-]+`, at most 16 headers, values ≤ 512 characters.
  Reserved names are refused — the gateway stamps its own caller-attribution headers after
  the merge.
- **Scope:** the override applies to that key's calls to that server only, and grants
  nothing — credentials are not grants.
- **Visibility gotcha:** under the default `explicit` grant mode the MCP-tools dialog lists
  only servers on which your key holds at least one granted tool. If `mm-rag` is missing,
  ask for one `mm-rag` grant; the REST write itself works either way.
- **Rotation:** rotating the *gateway* key copies the credential row verbatim; rotating the
  *RAG* key requires re-saving the header (§ 5.1).

**5. Turn the distiller on and verify.** Operator: set
`settings.memory.distiller.enabled: true` and confirm the admin panel shows **Runtime
enabled**. Then, from the gateway checkout on a machine with cluster access:

    python3 scripts/check_memory_feed.py            # one-shot, exit 0 = feed healthy
    python3 scripts/check_memory_feed.py --wait 600 # sample, wait, re-sample

The check walks the chain: deployed image tag and distiller env gates → Postgres errors from
distiller SQL → the sweep advancing (newest marker) → the memory dataset's
`document_count` **moving between two samples**. A moving count is the only evidence that
memory is landing; pods Ready and a live tag are claims. For a single key, call
`memory_status` through the gateway and read `dataset` and `writable`.

### 2.3 Which dataset a call uses

Dataset, in this order — first hit wins:

1. `X-Memory-Dataset` request header (client-set; the legacy and enrollment path)
2. the caller's ★ binding from the access store, falling back to `MEMORY_DATASET` (env)
3. an explicit `dataset_name` **argument** — only when nothing above resolved

An explicit argument that **disagrees** with a resolved binding is refused rather than
honoured. That is the prompt-injection guard: a model cannot retarget memory writes at
another identity's store.

Password, in this order: explicit `password` argument → `X-Dataset-Password` header →
the saved selection password for that dataset → `RAG_MEMORY_PASSWORD` (env).

> `RAG_MEMORY_DEFAULT` (`security.memoryDefault`) is rendered by the chart and named in the
> access-store module, but the resolver never reads it. Use the ★ or `MEMORY_DATASET`.

### 2.4 Configuration

Chart/env keys (restart required):

| Key | Default | Effect |
|---|---|---|
| `settings.memory.distiller.enabled` | `false` | master switch; false unmounts the routes (404) |
| `settings.memory.distiller.server` | `mm-rag` | registry row the **probe** resolves |
| `settings.memory.distiller.tool` | `add_memory` | write tool |
| `settings.memory.distiller.probeTool` | `memory_status` | capability probe |
| `settings.memory.distiller.gateBackoffS` | `900` | how long a gate-skipped row waits before retrying (0 = every pass) |
| `settings.memory.distiller.rawFallback` | `true` (chart) | on a model failure after the gates, write the raw transcript as `session_history`; `false` (the G2 example) leaves the row due instead |
| `settings.memory.distiller.minDocChars` | `100` (chart) | body floor; a shorter document is dropped as a stub |
| `settings.memory.distiller.disableThinking` | `true` | sends `chat_template_kwargs {"enable_thinking": false}`; engines without the kwarg ignore it |

Admin panel keys (no redeploy; DB-backed, audited):

| Key | Default | Effect |
|---|---|---|
| `enabled` | `true` | AND-ed with the env switch; off = 503 "paused by admin" |
| `model` | empty | summarizer model; empty = the caller's own routing |
| `offpeak_only` | `false` | scheduled distills run only while the summarizer model's off-peak evaluator reports low demand |
| `debounce_minutes` | `5` | quiet window before a conversation is due |
| `max_tokens` | `0` → 4096 | reduce output cap (512–32768 when set) |

> The off-peak trap: with `offpeak_only: true` and the deployment's off-peak feature
> disabled (no per-model evaluator, no PromQL), the fallback verdict is "busy", so the sweep
> returns on every pass and the feed silently never runs.

### 2.5 When nothing is written

| Situation | What happens |
|---|---|
| Key not attached (no ★, no header dataset) | `200 {"ok": false, "inert": true}`; no model spend |
| Probe error or timeout | read as not attached (fail-safe inert) |
| Model failure after the gates, `rawFallback: true` | the raw transcript is written as `session_history` — nothing is lost, but a raw transcript chunks into many fragments and dilutes recall |
| Model failure, `rawFallback: false` | nothing is written, the row stays due and backs off; the conversation is still in the canonical store |
| Reply hit the output cap, or a required section is missing | rejected whole, row left due |
| Near-duplicate of another session's summary (0.70 containment) | suppressed, and the row is marked done so the map-reduce is not re-spent |
| Body under `minDocChars` | dropped as a stub, row marked done |
| Summary write fails | one retry as `session_history` with the raw transcript, regardless of `rawFallback` |

A playbook write failure never fails the summary write: the playbook is best-effort, logged,
and the summary result is unchanged.

### 2.6 Pointing the distiller at a different memory server

The distiller is not mm-rag-specific. Any MCP server satisfying this contract integrates by
changing chart values:

1. **A write tool** taking `{text, metadata}`; the gateway sends
   `metadata: {kind, session_id, source, prompt_version}`.
2. **A probe tool** taking no arguments and returning JSON with at least
   `{memory_available, writable}` (optionally `dataset`, `unlocked`, `detail`), answered
   **about its own caller** from the presented credential — the gateway never passes an
   identity.
3. **Per-user identity by request header**, so a per-key override can select the caller
   (the mm-rag pattern: `X-API-Key`, or the legacy `X-Memory-Dataset` /
   `X-Dataset-Password` pair).

Two gaps to know before renaming servers: the **probe** resolves
`settings.memory.distiller.server` while the **write** and both due-query joins resolve
`settings.memory.enroll.server`, so set both; and a backend without a probe tool is inert —
the "tools/list fallback" described in some code comments does not exist.

---

## 3. Playbook memory (procedural)

Facts and session summaries do not tell an agent how a *class of task* was solved. A playbook
is a procedure with a task signature, the conditions it applies to, ordered steps, known
failure modes, an outcome inferred from the trace, and success/fail counters. It is stored
as its own memory document, so recall returns the procedure without the session around it,
and it is ranked by evidence rather than by how plausible the prose reads.

### 3.1 The record

    {"task_signature": "recover a CrashLoopBackOff pod whose finalizer never clears",
     "applies_when":   ["deletionTimestamp set", "kubectl delete hangs"],
     "steps":          ["check finalizers", "check webhook", "check subresource"],
     "failure_modes":  ["assumed RBAC"],
     "outcome":        "success" | "abandoned"}

Exactly those five keys — an extra key rejects the record. Bounds: `task_signature` 8–200
characters on one line; 1–8 `applies_when`; 1–15 `steps`; 0–8 `failure_modes`; all
non-empty strings. Stored payload adds `playbook_key`, `steps_fingerprint`, `outcome`,
`outcome_source`, `evidence_thread`, `last_validated`, `success_count`, `fail_count`,
`last_note`.

### 3.2 Emission: what the gateway enforces

The distiller prompt may append one `## Playbook` section (fenced JSON) after the four
required sections. The section is optional so that a legitimately short document never fails
the completeness check.

Two decisions are made server-side, not by the model:

**The gate.** Applied whenever the trace carries tool data (assistant tool calls or tool
rows). A session qualifies only with **at least 4 tool calls**, **fewer than 3 denied tool
results**, **no repeated identical call (3+)**, and no budget marker. Below the bar the
section is stripped and no playbook is written, even if the model emitted one. A trace with
no tool data is structurally indeterminate, so it stays eligible and the prompt-side gate
governs.

**The outcome label is inferred from trace signals**, and the model's own claim is
discarded:

| Signal | Result |
|---|---|
| budget marker (`budget_exceeded`, `budget exceeded`) | `abandoned` |
| any denied tool result (1+) | `abandoned` |
| the same call twice or more | `abandoned` |
| tool-error ratio > 0.5 over 4+ results | `abandoned` |
| none of the above | `success` |

`outcome_source` is `inferred` only for those labels. Where nothing is inferable — the
inline `POST /v1/distill` path has no message rows, or the trace carries no tool data — the
model's claim may be stored but is stamped `outcome_source: "unverified"`. A self-assessed
label wearing "inferred" is the failure mode this field exists to prevent, so the two are
never conflated.

The playbook is a **second** document; the summary body is byte-identical to what it would
have been. A failed playbook write is logged and swallowed.

### 3.3 Storage: supersession and counters

- `playbook_key = sha256(normalized task signature)` identifies the task class.
- `steps_fingerprint = sha256(normalized steps)` identifies the procedure.
- A new record **supersedes** an old one only when **both** match: same task class, same
  procedure. It replaces the prior document and inherits its counters.
- Same task signature but different steps is a second **variant**, not a rewrite: both are
  kept, ranked by evidence, and recall reports the disagreement.
- Counters merge with `max()`, so a replayed or retried supersession cannot inflate the
  evidence. The gateway emits `success_count: 0`, `fail_count: 0` on every new record;
  the store does the inheriting.
- Supersession is a delete-then-write, which is not atomic: the prior record is snapshotted
  first and restored if the new write fails, so a failed write cannot destroy a playbook and
  its counters.

### 3.4 Recall and the evidence loop

`recall_playbooks(task, k=3)` matches the task lexically against each record's
`task_signature` and `applies_when` (token overlap). If nothing matches it returns the
whole store ranked by evidence and says so, so the model can judge relevance itself.

Ranking is by **smoothed success rate** `(success + 1) / (success + fail + 2)` — Laplace
smoothing, so 9/2 still outranks 1/1 while one success beats an untried record. Ties break on
recency, then on `memory_id`. An untried playbook sorts **last** regardless of similarity and
carries `evidence: "unproven"`.

`record_playbook_outcome(memory_id, "success" | "fail", note="")` is the write half of the
loop: it increments the counter, stamps `last_validated` and stores `last_note` (≤ 500
characters). A playbook that is recalled but never scored stays unproven and sorts last
forever — the counter is the only ranking signal the store trusts.

**Disagreement is a state to report, not an error to resolve.** Two playbooks for the same
task signature with opposite steps are both returned, with their counts, and the conflict is
stated. Do not collapse them with a summarizer.

Two limits worth knowing: recall scrolls at most 500 playbook points per call, and conflicts
are detected among the records the call returns — with `k=1` a disagreement is not surfaced,
so ask for the default 3.

### 3.5 Consolidation (the lifecycle pass)

`consolidate_memories(dry_run=True, limit=500)` plans — and only on request applies — three
things:

- **Importance**: `kind_weight × (1 + log1p(access_count)) × freshness`, where
  `freshness = 0.75 + 0.25 × 2^(-age/half_life)` (bounded so freshness can order two
  otherwise-equal records but never outweigh decay). Kind weights: playbook 1.0, decision
  0.85, preference 0.75, project-summary 0.6, note 0.5, session_history 0.35.
- **Decay**: `importance × exp(-ln2 × age_days / half_life)`, half-life **30 days**.
- **Archive set**: a record is archived only when its decayed score is below the floor
  (**0.15**) **and** it was never accessed **and** its kind is not protected. All three,
  because any one alone archives something valuable. `playbook` is a protected kind and is
  never auto-archived. Nothing in this package increments `access_count` today — recall does
  not count — so the "never accessed" condition is always true in practice; and an undated
  record is scored at age 0, which keeps its score at its kind weight (≥ 0.35) and above the
  floor. The pass therefore reports a plan and archives little until a recall-side counter
  exists. A record that carries no date is never archived on a guess.
- **Contradictions**: near-duplicate pairs (cosine ≥ **0.92**) whose advice markers point in
  opposite directions. Always report-only (up to 200 pairs): a wrong automatic merge is
  unrecoverable.

Dry run writes nothing. Applying deletes the archive set and writes decay scores back as a
payload patch, so the next pass is explainable. There is deliberately **no scheduled
consolidation job** — it is an operator action. If you add a cron entry, set
`concurrencyPolicy: Forbid` so passes never overlap.

### 3.6 What is deliberately absent

- No auto-merge of contradictory playbooks (§ 3.5).
- No training-loop consumption of the inferred labels; they are inferred, not verified.
- Yield is low: most sessions are not procedures, so expect the store to grow slowly and
  judge the feature by whether the playbooks it produces get recalled and scored.
- The gateway half is upstream as of gateway **v4.1.3** (prompt version
  `dsh-2026-11-10`). This repo keeps `integrations/pcai_llm_playbook/` — the pure contract
  module, an idempotent patcher for older gateway checkouts, and its tests. The overlay copy
  is byte-identical to the gateway's `src/pcai_llm/core/playbook.py`; edit the copy here and
  re-run the patcher only when the gateway needs it re-applied
  (`apply_playbook_patch.py --check --root <gateway>`).

---

## 4. Other writers (client-side, optional)

These predate the gateway distiller and still work. Use one when the agent's traffic does not
pass through the gateway, or when you want a harness-side record in addition to the distiller.
The MCP-based writers (opencode, DSH) write to the same ★ dataset through the same tools; the
Open WebUI filter derives its own per-user dataset instead (§ 4.2).

### 4.1 opencode

Two pieces, either alone or together:

- **MCP tools.** One `rag` connection, bearer-authenticated (a Keycloak access token or a
  minted key); all tools exposed; no dataset or password in any header. Template:
  [`harness_memory_features/opencode.jsonc`](harness_memory_features/opencode.jsonc). Set
  `MM_RAG_BEARER_TOKEN` before launching. The legacy two-connection pattern
  (`rag-memory` + `rag-knowledge` with `X-Memory-Dataset`/`X-Dataset-Password`) still
  works, but on a key-unconfigured deployment the anonymous identity holds only the
  `MEMORY_DATASET` grant, so a header naming any other dataset is refused — set
  `MEMORY_DATASET` and omit the header. See [MCP.md](MCP.md) § 3.2.
- **Session logger plugin (optional).** Writes a structured `session_history` (prompts,
  responses, tool calls, file changes) about 45 s after a session goes quiet, and flushes on
  exit. Template:
  [`harness_memory_features/opencode-memory/plugins/session-memory-logger.ts`](harness_memory_features/opencode-memory/plugins/session-memory-logger.ts);
  it is a no-op until `RAG_MEMORY_DATASET` is exported, and it authenticates with the same
  bearer (`RAG_MEMORY_BEARER_TOKEN` overrides it). `memory-provenance.ts` attaches git and
  session provenance to every `add_memory`; `session-id.ts` gives the model a
  `session-id` tool. Install:

      mkdir -p ~/.config/opencode/plugins ~/.config/opencode/tools
      cp documentation/harness_memory_features/opencode-memory/plugins/*.ts ~/.config/opencode/plugins/
      cp documentation/harness_memory_features/opencode-memory/tools/*.ts  ~/.config/opencode/tools/

  Plugins load at startup, so restart opencode. Keep them only in the global config: a copy
  in a project's `.opencode/` loads a second time in that repo (harmless — the server's
  near-duplicate dedup skips the second write — but wasteful).

The recall/write policy the model should follow is in [AGENTS.md](AGENTS.md); it is
harness-neutral and worth copying into a global `AGENTS.md`.

Verify: `opencode mcp list` shows the `rag` connection, and
`~/.local/share/opencode/log/session-memory.log` (override the directory with
`SESSION_MEMORY_LOG_DIR`) shows `[session-memory]` lines.

### 4.2 Open WebUI

A filter (`openwebui_extension/filter.py`) with an **inlet** that recalls at conversation
start and an **outlet** that asks a small distillation LLM to write after each reply. It talks
to the RAG REST API directly — no MCP.

Valves are global, so per-user secrets are derived at runtime from the SSO-authenticated
`__user__` identity:

    dataset_name = MEMORY_DATASET_PREFIX + sanitised(__user__.id)     e.g. owui-memory-a1b2c3d4
    password     = base64url(HMAC-SHA256(MEMORY_SECRET, __user__.id))[:18]   (24 chars)

With `MEMORY_SECRET` set, one leaked password exposes one user; with it empty, all users
share `MEMORY_PASSWORD` and only the dataset name separates them. `MEMORY_AUTO_CREATE = true`
creates a user's dataset on first write. Changing `MEMORY_SECRET` re-derives every password,
so existing datasets become inaccessible — re-create them or update their passwords.

Full valve reference, media routing and the SQL-lessons loop:
[`openwebui_extension/README.md`](../openwebui_extension/README.md).

### 4.3 DSH

- **Through the gateway (default):** nothing to install. DSH traffic feeds the canonical
  store, so the distiller covers it like any other client; the agent only needs `mm-rag` in
  its tool set for on-demand `search_memory` / `recall_playbooks`.
- **Harness-side distiller:** the `@deepseek-ai/dsh-session-memory-distiller` plugin needs a
  `provider` and `model` plus the transport config (`url`, and
  `RAG_MEMORY_DATASET`/`RAG_MEMORY_PASSWORD` in the DSH process env, or a ★ binding).
  Without provider+model every write falls back to the raw transcript.
- **Session logger host plugin (optional):** the template at
  `harness_memory_features/dsh-memory/plugins/session-memory-logger.ts` mirrors the opencode
  plugin — it reconstructs the session surface and writes `kind: session_history` after the
  session goes quiet. It is a host-plane plugin (it needs Node globals, which the dynamic
  sandbox blocks) and reads `RAG_MEMORY_DATASET`/`RAG_MEMORY_PASSWORD` from the DSH process
  env. Install and runtime notes:
  [`harness_memory_features/dsh-memory/README.md`](harness_memory_features/dsh-memory/README.md).

---

## 5. Operations

### 5.1 Rotation

- **RAG key**: rotate on `/access` (`{"rotate": true}`); the old key stops authenticating
  immediately. Re-save the `X-API-Key` override on the gateway key afterwards — an unknown
  or revoked key does **not** fall back to the gateway's server-level credential; the backend
  answers 401 and the distiller logs it as a probe failure.
- **Gateway key**: `POST /admin/keys/{id}/rotate` copies `mcp_server_creds` verbatim
  (`creds_copied` in the response), so the memory identity survives with no re-prompt.
- **OWUI `MEMORY_SECRET`**: re-derives every per-user password; existing datasets become
  inaccessible (§ 4.2).

### 5.2 Multi-replica deployments

The MCP unlock cache is per-process; the REST unlock cache is Redis-backed. On a multi-replica
chart, pass `password=` on each MCP tool call, or `select_dataset` once so the password is
saved server-side (the ★ path does this). The gateway distiller is unaffected — it resolves
everything from the presented key.

### 5.3 Correcting, deleting, curating

Write a corrected memory and tell the user the old one is superseded (dedup will not catch it
because the text differs), or delete by explicit id with `delete_memory`.
`forget_session(session_id)` removes one session's stored history only. REST equivalents:
`DELETE /api/datasets/{name}/documents/{doc_id}`.

Two curation scripts ship in `scripts/`:

- `dedupe-memories.py` — reads a full-fidelity JSONL export and groups duplicates two ways:
  same `session_id` + `memory_kind` (what supersede-in-place would have done at write time),
  and near-identical records across sessions (shingle-Jaccard ≥ 0.70, which catches one
  conversation distilled repeatedly under fresh thread ids). Dry-run by default; it writes
  the deletion manifest it would apply.
- `migrate-my-memory.py` — upgrades a memory dataset to the hybrid dense + BM25 schema by
  exporting and re-importing it (the re-embed rebuilds the sparse vectors). It keeps the
  export as the rollback copy and re-applies the dataset password on import.

### 5.4 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Distill routes 404 | `settings.memory.distiller.enabled` false | set it true and restart |
| Distill routes 503 | admin toggle off | Admin UI → Memory Distiller → enabled |
| `{"ok": false, "inert": true}` | key not attached | run `memory_status`; check the ★ and the header row |
| Probe `memory_available: false` | no ★ and no `X-Memory-Dataset` | create/star a dataset (§ 2.2 step 1) |
| Probe `writable: false` | read-only grant on the ★ | get an rw grant |
| Probe detail *"not in the enabled registry"* | server row missing or disabled | register + enable `mm-rag`; check `settings.memory.distiller.server` |
| Probe detail *"memory probe failed: …"* | stale RAG key or transport | re-save the header override (§ 5.1) |
| `memory_status` says attached but the count is flat | watching the wrong dataset | resolve which dataset the *key* uses (§ 2.3) |
| Memory lands in an unexpected dataset | a stale `X-Memory-Dataset` header beats the ★ | update or DELETE the header override |
| opencode: `ToolError: No memory dataset specified` | no ★, no header, no `MEMORY_DATASET` | star a dataset, or export `RAG_MEMORY_DATASET` |
| opencode: no `[session-memory]` lines | plugin not loaded | restart opencode; check the plugin path |
| OWUI: no memories for a new user | dataset does not exist | `MEMORY_AUTO_CREATE=true`, or pre-create it |
| OWUI: `Memory store failed` | derived password ≠ dataset password | re-create the dataset or restore the old secret |
| Both servers exit at startup: `MEDIA_TOKEN_SECRET is required` | the shared media HMAC secret is unset | set `security.mediaTokenSecret` |
| Recall feels noisy | paraphrastic duplicates accumulating | raise `RAG_DEDUP_THRESHOLD` toward 0.998 |

---

## 6. Files

| File | What is in it |
|---|---|
| `src/multimodal_rag/mcp_server.py` | memory tools, `_MemoryHeaderMiddleware`, dataset/password resolution |
| `src/multimodal_rag/dataset_manager.py` | memory write, supersede, playbook supersession, chunking |
| `src/multimodal_rag/playbook.py` | store-side playbook contract: key, fingerprint, ranking, conflicts, formatting |
| `src/multimodal_rag/memory_consolidation.py` | importance/decay planner and the archive/contradiction pass |
| `src/multimodal_rag/api_server.py` | `/api/access/*` (self-mint, ★, selections), dataset create/select, short-term memory |
| `src/multimodal_rag/templates/index.html` | the homepage memory panel and the one-click create flow |
| `openwebui_extension/filter.py` | OWUI inlet (recall) + outlet (distil/store), per-user HMAC, auto-create |
| `documentation/harness_memory_features/opencode-memory/` | opencode plugin and tool templates |
| `documentation/harness_memory_features/opencode.jsonc` | opencode MCP config template |
| `documentation/harness_memory_features/dsh-memory/` | DSH host-plugin template |
| `documentation/AGENTS.md` | the recall/write policy an agent should follow |
| `integrations/pcai_llm_playbook/` | the gateway-side playbook contract, patcher and tests |
| `scripts/dedupe-memories.py` | curation pass: same-session and cross-session duplicate detection (dry-run by default) |
| `scripts/migrate-my-memory.py` | export → re-import a memory dataset to rebuild the hybrid dense + BM25 schema |
| gateway `scripts/check_memory_feed.py` | end-to-end feed check (tag → gates → sweep → moving count) |
| [MCP.md](MCP.md) | the generated tool reference and connection configs |
| [FEATURES.md](FEATURES.md) | design rationale for the mechanisms above |
