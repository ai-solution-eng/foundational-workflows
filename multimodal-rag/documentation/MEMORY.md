# Long-term memory

This package is the memory **backend**: a memory is an ordinary document in a RAG dataset,
written with `add_memory` and read with `search_memory` — the same hybrid retrieval,
reranking and postprocessing as any other dataset. Which dataset a call writes to is decided
by the caller's identity (a server-side ★ binding, § 2.3), never by the prompt, so an agent
never passes a dataset name or password. Procedural memory adds a second, optional binding —
the **playbook dataset** (§ 3.7) — which routes new playbooks to a team-shared store and
merges shared playbooks into recall; it is resolved server-side the same way.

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
| `playbook` | one procedure with an inferred outcome and success/fail counters | gateway distiller's optional section (§ 3) | `recall_playbooks` (personal + shared, § 3.4/§ 3.7) |
| `session_history` | a raw transcript (fallback path only) | a harness plugin, or the distiller's fallback | `search_memory`, `forget_session` |

The tools you will actually call:

| Tool | What it does |
|---|---|
| `add_memory(text, metadata)` | write one memory (a client or an agent calls this); `metadata.kind == "playbook"` routes to the playbook dataset (§ 3.7) |
| `search_memory(query, top_k=5)` | recall from your own store |
| `recall_playbooks(task, k=3)` | recall procedures for a task class from your personal + shared scopes (§ 3.4, § 3.7) |
| `record_playbook_outcome(memory_id, outcome)` | score a playbook in whichever scope owns it (§ 3.4) |
| `consolidate_memories(dry_run=True)` | plan (or apply) the lifecycle pass — personal memory only (§ 3.5) |
| `list_memories(limit=20, kind=…, scope=…)` | list what is stored, newest first; `scope="playbooks"` lists the shared playbook store (§ 3.7) |
| `delete_memory(memory_ids)` / `forget_session(session_id)` | remove records by id (either scope; § 3.7) / one session's history (personal only) |
| `memory_status()` | report-only probe of your write capability and playbook resolution (§ 1) |
| `set_memory_dataset(dataset_name)` | bind the ★ from MCP instead of the web page |
| `set_playbook_dataset(dataset_name)` | bind (or clear → deployment default) your shared playbook dataset from MCP (§ 3.7) |

Every kind except `playbook` lives in the caller's one personal memory dataset (the ★, § 2.3).
With shared playbooks enabled (§ 3.7), new `playbook` records are routed to the **playbook
dataset** instead — the deployment default (G2: `team-playbooks`) or a per-identity binding —
and `recall_playbooks` reads both scopes.

Every record carries `source`, `memory_kind`,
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
  agent can only remove what it has seen listed. `search_memory` emits each hit’s Qdrant
  point id as `memory_id` (the private `_point_id` transport key is stripped);
  `list_memories` lists `memory_id` per row as well. A read-only grant (D26) refuses the delete.
  Each id is located in the personal memory dataset or the playbook dataset (shared first)
  and the normal write gate applies on the scope that owns it (§ 3.7); the narrow
  shared-playbook scoring allowance does **not** permit emitting, superseding or deleting a
  shared playbook.
- **A write-capability probe exists for automated writers.** `memory_status()` reports
  `{memory_available, dataset, writable, unlocked, detail, playbooks_enabled,
  playbook_dataset}` for the current caller with no side effects (no unlock-cache write, no
  password-throttle consumption, no dataset mutation). `memory_available && writable` is
  what the gateway treats as "attached"; `playbooks_enabled` / `playbook_dataset` (the
  effective shared playbook dataset, or null) are informational additions (§ 3.7).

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
>
> The **playbook dataset** has its own chain — explicit playbook binding → `RAG_PLAYBOOK_DEFAULT`
> → no shared store — described in § 3.7. `add_memory` sends `kind: "playbook"` records
> through that chain and every other kind through the chain above.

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
and it is ranked by relevance to the task and by evidence, not by how plausible the prose reads.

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
`last_note`, and — when known — `project` (optional provenance, § 3.2), `author_identity`,
`last_scored_by`, `last_outcome`.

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
**Project provenance.** When the summary's first `[MEMORY INDEX | project: <slug> | …]` header
names a project, the emitted playbook metadata carries `project` (the slug, stripped and
bounded to 64 chars of `[a-z0-9-]`); an absent project is fine and never fails the write.
`project` is optional provenance that travels through `add_memory` → `record_from_payload` →
recall and curation; it is **not** a recall filter.

### 3.3 Storage: supersession and counters

- `playbook_key = sha256(normalized task signature)` identifies the task class.
- `steps_fingerprint = sha256(normalized steps)` identifies the procedure.
- A new record **supersedes** an old one when **both** match: same task class, same
  procedure — or when the same-session gateway rule below applies. It replaces the prior
  document and inherits its counters.
- Same task signature but different steps is a second **variant**, not a rewrite: both are
  kept, ranked by evidence, and recall reports the disagreement.
- Counters merge with `max()`, so a replayed or retried supersession cannot inflate the
  evidence. The gateway emits `success_count: 0`, `fail_count: 0` on every new record;
  the store does the inheriting.
- **Inherited evidence is marked.** When a supersession carries counters from a prior record,
  the store stamps `evidence_inherited: true` on the patch — and
  `inherited_text_changed: true` when the procedure prose was rewritten (the same
  signature/steps but changed `applies_when`, body or `failure_modes`). Recall propagates
  both markers on the record and `format_recall` appends
  `evidence inherited from a superseded record (text changed)` to the record's facts line,
  so "proven" counts transferred onto rewritten prose are never read as that procedure's own
  evidence. The gateway's `## Recalled playbooks` block marks the TASK line with
  `[inherited evidence]` (or `[inherited evidence; text changed]`) right after the evidence
  counters and before the `| id:` handle; a normal record's block is unchanged.
- Supersession is a delete-then-write, which is not atomic: the prior record is snapshotted
  first and restored if the new write fails, so a failed write cannot destroy a playbook and
  its counters.

- **Same-session gateway supersession (7.2.0, 2026-12-18).** A gateway re-distill of one
  session can reword a procedure enough that `playbook_key` and/or the steps fingerprint
  change; the key+steps rule above would then keep both records (live: `d676b6a3` duplicated
  `f6bc87cb` from one session; `94384ae2` duplicated `8067493c`). So an incoming playbook is
  ALSO matched against the target dataset's existing playbooks of the **same session** when
  it is gateway-produced — `metadata.source == "gateway:distiller"` **or** `prompt_version`
  starting with `dsh-` — and carries a real session id (`session_id`, falling back to
  `evidence_thread`; `-` or absent opts out). Matching records are deleted first and the new
  record inherits their counters with `max()` (never summed; a prior may be both key-matched
  and same-session). `evidence_inherited: true` is stamped when any prior had trials;
  `inherited_text_changed: true` when any prior's signature or steps differ from the incoming
  record. Curation/manual records (other source, no `dsh-` prompt_version, or no session) are
  untouched. Journal, snapshot, and compensating-restore discipline are the same as the
  key+steps rule: all records the write removes are journalled and snapshotted.
### 3.4 Recall and the evidence loop

`recall_playbooks(task, k=3)` matches the task against each record's `task_signature` and
`applies_when` by **hybrid relevance** — stopword-filtered content-token overlap plus, when
available, the dataset embedder's semantic nearest neighbours.

- **Content tokens.** Tokens are `[a-z0-9_]{2,}` lowercased minus a stopword list (common
  English words such as "the", "in", "fix", "update", "check"; domain words like pod,
  gateway, deploy, memory, dataset, playbook stay). A stopword-only overlap is not a match —
  "fix a typo in a README" does not match on "in" or "the".
- **Lexical coverage.** `lex_cov` is the IDF-weighted share of the task's content tokens that
  appear in the record's `task_signature` + `applies_when`: `idf(t) = log(1 + (N+1)/(df(t)+1))`
  over the deduped candidate set, coverage = Σ idf(t) over shared task tokens / Σ idf(t) over
  all task content tokens (0 when the task has no content tokens).
- **Semantic candidates (best-effort, fail-soft).** Each scope also asks the dataset's vector
  store for the `RAG_PLAYBOOK_SEMANTIC_K` (default 30) nearest `playbook` points; a hit
  already found lexically gets its `semantic_score` (cosine similarity) attached, and an
  unseen hit is appended as a new candidate. The path is skipped silently when the
  embedder/vector store is unavailable; `RAG_PLAYBOOK_SEMANTIC=0` disables it. Lexical
  recall still works without it.
- **Matched.** A record is `matched` when `lex_cov ≥ RAG_PLAYBOOK_LEX_FLOOR` (default **0.34**)
  **or** `semantic_score ≥ RAG_PLAYBOOK_SEM_FLOOR` (default **0.55**). `relevance` is
  `max(lex_cov, semantic_score or 0)`, clamped to 0–1. Records carry `matched`, `relevance`,
  `lex_coverage` and `semantic_score` (or null) alongside the evidence fields.
- **Selection.** If any record matched, only the matched records are ranked and returned, and
  the `note` says they are ranked by relevance and evidence. If none matched, the call falls
  back to the whole store ranked by evidence (each record `relevance: 0`, `matched: false`) and
  the `note` says so — the model can judge relevance itself.

- **Near-duplicate collapse (7.2.0).** After ranking (matched or fallback path) and *before*
  the `k` slice, the ranked records are union-find clustered on content-token Jaccard over
  `task_signature` + `applies_when`; any cluster whose pairwise similarity is ≥
  `RAG_PLAYBOOK_NEARDUP_JACCARD` (default **0.30**; `0` disables) keeps only its best-ranked
  member and the other variants are dropped from the response (they stay stored). Cross-
  session wave variants reword the same task class enough that `playbook_key` and steps differ
  (live: signature+applies Jaccard .33–.47 for the cluster vs .21–.28 for the canonical, and
  the highest distinct pair in the 138-store is .23), so .30 collapses the wave without
  touching known distinct pairs; pairs at or below .25 are never collapsed at the default.
  A deliberate **conflict** — same `playbook_key` with *different* steps — is exempt and both
  variants are kept (the disagreement is still reported); same-key/same-steps copies (chunks)
  do collapse. The number dropped is the additive `collapsed_variants` field; when > 0 the
  `note` gains `; N near-duplicate variant(s) collapsed to the best-ranked member`. Conflicts
  are computed on the returned records.
With shared playbooks on (§ 3.7), the call reads **both** scopes — the personal memory
dataset and the playbook dataset — and annotates every record with `scope`
(`personal` | `shared`) and `dataset`. Identical procedures across scopes are deduped
preferring the shared copy; distinct variants (same task signature, different steps) stay
and are reported as a conflict. The response keeps `dataset` (personal store or null) and
adds `playbook_dataset` (effective shared store or null) and `scopes`
(`[{"scope","dataset"}, …]`). A caller with only a shared dataset (no ★) still gets shared
recall; a caller with neither gets the existing "No memory dataset specified" error.

**Ranking is relevance-weighted evidence.** Each record gets:

- `evidence`: `proven` when `success_count > 0`; `failed` when `success_count == 0` and
  `fail_count > 0` (`0 ok / M failed`); `unproven` when both are 0.
- `confidence`: the Wilson score lower bound (z = 1.96) over `success_count`/`fail_count` —
  0.0 for `0/0` and for zero successes; roughly 0.21 for `1/0`, 0.52 for `9/2`, 0.91 for
  `60/1`, 0.98 for `200/0`. A single success is weak evidence; a 200/0 record does not
  saturate at 1.0.
- `score`: the smoothed success rate `(success + 1) / (success + fail + 2)` (kept for
  `minSuccessRate` and callers that read it; not the sort key).
- `utility = relevance × (0.6 + 0.4 × confidence)` (7.2.0; was `0.5 + 0.5`). Evidence is
  weighted 0.4 so one lucky success cannot outweigh a clearly more relevant untried
  procedure: at equal relevance a `1/0` record gets a **1.138×** boost over an unproven one
  (0.6 + 0.4 × 0.207 = 0.683 vs 0.600; previously 1.206×). Live calibration: a 0.67 `1/0`
  (utility 0.457) now loses to a 0.80 unproven (0.480), where under 0.5 + 0.5 it won
  (brand-surface .659/1-0 vs canon-dsh .766/0-0).

Records sort by `(-utility, failed_last, -confidence, -relevance, -recency, memory_id)`:
higher relevance can lift an untried procedure above an irrelevant proven one; at equal
relevance `proven` > `unproven` > `failed`; `failed` records sort after `unproven` at equal
confidence and are never labelled "proven". Recency breaks remaining ties. A playbook that is
recalled but never scored stays `unproven` (confidence 0.0) and keeps only its relevance; the
counter is what separates a procedure that has worked from one that has not.

`record_playbook_outcome(memory_id, "success" | "fail", note="")` is the write half of the
loop: it increments the counter, stamps `last_validated`, stores `last_note` (≤ 500
characters) and records `last_scored_by`. It finds `memory_id` in whichever scope owns it
(the shared playbook dataset first, then personal memory), and the response adds `scope` and
`dataset` for the owner.

**The gateway scores what it injected.** At relay turn completion the gateway calls
`record_playbook_outcome` for every id that rendered into the turn's `## Recalled playbooks`
block (up to 3, deduped per thread for 1 h, approximate across replicas; fail-open), deriving
the outcome from the deterministic `agent_eval` verdict — never from the model grading itself.
Any of `tool_error`, `not_granted`, `loop`, `step_budget` → `fail`; `clean` → `success` **only
when the clean verdict reports at least one gateway tool call** (`tool_calls ≥ 1`); a clean
final-answer-only turn (`tool_calls == 0`, the usual DSH terminal request) is **skipped**, as
is any turn with no usable verdict. Knob:
`PCAI_LLM_PLAYBOOK_SCORE_REQUIRE_TOOL_EVIDENCE` (default **true**; `false` restores the old
`clean → success` rule). So a playbook in the injected block of a gateway-tool turn is scored
automatically — **do not call `record_playbook_outcome` for it** (it would double-count). You
may score **once** an applied playbook the gateway did not score (one you recalled on demand,
or applied in a turn with no gateway tool evidence).

Who may score: the **deployment default** playbook dataset is scoreable by any caller who
can **read** it (the narrow read-to-score allowance); a custom playbook dataset requires
normal write access on it. Who may emit or supersede: only a caller with normal **write**
access on the target dataset — the allowance covers `record_playbook_outcome` on an
existing record, never emitting a new playbook or superseding one (a read-only caller's
`add_memory(kind="playbook")` aimed at the default is refused, not silently redirected to
personal). Deletion always requires write/admin. Counter updates hold both the in-process
`_playbook_outcome_lock` and a cross-process `fcntl` lock on a lock file under the dataset
directory, so concurrent scoring from multiple replicas does not lose increments.

**Disagreement is a state to report, not an error to resolve.** Two playbooks for the same
task signature with opposite steps are both returned, with their labels, counts and
relevance, and the conflict is stated. Do not collapse them with a summarizer.

Two limits worth knowing: recall scans each scope in 500-row pages until the scope is
exhausted or `RAG_PLAYBOOK_SCAN_MAX` rows (default **2000**) have been read — the old
newest-500 cliff is gone; semantic candidates add at most `RAG_PLAYBOOK_SEMANTIC_K` (default
30) per scope. Conflicts are detected among the records the call returns — with `k=1` a
disagreement is not surfaced, so ask for the default 3. The relevance floors and window knobs
(`RAG_PLAYBOOK_LEX_FLOOR` 0.34, `RAG_PLAYBOOK_SEM_FLOOR` 0.55, `RAG_PLAYBOOK_SEMANTIC_K` 30,
`RAG_PLAYBOOK_SCAN_MAX` 2000, `RAG_PLAYBOOK_NEARDUP_JACCARD` 0.30) are read per call and
env-tunable; the default floors are
**not yet calibrated against the G2 deployment embedder**, and the semantic lane is best-effort/
fail-soft (no embedder or vector store -> lexical-only; `RAG_PLAYBOOK_SEMANTIC=0` disables it),
so tune them after a live probe.

### 3.5 Consolidation (the lifecycle pass)

`consolidate_memories(dry_run=True, limit=500)` plans — and only on request applies — three
things:

- **Importance**: `kind_weight × (1 + log1p(access_count)) × freshness`, where
  `freshness = 0.75 + 0.25 × 2^(-age/half_life)` (bounded so freshness can order two
  otherwise-equal records but never outweigh decay). Kind weights: playbook 1.0, decision
  0.85, preference 0.75, project-summary 0.6, note 0.5, session_history 0.35.
- **Decay**: `importance × exp(-ln2 × age_days / half_life)`, half-life **30 days**.
- **Archive set**: a record becomes `action: "archive"` only when its decayed score is
  below the floor (**0.15**) **and** it carries a **present access counter that reads zero**
  **and** its kind is not protected. All three, because any one alone archives something
  valuable — and a missing counter is treated as UNKNOWN, never as zero (an uncounted record
  is report-only with `archive_blocked: "no-access-counter"`). `playbook` is a protected kind
  and is never auto-archived. **In practice the archive half is report-only today:** access
  counters (`access_count` / `hits` / `recall_count`) are server-owned fields stripped from
  client metadata, and **no server path currently increments them** — so `plan_consolidation`
  reports `stats.archive_report_only: true` and counts would-be archives in
  `stats.archive_suppressed_no_counter`, and `apply_plan(dry_run=False)` archives nothing
  (`skipped_no_access_counter` lists the blocked ids) until a recall/write path stamps an
  explicit counter. An undated record is scored at age 0 and is never archived on a guess.
- **Contradictions**: near-duplicate pairs (cosine ≥ **0.92**) whose advice markers point in
  opposite directions. Always report-only (up to 200 pairs): a wrong automatic merge is
  unrecoverable.

Dry run writes nothing. Applying archives the eligible archive set (currently empty — see
above) and writes decay scores back as a payload patch, so the next pass is explainable.
Check `stats.archive_report_only` before expecting deletions. There is deliberately **no
scheduled consolidation job** — it is an operator action. If you add a cron entry, set
`concurrencyPolicy: Forbid` so passes never overlap.

### 3.5.1 Memory synthesis — the LLM rewrite pass (REST + UI)

The lifecycle pass above never *merges* records. The second half is
`memory_synthesis.py` + `memory_synthesis_runner.py`: an on-demand, LLM-backed
synthesis that rewrites clusters of memories into fewer curated cards. It is
**REST-only** (no MCP tool) and writes nothing until an admin applies a
completed plan.

- **Plan (pure).** `plan_synthesis` groups indexed memories by their
  `[MEMORY INDEX | project: …]` header (never by full text), splits large projects
  into parts bounded by `max_cluster_chars`, and skips projects below
  `min_cluster_size`. `playbook` records are protected and excluded from every
  cluster.
- **Rewrite (runner).** For each cluster the runner renders the prompt and calls
  the chat model (per-cluster calls bounded by `cluster_timeout_s`), then builds
  merged cards. A failed or unparseable cluster contributes nothing — the pass
  degrades to "fewer merges", never "lost memories".
- **Apply invariant.** A record is deleted ONLY if some new card names it in
  `metadata.merged_from_ids`; `playbook` records are never deleted; protections
  are re-read from the live store at apply time. A generated procedure is born
  `playbook-candidate` with 0/0 counters and `outcome_source: "inferred"`.
- **Surface.** Homepage **Consolidate** card (summary → Plan → poll → preview →
  admin Apply), Admin **Consolidation model** card (override URL/model/key/Test),
  and 11 REST routes — see [API.md](API.md) § 8. Gates:
  `RAG_MEMORY_CONSOLIDATION_ALLOWED` (default **off** for non-admin identities; a
  per-user `allow_consolidation` overlay override wins in either direction) and
  `RAG_MEMORY_CONSOLIDATION_COOLDOWN_SECONDS` (default `86400`). The whoami
  `flags` and `/api/memory/summary` report `may_consolidate` and the cooldown.
- **Model override.** A deployment-level URL/model/key override
  (`{DATA_PATH}/access/memory-consolidator.json`, 0600, write-only key; unset =
  the RAG system's configured LLM), managed from the Admin card or
  `/api/admin/memory/consolidator*`.
- **Report-only archive stays separate.** Do not confuse synthesis' merged-card
  deletions (governed by `merged_from_ids` + admin apply) with the lifecycle
  pass' archive set (report-only until access counters exist).

### 3.6 What is deliberately absent

- No auto-merge of contradictory playbooks (§ 3.5).
- No training-loop consumption of the inferred labels; they are inferred, not verified.
- No automatic curation or eviction of the shared playbook store (§ 3.8); curation is an
  operator action, not a job.
- Yield is low: most sessions are not procedures, so expect the store to grow slowly and
  judge the feature by whether the playbooks it produces get recalled and scored.
- The gateway half is in the PCAI_LLM tree (gateway 4.9.3 working tree as of 2026-12-18;
  prompt version `dsh-2026-12-17`, bumped 2026-12-17 from `dsh-2026-11-10`). Emission carries
  a **quality floor**: the prompt asks for a reusable task class (no personal/host/session
  identifiers, no secrets) and the gateway's deterministic `playbook_quality_errors` gate
  drops weak/placeholder/one-off/credential-bearing procedures before `add_memory` — a
  dropped playbook leaves the summary untouched and is not a write failure. Calibration over
  the 348 team-memory playbooks that seeded the store: **339 pass**; the 9 failures are
  personal home paths (`/home/<user>/…`), which shared-store curation rewrites as
  repo-relative paths or `~`. This repo keeps `integrations/pcai_llm_playbook/` — the pure
  contract module, an idempotent patcher for older gateway checkouts, and its tests. The
  overlay copy is byte-identical to the gateway's `src/pcai_llm/core/playbook.py` (resynced
  2026-12-18 after the relevance/evidence changes; keep the two byte-identical on every
  change). The patcher's embedded `_overlay_emit_playbook` block was also resynced on
  2026-12-18 (it now includes the project extraction), so
  `apply_playbook_patch.py --check --root <gateway>` on the current tree reports
  `already applied - nothing to do (1 informational skip)` and exits 0. `--apply` remains
  the upgrade path for older checkouts (stock `dsh-2026-10-09` / overlay `dsh-2026-11-10`
  → prompt `dsh-2026-12-17`), and a pre-project sentinel block is refreshed to the current
  one; run it only against a writable copy, as the patcher's own docs say.

### 3.7 Shared playbooks (team-wide procedural memory)

Personal playbooks live in the caller's memory dataset; a team can additionally share one
**playbook dataset** — a second, optional per-identity binding resolved server-side like the
★. It is where **new** playbooks are written and from which **shared** playbooks are
recalled. Facts, preferences, summaries and transcripts never move: only
`kind: "playbook"` records are routed by the playbook binding. Binding your own memory
dataset is the way to opt out of sharing; there is no separate per-identity off switch.

**Configuration (all three charts).**

| Values key | Env | Default | Effect |
|---|---|---|---|
| `security.playbooksEnabled` | `RAG_PLAYBOOKS_ENABLED` | `true` (chart and code) | Shared-playbooks feature flag. Rendered unconditionally as `"true"`/`"false"` (an opt-out must render `"false"`, so the template never uses Helm's `default true`). Read per call; only an explicit `0`/`false`/`no`/`off` disables it. When off, no shared playbook store exists: playbook writes fall back to the personal memory dataset and recall reads personal only. |
| `security.playbookDefault` | `RAG_PLAYBOOK_DEFAULT` | `''` (none) | Deployment-wide default playbook dataset; rendered only when non-empty. G2 live values set `team-playbooks`. Callers with no personal binding use it when they can read it. |

Both envs are read **per call** (a values change still needs the ConfigMap rollout that
applies the new env). `RAG_PLAYBOOK_PASSWORD` (optional, via `extraEnv`) supplies a password
for a password-protected default playbook dataset; a per-identity saved selection password
also works.

**How the playbook dataset resolves** (first hit wins, fail-soft):

1. the caller's **explicit playbook binding** when the dataset is still accessible — an ACL
   shrink, removed selection or deleted dataset falls through rather than erroring;
2. the **deployment default** (`RAG_PLAYBOOK_DEFAULT`), when the caller can read it;
3. otherwise **no shared dataset**: playbook writes stay in the personal memory dataset
   (legacy behaviour) and recall reads personal playbooks only.

Admins, identity-less single-user deployments and the store-off path have no per-identity
binding and follow the deployment default. An explicit `dataset_name` argument is honoured
only when nothing resolved; one that disagrees with a resolved playbook dataset is refused
(the same prompt-injection guard as the memory chain, § 2.3). Password order for playbooks:
explicit `password` argument → `X-Dataset-Password` header → the saved selection password for
the playbook dataset → `RAG_PLAYBOOK_PASSWORD` (env) → `RAG_MEMORY_PASSWORD` (env, the legacy
single-user fallback).

**Binding it.**

- **`/access` page (📘)** — mirrors the ★. `POST /api/access/playbook-dataset {"dataset": name}`
  binds; omitting `dataset` (or sending `{}` / `""` / `null`) clears the explicit binding so
  the caller follows the deployment default again. When shared playbooks are enabled the
  status line names the effective dataset / deployment default; the per-row control shows
  **📘** when bound and **▷** when unbound, and clicking the bound row or **Use deployment
  default** clears it. With the access store off the status line stays (read-only note) and
  the per-row control is hidden; with the feature off both are hidden. A binding to a dataset
  that has become inaccessible stays stored while the effective dataset fail-softs to the
  default (the page says so). `GET /api/access/selections`
  exposes `playbooks_enabled`, `playbook_default`, `playbook_dataset` (the stored binding)
  and `playbook_effective` (what the MCP tools actually resolve) — see [API.md](API.md) § 1.
- **MCP** — `set_playbook_dataset(dataset_name=None)`: per-user keys only, mirrors
  `set_memory_dataset`; omitting the argument clears. Setting a name requires it to be
  accessible and writable, **except** the deployment default, which any caller who can read
  it may bind. Clearing carries no accessibility requirement and returns the caller to the
  deployment default (binding and clearing are refused while the feature is off).
- **Opting out of sharing** — bind your own memory dataset (click the per-row playbook
  control on that row — it shows 📘 once bound — or call
  `set_playbook_dataset("<your memory dataset>")`). Playbooks then stay personal.

**Routing and semantics.**

- **Writes (`add_memory`).** `kind` is determined first. A `metadata.kind == "playbook"`
  record goes to the resolved playbook dataset when the caller passes the write gate; every
  other kind goes to the personal memory dataset. No playbook dataset resolving ⇒ the
  playbook write falls back to the personal memory dataset. The response's `dataset` names
  the target; playbook payload metadata carries a server-derived `author_identity` alongside
  the client's provenance. The counter/lifecycle fields (`success_count`, `fail_count`,
  `last_validated`, `last_outcome`, `last_note`, `steps_fingerprint`, `last_scored_by`,
  `author_identity`) are server-owned: `add_memory` strips them from client metadata, so a
  caller cannot mint a "proven" playbook or forge an author/scorer.
- **Recall (`recall_playbooks`).** Reads **both** scopes, paginating each in 500-row pages
  up to `RAG_PLAYBOOK_SCAN_MAX` (default 2000) rows. Each record is annotated with `scope`
  (`personal` | `shared`) and `dataset`.
  Identical procedures across scopes are deduped by `(playbook_key or normalized
  task_signature, steps_fingerprint or normalized steps)`, preferring the **shared** copy;
  distinct variants (same key, different steps) are kept and reported as a conflict.
  Hybrid relevance, `matched`/`relevance` fields, evidence-aware ranking, conflict detection
  and the `k` clamp apply over the merged set (§ 3.4). The response keeps `dataset`
  (personal store or null) and adds
  `playbook_dataset` (effective shared store or null), `scopes`
  (`[{"scope","dataset"}, …]`), and per-record `scope`/`dataset`. A caller with only a shared
  dataset (no ★) still gets shared recall. A resolved scope that is missing or locked is
  skipped with a `warnings` entry when the other scope answered; the response's `dataset` /
  `playbook_dataset` name only the scopes actually read. When the playbook dataset and the
  personal memory dataset are the same dataset (an opt-out binding to your own memory
  dataset, or the legacy headerless single-store path) it is read once and labelled `shared`
  only if it is the deployment default — otherwise `personal`.
- **Scoring (`record_playbook_outcome`).** Finds `memory_id` in whichever scope owns it
  (personal and playbook candidates; shared first) and writes the counter there; an id found
  in neither is a `ToolError` naming the searched datasets. The response adds `scope`,
  `dataset` and `last_scored_by` (also stored on the record). Counter updates hold the in-process
  `_playbook_outcome_lock` **and** a cross-process `fcntl` lock on a lock file under the
  dataset directory, so concurrent scoring across replicas does not lose increments.
  **Auto-scoring (gateway).** The gateway scores the ids it rendered into a turn's
  `## Recalled playbooks` block at turn completion from the deterministic `agent_eval`
  verdict — failure verdicts → `fail`; `clean` → `success` only when the clean verdict reports
  at least one gateway tool call; a clean final-answer-only turn is skipped; no usable verdict
  → skipped (§ 3.4). Do not also score those ids manually; score once yourself only a playbook
  you applied that the gateway did not score.
- **Scoring permission (the narrow allowance).** Writing a counter to an **existing**
  playbook in the **deployment default** playbook dataset is allowed to any caller who can
  **read** it — the narrow read-to-score allowance. **Emitting or superseding** a playbook is
  not covered: it requires normal write access on the target dataset (a reader cannot seed
  or overwrite the shared store), and a **custom** playbook dataset (an explicit binding to
  anything other than the default) needs the normal write gate even to score. The allowance
  does **not** extend to deletion: deleting a shared playbook requires rw/admin on the owning
  scope.
- **Listing.** `list_memories(..., scope="playbooks")` lists the resolved playbook dataset
  (playbooks only, never `session_history`); the default `scope="memory"` is unchanged.
- **Deletion (`delete_memory`).** Locates each id in the personal memory dataset and the
  playbook dataset (shared first), then requires the normal write gate on the owning scope;
  the personal path is unchanged.
- **Personal-only tools.** `forget_session` and `consolidate_memories` never touch the shared
  playbook store; consolidation's archive pass stays personal-memory only (`playbook` is a
  protected kind there too). `memory_status()` reports `playbooks_enabled` and the effective
  `playbook_dataset` alongside the existing memory fields.

**Seeding, scope and limitations.**

- **G2 default: `team-playbooks`.** `security.playbookDefault: 'team-playbooks'` in
  `helm-scale-large/local/values.g2.yaml`. The store is **live** (2026-12-17): **130 curated
  playbooks** imported from **348 team-memory playbooks across 5 contributors** (218 dropped
  or merged), public, counters preserved, seed provenance in the dataset meta (`seed`:
  `playbooks.seed.jsonl`, sha256 `010726ce…`). It was imported via
  `POST /api/admin/datasets/import` (text-replay mode, not the per-document endpoint) — a
  copy; nothing is deleted from personal stores. By 2026-12-18 the live store held **170 docs**
  (130 seed + 40 post-seed; 24 of the 40 are one cluster-info/pod-log security-review family
  from 22 sessions, all 0/0 — see § 3.8 for the curation plan).
  The default dataset **must exist and be readable** by callers. When it is missing or not
  readable/accessible to the caller, resolution fails soft to personal-only: writes stay
  personal and recall returns personal playbooks (a resolved-but-missing/locked scope is
  skipped with a `warnings` entry when the other scope answered), so a missing team store
  never blocks an agent. The narrow exception is an accessible but password-locked default
  with no password available (no `RAG_PLAYBOOK_PASSWORD`, no saved selection): a playbook
  `add_memory` errors at unlock, while recall skips a locked shared scope with a warning when
  another scope resolves (it errors only when the locked shared scope is the sole resolved
  scope) — keep the team store passwordless or supply its password.
  `GET /api/access/selections` and `memory_status` show the resolved state.
- **What to seed.** Reusable, concrete procedures (cluster/PCAI/RAG/gateway/AEGIS/SQL/docs
  workflows); drop personal, session-specific, trivial, vague, stale, secret-bearing or
  duplicate records; merge near-duplicates into the best canonical record (recompute
  `playbook_key`/`steps_fingerprint` when signature/steps change).
- **Read cost and bounds.** Recall scans each scope in 500-row pages up to
  `RAG_PLAYBOOK_SCAN_MAX` (default 2000) rows and adds up to `RAG_PLAYBOOK_SEMANTIC_K`
  (default 30) semantic neighbours per scope; ranking is relevance-weighted (§ 3.4), so a
  large shared store no longer pushes personal playbooks down by sheer count — but it still
  dilutes relevance and answer quality, so keep the store compact via curation (§ 3.8).
  Conflicts are detected among the records the call returns (`k=1` hides a disagreement).
- **Supersession and concurrency in a shared store.** § 3.3 still holds in the team store
  (same `playbook_key` + `steps_fingerprint` supersedes and inherits counters; `max()`
  merging; snapshot/journal restore on failure). Counter updates are serialized across
  processes (above); supersession itself is not — two replicas superseding the same
  procedure at the same instant are last-writer-wins, and a supersession left mid-flight by
  a crash leaves a journal under the dataset directory that the next playbook write sweeps
  and replays. Inherited counters are marked (`evidence_inherited` /
  `inherited_text_changed`) and surfaced by `format_recall` and the gateway block's
  `[inherited evidence]` / `[inherited evidence; text changed]` TASK marker, so evidence
  carried onto rewritten prose is visible as inherited rather than the rewritten procedure's
  own.
- **Scope of sharing.** `/access` bindings, saved passwords and the personal ★ stay
  per-identity; only `kind: "playbook"` records in a shared dataset (and the counters on
  them) are team-wide. The shared store is a normal RAG dataset: its ACLs/selection govern
  who can read and write it.
- **Feature off / migration.** Turning `playbooksEnabled` off returns playbook writes and
  recall to the personal memory dataset; records already in the team store stay there
  (unread by recall while off). Historical personal playbooks are not migrated
  automatically — moving them to the team store is a curation decision (re-seed).

### 3.8 Curation and reset of the shared playbook store

The shared store has **no automatic curation**: `consolidate_memories` is personal-memory
only, `playbook` is a protected kind, and nothing archives or expires a shared record. A
store that only grows dilutes relevance and answer quality, so curation is an explicit
operator action with a reviewed plan and an archive.

**What stays.** Reusable, concrete, team-applicable procedures. Drop (with a recorded
reason): personal-only or machine-specific records; one-off incidents or research passes;
trivial/vague/placeholder steps; stale or superseded procedures; duplicates and
near-duplicates (merge into one canonical record; recompute `playbook_key` and
`steps_fingerprint` when signature or steps change); abandoned/failed procedures —
`evidence: "failed"` (`0 ok / M failed`) is a negative signal, so drop unless the procedure
is clearly reusable and the abandonment was environmental; and anything credential-bearing
or sensitive. `unproven` records are not automatically junk: keep a concrete, reusable,
unproven-but-unique procedure — it simply has no evidence yet. Prefer keeping the richer
record and merging unique concrete steps/failure modes into it. The emission quality floor
(§ 3.6) gates new writes but cannot judge team value, so periodic review is still required.

**Procedure (operator/admin only — never an agent-session bulk action).**

1. **Back up first.** `GET /api/datasets/team-playbooks/export` → `.tar.gz` (`meta.json` +
   `documents.jsonl` + `files/`); record its checksum and keep the archive. The export
   carries no vectors, so it is a payload archive — enough to rebuild, not a byte-identical
   snapshot.
2. **Audit every live record** (counts, shape, quality-floor violations, near-duplicate
   clusters, `evidence` labels, `project`, sensitive content) and classify each: keep /
   merge into canonical / drop / edit, with a reason.
3. **Review the plan independently** before applying; keep record IDs for kept records (no
   overwrite-all), build merged canonicals explicitly, and keep an archive of every removed
   or replaced row outside the shared store.
4. **Apply by ID** as a caller allowed to write the shared dataset: `DELETE
   /api/datasets/team-playbooks/documents/{id}` for drops; `POST
   /api/datasets/team-playbooks/documents` (or `add_memory`) for merged canonicals. The
   team store is public; a protected store needs its password (or a write grant), and
   emitting, superseding and deleting need rw/admin on the owning dataset — the narrow
   read-to-score allowance never covers them.
5. **Verify** counts, a handful of probe recalls (`matched`, labels, no duplicates) and
   `get_dataset_info`; keep the backup until the result is accepted.

**Reset / restore.** `POST /api/admin/datasets/import` restores a backup (multipart `file`
or JSON `{"s3_uri": …, "new_name": …, "overwrite": true, "password": …}`). An overwrite
of an existing protected dataset is password-gated; a restore **re-embeds** (the export
carries no vectors) and a restored dataset is unprotected unless `password` is supplied. Use
it to roll back a bad curation or rebuild the store on a different embedder — a restore is a
rebuild, not a byte-identical rollback. (`POST /api/admin/datasets/{name}/recreate` rebuilds
a collection from its on-disk files: an embedder swap, not a curation tool.)

**Counter reset.** Counters are server-owned and monotonic: `record_playbook_outcome` only
increments, `add_memory` strips `success_count`/`fail_count` (a caller cannot set or reset
them), and there is no REST PATCH for a memory payload. Resetting a record's evidence
therefore means deleting and re-adding it (a new `memory_id`, 0/0 counters, the old ID's
provenance lost) or patching the store out of band; both are curation decisions that need
the backup above and an archive of the original row. The 2026-12-18 curation plan **keeps
existing counters** and archives originals; a deferred reset (e.g. for counters that predate
a corrected procedure) is a separate, explicit decision.

**2026-12-18 curation wave (draft, not applied).** The team store held **170 docs**
(130 seed + 40 post-seed; 10 added 2026-12-17, 30 on 2026-12-18; 24 of the 40 are the
cluster-info/pod-log security-review family from 22 sessions, all 0/0). The audit found the
130 seed clean; the draft plan keeps 136, merges 24 into 2 new canonicals and drops 10
(delete 34, add 2, final 138), keeping kept IDs/counters untouched. The backup
(`team-playbooks-export-20261218T191155Z.tar.gz`, sha256 `2d426184…`, also copied to S3)
and an archive of every removed row are kept; the plan is a draft for independent review —
**no live change has been applied** as of 2026-12-18T19:25Z.

**Personal playbooks.** They live in each caller's memory dataset and are outside the team
store; the shared copy is independent. A 2026-12-18 cleanup audit found 143 personal
playbook docs in `andrew-bydlon-memory` (110 covered by the team seed — 71 canonical + 39
merged; 33 not — 25 curator drops, 7 review drops, 1 post-seed new). The personal store was
subsequently cleaned: `andrew-bydlon-memory` held 477 docs and 0 playbooks at
2026-12-18T19:25Z, with the 143 removed rows archived; the team store was not touched.
Deletions are by explicit ID (`delete_memory`) and the export is the only recovery.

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
  [`harness_mods/opencode.jsonc`](../harness_mods/opencode.jsonc). Set
  `MM_RAG_BEARER_TOKEN` before launching. The legacy two-connection pattern
  (`rag-memory` + `rag-knowledge` with `X-Memory-Dataset`/`X-Dataset-Password`) still
  works, but on a key-unconfigured deployment the anonymous identity holds only the
  `MEMORY_DATASET` grant, so a header naming any other dataset is refused — set
  `MEMORY_DATASET` and omit the header. See [MCP.md](MCP.md) § 3.2.
- **Session logger plugin (optional).** Writes a structured `session_history` (prompts,
  responses, tool calls, file changes) about 45 s after a session goes quiet, and flushes on
  exit. Template:
  [`harness_mods/opencode-memory/plugins/session-memory-logger.ts`](../harness_mods/opencode-memory/plugins/session-memory-logger.ts);
  it is a no-op until `RAG_MEMORY_DATASET` is exported, and it authenticates with the same
  bearer (`RAG_MEMORY_BEARER_TOKEN` overrides it). `memory-provenance.ts` attaches git and
  session provenance to every `add_memory`; `session-id.ts` gives the model a
  `session-id` tool. Install:

      mkdir -p ~/.config/opencode/plugins ~/.config/opencode/tools
      cp harness_mods/opencode-memory/plugins/*.ts ~/.config/opencode/plugins/
      cp harness_mods/opencode-memory/tools/*.ts  ~/.config/opencode/tools/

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
  `harness_mods/dsh-memory/plugins/session-memory-logger.ts` mirrors the opencode
  plugin — it reconstructs the session surface and writes `kind: session_history` after the
  session goes quiet. It is a host-plane plugin (it needs Node globals, which the dynamic
  sandbox blocks) and reads `RAG_MEMORY_DATASET`/`RAG_MEMORY_PASSWORD` from the DSH process
  env. Install and runtime notes:
  [`harness_mods/dsh-memory/README.md`](../harness_mods/dsh-memory/README.md).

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

Shared playbooks live in the team store and follow the same write gate as any other
`add_memory` content there; `forget_session` and `consolidate_memories` never touch them. To
correct a shared playbook, write the corrected procedure (same task signature + different
steps creates a variant that recall reports against the old one; the same procedure
supersedes in place and inherits the counters) and score it. Deleting a shared playbook needs
rw/admin on the team dataset — the narrow read-to-score allowance does not cover emitting, superseding or deletion.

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
| Playbook written to my personal dataset, not the team store | feature off, `RAG_PLAYBOOK_DEFAULT` unset, or the default dataset is missing/unreadable to your key | `memory_status` → `playbooks_enabled` / `playbook_dataset`; ensure the default exists, is public or granted, and `security.playbookDefault` is set (§ 3.7) |
| `recall_playbooks` returns only personal playbooks | same fail-soft causes, or a stored binding that is no longer accessible | check `playbook_dataset` / `playbook_effective` on `/access` or `GET /api/access/selections`; re-select the team dataset |
| `record_playbook_outcome` refused *"read-only for this key"* | the owning playbook dataset is a custom (non-default) store you can read but not write | score against the deployment playbook default, or get an rw grant on that dataset |
| `set_playbook_dataset` refused *"Shared playbooks are not enabled"* | `RAG_PLAYBOOKS_ENABLED` is off | set `security.playbooksEnabled: true` and roll out the ConfigMap change |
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
| `src/multimodal_rag/mcp_server.py` | memory tools, playbook routing/merge, `_MemoryHeaderMiddleware`, dataset/password resolution |
| `src/multimodal_rag/utils/access_store.py` | per-identity ★ and playbook bindings, selections, saved passwords, `RAG_PLAYBOOKS_ENABLED` / `RAG_PLAYBOOK_DEFAULT` |
| `src/multimodal_rag/dataset_manager.py` | memory write, supersede, playbook supersession, chunking |
| `src/multimodal_rag/playbook.py` | store-side playbook contract: key, fingerprint, ranking, conflicts, formatting |
| `src/multimodal_rag/memory_consolidation.py` | importance/decay planner and the archive/contradiction pass (report-only archive until access counters exist) |
| `src/multimodal_rag/memory_synthesis.py` | pure LLM-synthesis half: index, cluster plan, prompts, merged-card construction, apply invariants (§ 3.5.1) |
| `src/multimodal_rag/memory_synthesis_runner.py` | drives a synthesis pass end to end against the chat model (per-cluster calls, timeout, failure policy); writes nothing itself |
| `src/multimodal_rag/utils/memory_consolidator_config.py` | deployment-level consolidator model override (URL/model/write-only API key at `{DATA_PATH}/access/memory-consolidator.json`) |
| `src/multimodal_rag/api_server.py` | `/api/access/*` (self-mint, ★, playbook binding, selections), dataset create/select, short-term memory, `/api/memory/summary`, `/api/memory/consolidation/*`, `/api/admin/memory/consolidation/*`, `/api/admin/memory/consolidator*` (§ 3.5.1, [API.md](API.md) § 8) |
| `src/multimodal_rag/templates/access.html` | the `/access` page: dataset selection, unlock, ★ memory binding, 📘 shared-playbook binding, key minting |
| `src/multimodal_rag/templates/index.html` | the homepage memory panel and the one-click create flow, the **Consolidate** card (summary / Plan / preview / admin Apply) and the Admin **Consolidation model** card |
| `src/multimodal_rag/utils/access_store.py` | (also) `RAG_MEMORY_CONSOLIDATION_ALLOWED` / `RAG_MEMORY_CONSOLIDATION_COOLDOWN_SECONDS` gates and the per-user consolidation override |
| `openwebui_extension/filter.py` | OWUI inlet (recall) + outlet (distil/store), per-user HMAC, auto-create |
| `harness_mods/opencode-memory/` | opencode plugin and tool templates |
| `harness_mods/opencode.jsonc` | opencode MCP config template |
| `harness_mods/dsh-memory/` | DSH host-plugin template |
| `documentation/AGENTS.md` | the recall/write policy an agent should follow |
| `integrations/pcai_llm_playbook/` | the gateway-side playbook contract, patcher and tests |
| `scripts/dedupe-memories.py` | curation pass: same-session and cross-session duplicate detection (dry-run by default) |
| `scripts/migrate-my-memory.py` | export → re-import a memory dataset to rebuild the hybrid dense + BM25 schema |
| `src/multimodal_rag/backup_manifest.py` + `scripts/dedupe_backups.py` | backup de-duplication: canonical content hash v1, per-dataset `.backup-manifest.json`, retention newest-protection, and the retroactive keep-first clean-up (dry-run by default; `--apply` deletes duplicates and backfills manifests) — [DEPLOYMENT.md](DEPLOYMENT.md) § 3.8 |
| gateway `scripts/check_memory_feed.py` | end-to-end feed check (tag → gates → sweep → moving count) |
| [MCP.md](MCP.md) | the generated tool reference and connection configs |
| [FEATURES.md](FEATURES.md) | design rationale for the mechanisms above |
