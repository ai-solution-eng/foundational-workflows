# Changelog

All notable changes to this project are tracked here. Format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).



## [Unreleased] — 2026-12-22 — 7.3.1 hotfix: Qdrant API key no longer implies TLS; full-scope placeholder secret template

### Fixed

- **Qdrant API key + plaintext transport (live 7.3.0 incident).** `qdrant-client >=1.19` defaults `https=True` whenever an
  `api_key` is passed and `https` is omitted (`self._https = https if https is not None else api_key is not None` in
  `qdrant_client/qdrant_remote.py`). The chart-deployed Qdrant serves plaintext HTTP/gRPC, so enabling `QDRANT_API_KEY`
  made every search / `add_memory` / ingest call fail with `Tls handshake failed … WRONG_VERSION_NUMBER` while
  `/healthz` and `/readyz` stayed green. `rag_system._qdrant_https()` now pins `https=False` explicitly; a TLS-fronted
  Qdrant opts in with the new `QDRANT_HTTPS=true` env. (`src/multimodal_rag/rag_system.py`, `tests/test_qdrant_client_tls.py`.)

### Added

- **Full-scope placeholder secret template** — `secrets.template.yaml` in all three chart `values-examples/` folders
  (identical, placeholder-only): the four operator-owned Secrets (`rag-model-keys`, `rag-platform-keys`,
  `mcp-fleet-apikeys`, `rag-dataset-passwords`) with every key — model API keys + optional `MODEL_*_URL` overrides,
  S3, `REDIS_PASSWORD`, the internal service-auth keys `QDRANT_API_KEY` + `EMBED_BATCHER_TOKEN` — plus commented
  optional OIDC-client-secret and STM-name-salt Secrets. The G2 companion `helm-scale-large/values-examples/secrets.g2.yaml`
  updated to the same full scope. Every key carries an inline **fill hint** (`openssl rand -hex 16` for
  `RAG_API_KEY` / MCP `api-keys`; `-hex 32` for `MEDIA_TOKEN_SECRET`, `QDRANT_API_KEY`, `EMBED_BATCHER_TOKEN`,
  `REDIS_PASSWORD`, `RAG_STM_NAME_SALT`; copy-from the serving deployment / object store / OIDC client / dataset
  for the rest) plus a HOW-TO-FILL summary in the header. Documented in the values-examples READMEs, `README.md`, `DEPLOYMENT.md` §2.1/§3.10,
  `CONFIGURATION.md`, `helm/local/README.md` and `helm/ROTATION.md`; guarded by `tests/test_secret_template.py`.
- **`QDRANT_HTTPS`** env (default `false`): opt a TLS-fronted Qdrant into HTTPS REST / TLS gRPC.

### Changed

- **User-secret mode + internal auth keys** documented: with `modelSecrets.existingSecret` set the chart never generates
  `QDRANT_API_KEY` / `EMBED_BATCHER_TOKEN` (nor `REDIS_PASSWORD`); fill them in the user Secret (from the template) or
  pin the values seeds, or Qdrant / the embed-batcher run open. Qdrant and Redis read their env at process start, so roll
  `statefulset/<release>-qdrant` (+ redeploy the batcher) after changing those keys — the app's `CONFIG_DIR` watcher
  alone is not enough for them.
- **Troubleshooting**: added rows for the Qdrant TLS-handshake failure and for "Qdrant/embed-batcher open after switching to
  user-secret mode"; the canonical template pointer moved from the gitignored `helm/local/secrets.template.yaml` to
  `helm*/values-examples/secrets.template.yaml`.


## [Unreleased] — 2026-12-18 — Playbook ranking, same-session supersession, near-duplicate recall collapse (7.2.0 follow-up)

### Changed

- **Playbook utility weights evidence less against relevance** (`src/multimodal_rag/playbook.py`):
  `utility = relevance × (0.6 + 0.4 × confidence)` (was `0.5 + 0.5`). Equal-relevance ordering is
  unchanged (proven > unproven > failed); the 1/0 boost over an unproven record falls from 1.206×
  to 1.138×, so a strongly relevant untried playbook (0.80 → utility 0.480) now outranks a
  moderately relevant 1/0 record (0.67 → 0.457; live brand-surface .659/1-0 vs canon-dsh
  .766/0-0). `score` (smoothed rate) and Wilson `confidence` are unchanged; tests updated.

### Added

- **Same-session gateway supersession** (`src/multimodal_rag/mcp_server.py`, `add_memory`): a
  gateway-produced playbook (`metadata.source == "gateway:distiller"` or `prompt_version`
  starting `dsh-`) carrying a real session id (`session_id`, falling back to `evidence_thread`;
  `-`/absent opts out) now supersedes the existing gateway playbooks of that session in the
  target dataset — even when the signature and/or steps were reworded — instead of leaving two
  near-duplicate records from one session (live: d676b6a3 duplicated f6bc87cb; 94384ae2
  duplicated 8067493c). Counters merge with `max()`; `evidence_inherited` is stamped when a
  prior had trials and `inherited_text_changed` when a prior's signature/steps differ. Journal,
  snapshot and compensating-restore discipline match the key+steps rule. Curation/manual
  records are untouched.
- **Near-duplicate recall collapse** (`src/multimodal_rag/playbook.py`, `mcp_server.recall_playbooks`):
  after ranking (matched or fallback path) and before the `k` slice, records are union-find
  clustered by content-token Jaccard on `task_signature` + `applies_when`; clusters at or above
  `RAG_PLAYBOOK_NEARDUP_JACCARD` (default **0.30**; `0` disables) keep only their best-ranked
  member, dropping the others from the response while leaving them stored. Live calibration:
  wave variants score .33–.47 Jaccard vs .21–.28 for the canonical, while the highest distinct
  pair in the 138-store is .23, so .30 targets the wave and pairs at or below .25 are never
  collapsed at the default. A deliberate same-signature conflict (same `playbook_key`, different
  steps) is exempt and both variants stay; same-key/same-steps copies (chunks) collapse. The
  additive `collapsed_variants` response field counts the dropped variants and the `note` gains
  `; N near-duplicate variant(s) collapsed to the best-ranked member`; conflicts are computed on
  the returned records.
- **Tests** — `tests/test_playbook_recall_relevance.py` (7.2.0 live-case ranking + 1.138× boost,
  `content_jaccard`/`collapse_near_duplicates` thresholds and conflict exemption, matched/fallback
  recall collapse, `.25` boundary, `RAG_PLAYBOOK_NEARDUP_JACCARD=0` disable, env knobs) and
  `tests/test_shared_playbooks.py` (same-session supersession with evidence inheritance and
  text-change markers, same-procedure re-emit, manual/curation and `-` session skips,
  `evidence_thread` fallback, `dsh-` prompt_version OR rule).


## [Unreleased] — 2026-12-17 — Backup de-duplication (content hash, manifest, keep-first)

### Added

- **`src/multimodal_rag/backup_manifest.py`** — canonical content hash v1 and the per-dataset backup
  manifest. The digest is the LOGICAL content of an export: `meta.json` and each
  `documents.jsonl` record are JSON-canonicalized (key order, whitespace and document line order
  do not matter), every other regular member is hashed as `(name, size, sha256)`, and the sorted
  list is hashed; gzip headers and tar mtime/uid/gid are ignored. Two weekly exports of unchanged
  data hash identically, and the digest is retroactive (no per-archive sidecar). The manifest
  (`<dataset>/.backup-manifest.json`) records `version`, `hash`, `dataset`, `updated`, `latest`
  and `objects` (key → digest/size); non-`.tar.gz` objects are ignored.
- **Skip-identical backups in all three chart CronJobs** (`templates/backup-cronjob.yaml`). After
  exporting, the job reads `manifest.latest.content_sha256` (one tiny GET; fallback: the newest
  object's `content-sha256` S3 Metadata; neither → baseline) and, on a match, skips the upload
  and logs `[backup] SKIP-IDENTICAL <dataset> ...`, counting the dataset unchanged. On a change
  it uploads with S3 Metadata `content-sha256` and rewrites the manifest. The done line reports
  `exported / unchanged / skipped (protected) / failed`; any failure still exits 1. Retention
  (`retentionDays` > 0) now prunes only `.tar.gz` objects older than the cutoff and never the
  newest `.tar.gz` per dataset and never the manifest — so a long unchanged run cannot age out a
  dataset's only backup — and non-`.tar.gz` objects are never touched.
- **`scripts/dedupe_backups.py`** — retroactive clean-up for archives already in the bucket: lists
  every `.tar.gz`, streams each and computes the same canonical hash, then plans **keep-first**
  deletion of consecutive identical runs (non-adjacent repeats stay; a dataset's only object is
  never deleted; manifests are ensured for every cleanly-processed dataset — written when
  missing or changed — and never deleted; a hashing error or a failed duplicate delete skips
  that dataset's manifest write). **Dry-run by
  default** (per-dataset table on stderr + plan JSON on stdout or `--plan-out FILE`, changes
  nothing); `--apply` deletes the planned duplicates and writes the manifests. Flags: `--bucket`
  (default `rag-mcp-backups`), `--prefix`, `--endpoint-url`, `--insecure-tls`, `--region`,
  `--limit N`, `--access-key` / `--secret-key` (or `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY`;
  never printed). Exit 0 on a clean run, 1 when a list/hash/delete/manifest write failed.
- **Tests** — `tests/full_pipeline/test_backup_dedupe.py` (hash stability across gzip/tar
  metadata and JSON key order/line order, manifest round-trip, skip-identical, retention
  newest-protection, script dry-run/apply against a stub S3) plus the Chart render checks.

### Changed

- **Documentation** — `DEPLOYMENT.md` § 3.8 documents the content-hash dedupe, the manifest,
  retention protection and `scripts/dedupe_backups.py`.

### Notes

- **Live clean-up applied and verified (2026-12-17: 20 datasets, 55 objects / 15,485,179,270 B).**
  `scripts/dedupe_backups.py --apply` re-hashed all 55 archives from the bucket (0 errors; the
  16m20s dry run had reconciled 0-mismatch with the independent `backup-analysis` plan on all
  55 objects and all 20 manifests), deleted the **23 consecutive duplicate archives**, and
  wrote the **20 per-dataset manifests** — **32 kept / 23 deleted / 9,614,050,872 bytes
  (8.95 GiB, 62.1%) reclaimed**. The bucket now holds **52 objects: 32 `.tar.gz` (5,871,128,398
  B) + 20 `.backup-manifest.json`** (no `_seed/` leftovers); nothing else was touched. The three
  `HPE_Aruba_Networking_Central` archives hashed identically (`fb58ee3d…77b4`, docs=6636,
  files=9854; only `documents.jsonl` JSON key order differs — the earlier ~9–46 KB size deltas
  were gzip-header/key-order noise), so `20261129` is kept as `manifest.latest` and the only
  remaining copy; `LLM-papers` and `andrew-personal-dataset` keep `20261129` + `20261206`
  (`manifest.latest` = `20261206`). Keep-first keeps the oldest of an identical run, which for
  an unchanged dataset is its newest (and only) surviving object — retention protects it.

## [Unreleased] — 2026-12-17 — Shared playbooks (team-wide procedural memory)

### Added

- **A second per-identity binding: the playbook dataset.** Long-term memory keeps one personal ★
  dataset, but playbooks can now live in a team-shared store. `add_memory` routes
  `metadata.kind == "playbook"` to the resolved playbook dataset (explicit playbook binding →
  `RAG_PLAYBOOK_DEFAULT` → none, falling back to the personal memory dataset) and every other
  kind through the unchanged personal chain. `recall_playbooks` reads BOTH scopes (up to 500
  points each), annotates every record with `scope` (`personal` | `shared`) and `dataset`,
  dedupes identical procedures across scopes preferring the shared copy, keeps distinct
  variants (conflicts) and ranks/conflict-checks the merged set; the response adds
  `playbook_dataset` and `scopes` (plus `warnings` when a resolved scope is missing/locked and
  the other still answered). Binding your own memory dataset is the opt-out from sharing.
  Fail-soft: a missing or unreadable deployment default leaves playbooks personal.
- **`set_playbook_dataset(dataset_name=None)`** — MCP tool mirroring `set_memory_dataset`: bind
  or clear (no argument) the key's explicit shared-playbook dataset. Per-user keys only;
  setting a name requires accessible + writable EXCEPT the deployment default
  (`RAG_PLAYBOOK_DEFAULT`), bindable by any caller who can read it; clearing returns the caller
  to the deployment default (both are refused while `RAG_PLAYBOOKS_ENABLED` is off). 26 MCP
  tools now (`documentation/MCP.md` § 2 regenerated; the diagram and tool-count test derive the
  number from the server source).
- **Access endpoints for the binding.** `GET /api/access/selections` adds `playbooks_enabled`,
  `playbook_default`, `playbook_dataset` (stored explicit binding) and `playbook_effective`
  (resolved effective dataset, or null) — reported even when the access store is off. New
  `POST /api/access/playbook-dataset {"dataset": name}` binds (omit the field / `{}` / `""` /
  `null` clears) under the same per-user-key guard as the memory binding; `SelectionDenied` →
  409; 200 returns `{status, message, playbook_dataset, playbook_effective}`.
- **`/access` page: 📘 shared-playbook binding.** Mirrors the ★: per-row control (active 📘 /
  inactive ▷), a status line naming the effective dataset / deployment default, and a **Use
  deployment default** button that clears the explicit binding. The control is hidden when the
  feature is off or the access store is off (the status line stays as a read-only note when
  the store is off); state comes only from `/api/access/selections`, never whoami.
- **Chart knobs (all three charts).** `security.playbooksEnabled: true` →
  `RAG_PLAYBOOKS_ENABLED` (rendered unconditionally as `"true"`/`"false"`, so an opt-out is
  explicit and the code default stays on) and `security.playbookDefault: ''` →
  `RAG_PLAYBOOK_DEFAULT` (rendered only when non-empty, like `memoryDefault`). G2 live values
  set `playbookDefault: 'team-playbooks'`; every tracked example values file documents both
  keys at their defaults (hosted-trial examples leave the default empty).
- **Scoring for a team store.** `record_playbook_outcome` finds the `memory_id` in whichever
  scope owns it (shared first) and writes the counter there; the response adds `scope` and
  `dataset`, and the patch records `last_scored_by`. A narrow score/emit allowance lets any
  caller who can READ the deployment default playbook dataset emit/score there (custom
  playbook datasets need normal write access; deletion still needs rw/admin). Counter updates
  hold an in-process lock plus a cross-process `fcntl` lock on a lock file under the dataset
  dir, so multi-replica scoring loses no increments.
- **`list_memories(scope="playbooks")`** lists the resolved playbook dataset (playbooks only,
  no session histories); the default `scope="memory"` is unchanged. `delete_memory` locates
  each id across personal + playbook scopes (shared first) and requires the normal write gate
  on the owner. `memory_status` adds `playbooks_enabled` and the effective `playbook_dataset`.
  `forget_session` and `consolidate_memories` stay personal-memory only.
- **Team store `team-playbooks`** — created public and seeded (2026-12-17) with **130 curated
  playbooks** from 348 team-memory playbooks across 5 contributors (218 dropped or merged;
  outcome success 94 / abandoned 36; seed sha256 `010726ce…`), imported via
  `POST /api/admin/datasets/import` in text-replay mode — not the per-document endpoint — with
  counters preserved and `seed` provenance in the dataset meta; a copy, so personal stores are
  untouched. G2 live values point `security.playbookDefault` at it; a deployment without the
  dataset fails soft to personal-only.

### Changed

- **Playbook write metadata is server-owned end to end.** `add_memory` strips the playbook
  lifecycle/counter fields (`success_count`, `fail_count`, `last_validated`, `last_outcome`,
  `last_note`, `steps_fingerprint`, `last_scored_by`, `author_identity`) from client metadata
  and stamps `author_identity` itself; a caller cannot mint a "proven" playbook or forge its
  author/scorer.
- **Gateway playbook emission quality (upstream PCAI_LLM, prompt `dsh-2026-12-17`).** The
  distiller prompt now asks for a portable, reusable task class (no personal/host/session
  identifiers, no secrets) and a deterministic quality gate (`playbook_quality_errors`) omits
  weak/placeholder/one-off/credential-bearing procedures on the emission path while still
  writing the summary. Calibration over the 348 existing team playbooks: 339 pass; the 9
  failures are personal home paths (`/home/<user>/…`) — shared-seed curation should make paths
  repo-relative or `~`. The `integrations/pcai_llm_playbook/` contract copy was resynced and is
  byte-identical to the gateway's `src/pcai_llm/core/playbook.py`; `apply_playbook_patch.py`
  upgrades both the stock `dsh-2026-10-09` gateway and a previous overlay bump
  (`dsh-2026-11-10`) to `dsh-2026-12-17` (unknown versions report broken, no silent overwrite).
- **Accuracy fixes from the 2026-12-17 factual review.** README's REST route count (was
  "57 routes", a number no counting convention produced) is now the real
  `79 method-routes over 70 paths`, pinned by a source-derived test in
  `tests/test_zone_d_tooling_remediation.py` alongside the 26-tool pin; the D26 note in
  `MCP.md` now carries the shared-playbook exception; and the fail-soft wording is qualified
  everywhere (a missing or not-readable default falls soft to personal; an accessible but
  password-locked default errors on playbook writes and is skipped with a warning on recall
  when another scope resolves).
  `tests/full_pipeline/test_access_store_render.py` now pins the two playbook envs on all
  three charts (`RAG_PLAYBOOKS_ENABLED` always rendered — explicit `"false"` on opt-out;
  `RAG_PLAYBOOK_DEFAULT` only when set).
- **Documentation** — `MEMORY.md` gains § 3.7 (shared playbooks: configuration, resolution,
  scoring permission, seeding and limitations); `MCP.md`, `API.md`, `AGENTS.md`, `FEATURES.md`,
  `DEPLOYMENT.md` § 3.6, `CONFIGURATION.md`, `README.md` and `images/deployment_flow.dot`
  updated for the new binding, endpoints and 26-tool surface.
### Fixed

- **Inherited evidence is visible on recall (review P1-2).** When supersession carries counters
  from a prior record, the store stamps `evidence_inherited` (and `inherited_text_changed` when
  the procedure prose was rewritten); `record_from_payload` now propagates both markers and
  `format_recall` adds `evidence inherited from a superseded record (text changed)` to the
  facts line and the gateway's injected TASK line shows `[inherited evidence]` /
  `[inherited evidence; text changed]` — so "proven" counts transferred onto rewritten prose
  are not read as that procedure's own, closing the audit-trail gap the narrow score/emit
  allowance exposed.

## [Unreleased] — 2026-11-30 — Dataset Restore in the management UI

### Added

- **Restore… on the selected-dataset card** — the missing inverse of the Backup button. It drives
  `POST /api/admin/datasets/import` from the browser and accepts either the export `.tar.gz` or an
  `s3://` URI (the shape the backup CronJob writes), so a scheduled backup can be restored without
  a shell. Two source fields on purpose — the browser upload (capped by `MAX_UPLOAD_BYTES`) and
  the server-side S3 fetch (capped by `MAX_REMOTE_DOWNLOAD_BYTES` = `security.maxDownloadBytes`),
  both 1 GiB by default and both raisable — so the URI field's value is skipping the upload from
  the operator's machine, not a larger allowance. The panel and the 413/400 messages name
  whichever cap fired and how to raise it. A restore also refuses archives that
  unpack past `MAX_IMPORT_EXTRACT_BYTES` (8 GiB) or 20k members. The asymmetry is deliberate to
  document, not to hide: the EXPORT side has no cap, so a dataset larger than these limits backs
  up fine and then cannot be restored until they are raised. Overwrite is OFF by
  default and behind a confirm that says the target is deleted before unpacking (and that a
  protected target needs its own password); the optional password protects the RESTORED dataset,
  which is otherwise unprotected because the export strips the hash. Progress rides the existing
  `upload-status/{job_id}` poll, and the restored dataset is selected when the job completes.
  The button only renders for admin credentials (the route is `/api/admin/*`) and is hidden, not
  left to 403, for everyone else.

### Changed

- **Selected-dataset actions are a two-row fixed-width grid** instead of one ragged run of buttons:
  `Configuration / Backup / Restore / Download Docs` above `Documents / Recreate / Delete`. Backup
  and its inverse Restore are adjacent; a hidden button (Delete for non-owners, Restore for
  non-admins) closes up rather than leaving a hole; `minmax(0, 152px)` columns shrink on narrow
  viewports instead of overflowing. Every button keeps its hover description, and Documents/Delete
  gained one. Note the class is `.dataset-toolbar` — `.dataset-actions` was already the row-level
  action cluster elsewhere in the sheet and would have overridden the grid on source order.
- **`security.maxDownloadBytes` 512 MiB → 1 GiB** (`536870912` → `1073741824`) in all three
  charts, the configmap fallback and the `MAX_REMOTE_DOWNLOAD_BYTES` code default, so the
  server-side restore fetch and the 1 GiB browser-upload cap finally agree. This is the same
  knob that bounds every remote download (batch-URL ingest, media fetches) — the SSRF
  blast-radius guard, now at parity with uploads. Gitignored site overlays
  (`helm*/local/values.<site>.yaml`) still pin the old 512 MiB until bumped per site.

## [Unreleased] — 2026-11-18 — vLLM 0.31 compatibility: per-request mm_processor_kwargs are opt-in

### Fixed

- **Multimodal ingest no longer 400s against a hardened vLLM.** vLLM >= 0.31 rejects any request that
  carries `mm_processor_kwargs` unless the server runs with `--trust-request-mm-kwargs`
  (`400 ... Per-request mm_processor_kwargs are disabled by default ...`). The three sites that put the
  field on the wire — `/embeddings` (messages form), `/score` and `/rerank` — now OMIT the key unless
  `MODEL_SEND_MM_PROCESSOR_KWARGS` is truthy, so the client works against hardened and unhardened
  endpoints alike. Text-only and PDF-text paths were already unaffected; image-bearing PDFs, scanned
  pages and reranked media were the visible failures.
- **The field is reduced when it is sent.** For media this process already normalized — tier-3 `data:`
  images (capped at 720x720 at ingest) and client-sampled video frames — the keys the client enforced
  itself (`max_pixels`, `total_pixels`, `fps`, `max_frames`) are dropped; only `min_pixels` survives,
  because the client never upscales. Requests with a remote image or a `video_url` still send the full
  set: the server fetches/samples those itself. Text-only requests send nothing at all.
- Behaviour is unchanged for deployments that opt in: set `MODEL_SEND_MM_PROCESSOR_KWARGS=1` (via
  `extraEnv`) when the endpoint is yours and started with `--trust-request-mm-kwargs`.

## [Unreleased] — 2026-11-10 feature wave (retrieval quality + procedural memory)

Five features, built as a zone-partitioned agent wave with two direction-matched cross-validation
reviews. Suite: **1994 passed / 2 skipped / 0 failed** (baseline before the wave: 1705 passed).
Everything here is OPT-IN and default-off; no existing call path changes behaviour.

### Added — playbook memory (procedural memory across sessions)

- **"## Playbook" — a fifth, OPTIONAL distiller section** carrying a structured procedure (task
  signature, applies-when, steps, failure modes, outcome) as fenced JSON. Optional by design: making
  it required would raise DistillTruncatedError on every legitimately short document and re-run the
  whole map-reduce. PROMPT_VERSION -> dsh-2026-11-10 (superseded 2026-12-17 by `dsh-2026-12-17` —
  see the 2026-12-17 Shared playbooks entry). The gateway half ships as an overlay
  (integrations/pcai_llm_playbook/) because the PCAI-LLM checkout is read-only from this workspace;
  apply_playbook_patch.py is idempotent and was verified against the real gateway (103 tests before
  and after).
- **Server-side emission gate + inferred outcome.** A playbook is written only for sessions with
  >=4 tool calls, no budget marker, no denied-tool storm and no repeated identical call; the
  model's own "outcome" field is OVERRIDDEN by one inferred from trace signals, and outcome_source
  is always "inferred". A model grading its own session is the failure mode this exists to avoid.
  The playbook is a second memory document (kind "playbook") and the summary body is byte-identical.
- **recall_playbooks(task, k=3)** MCP tool — on demand, never injected at session start. Ranks by
  smoothed success rate, labels unproven records and sorts them last, and returns conflicting
  playbooks side by side with their counts instead of collapsing them.
- **record_playbook_outcome(memory_id, outcome)** — the write half of the decay loop; increments
  success/fail and stamps last_validated.
- **Store semantics**: playbook supersession by playbook_key (not session id) with counter
  inheritance; counters merge with max() so a replayed supersession cannot inflate evidence.
- **DatasetManager.update_memory_payload(name, ids, patch)** — the missing PATCH. Before this,
  nothing in mm-rag could mutate a memory after write, which is why counters could be read and never
  incremented. Refuses unknown ids and writes nothing on refusal.

### Added — memory consolidation

- **consolidate_memories(dry_run=True)** — decay (half-life 30 d, floor 0.15), importance from
  access count + kind + recency, an archive set gated on "below floor AND never accessed AND not a
  protected kind", and contradiction detection (near-duplicates at cosine >= 0.92 with opposing
  advice markers). Dry run writes nothing; contradictions are ALWAYS report-only. "playbook" is a
  protected kind and is never auto-archived.

### Added — agentic iterative retrieval (opt-in)

- **agentic_retrieval.py** — retrieve -> judge -> rewrite loop, bounded three ways (rounds, total
  searches, repeated-rewrite guard). FAIL-OPEN by contract: a judge that raises, times out, returns
  None/junk, or repeats a rewrite stops the loop and returns the results already collected; the loop
  never raises and never spins. The judge is injectable, so the whole loop is testable offline.
- Surfaces: search_dataset(agentic=True, agentic_max_rounds=2) on MCP, and the agentic /
  agentic_max_rounds body fields on POST /api/datasets/{name}/search and POST /api/search. A
  non-boolean "agentic" is rejected rather than truthy-coerced, and the round count is clamped.
  The non-agentic path is unchanged.

### Added — multi-vector late interaction (per-dataset opt-in)

- **late_interaction.py** — real MaxSim machinery (comparator=MAX_SIM), a TokenEmbedder protocol, and
  a sidecar collection "<dataset>__late" holding token matrices, so nothing is bolted onto the
  dataset collection's schema.
- **Honest gating, no faked quality.** The deployment's document embedder is single-vector and cannot
  produce token embeddings, so there is no hashed-token or split-pooled-vector fallback: enabling
  without a configured token embedder (RAG_TOKEN_EMBEDDER_URL / _MODEL / _API_KEY / _TIMEOUT_S) FAILS
  CLOSED with a message naming the keys, and a search on a late-enabled dataset with no embedder
  degrades to dense+BM25 stamped metadata["_late"]="unavailable". Storage cost is COMPUTED, not
  asserted: one pooled vector per doc vs one per token (~512x at 512 tokens).
- Surfaces: set_late_interaction(dataset_name, enabled) on MCP and POST
  /api/datasets/{name}/late-interaction, persisted under meta "features" and mirrored to a
  per-dataset state file the retrieval layer reads. Enabling on a dataset with documents reports the
  re-ingest requirement and the document count. Sidecar points are dropped on document delete,
  dataset delete and recreate. The new POST suffix joined the D26 read-only grant gate.

### Added — CI-gated faithfulness eval

- **faithfulness.py** — deterministic, offline lexical grounding (content-token coverage at 0.7, a
  numeric contradiction guard, a negation guard) plus an optional LLM judge that the gate never uses.
  The numeric guard is what makes it usable: without it a contradictory answer ("euclidean distance,
  4096-dimensional vectors") scored 1.0, which is a green light that means nothing.
- **scripts/ci_eval_gate.py** — compares fresh results against a committed baseline, fails on a
  per-case regression (default tolerance 0.02), a mean below 0.80, or ANY growth in the aggregate
  unsupported-claim count (--max-unsupported-growth, default 0), exits 2 on malformed input. The
  faithful/partial labels are taken from the BASELINE, not from the results file — a producer cannot
  launder a bad case by relabelling it. 30 golden cases including a "plausible-contradiction"
  category that reuses the context vocabulary and a negation-marker family.
- **tests/evaluations/test_faithfulness_gate.py** runs the gate inside the normal pytest suite, so
  the existing suite IS the CI gate today; .github/workflows/faithfulness-gate.yml is there for when
  CI exists.

### Changed

- **documentation/MCP.md §2** regenerated: 25 tools (was 21). documentation/deployment_flow.dot label
  updated to 25 tools; scripts/gen_mcp_docs.py gained NEEDS_COLUMNS entries for the four new tools.
- **dataset_manager.py update_dataset** gained a namespaced "features" passthrough (per-feature
  opt-in blocks in meta.json, so they survive export/backup) and the cached-RAG invalidation path now
  CLOSES the evicted client like the LRU path — on the local embedded backend the old path transiently
  double-locked the storage folder.
- **documentation/PLAYBOOK-MEMORY.md** added — the end-to-end reference for the feature above.

## [Unreleased] — 2026-11-10 audit remediation wave (W3: charts, cronjobs, PDB, digest)

### Fixed (charts/cronjobs — zone W3)
- **Backup CronJob now carries the `wait-for-qdrant` readiness gate** (P2-8): the init
  container added to watched-sources/stm-reaper in `737c686` was missing from the backup cron
  in all three charts, so a 03:00 tick during a cold STS restart drove exports (reads) against
  a half-joined cluster — the exact orphaned-shard/leader-panic scenario the gate exists for.
- **Backup + watched-sources ticks fail on ANY dataset/source failure** (P2-9): the exit was
  `1 if failed and not exported else 0` (backup) / `1 if failed and not ok else 0` (watched), so
  a 3/10 backup or a 9/10 sync reported Job Succeeded — no Kubernetes failure signal, nothing
  for a CronJobFailed alert to see. Both now exit `1 if failed else 0`; retries are idempotent
  (per-dataset ETag skip / stamped, never-overwritten export keys).
- **Backup + stm-reaper CronJobs keep their failed pod readable** (P2-10): `restartPolicy:
  OnFailure` let the job controller DELETE the pod at backoffLimit (the 2026-09 pcai-se
  log-loss incident watched-sources already fixed) — now `Never` +
  `ttlSecondsAfterFinished: 3600`, matching the watched-sources contract.
- **extraEnv now reaches every CronJob** (P2-14): backup, watched-sources and stm-reaper render
  the same `extraEnv` range the API/MCP containers get — a `MODEL_*`/proxy override no longer
  diverges between serving pods and the reaper (which builds the same model pack).

### Added (charts — zone W3)
- **PodDisruptionBudget per workload** (P2-12): new `poddisruptionbudget.yaml` template +
  `podDisruptionBudget.*` values in all three charts (API, qdrant, and Redis in the scale
  charts where the workload exists), `maxUnavailable: 1` each — a node drain/upgrade can no
  longer evict the whole serving tier or a qdrant quorum at once (the rejoin is documented as
  slow: a cold join replays the raft log over NFS under a 20-minute startup budget). Default
  `enabled: true`; opt out with `podDisruptionBudget.enabled=false`.
- **`security.requirePinnedKeys` (default false)** (P2-13): the GitOps residual — an OFFLINE
  render (`helm template` / a CI apply) has no cluster lookup, so with no pinned key it minted
  a NEW `RAG_API_KEY`/`MEDIA_TOKEN_SECRET` per apply SILENTLY (every client 401s, every signed
  media URL dies). The new value fails that render loudly; the default keeps offline CI renders
  working; NOTES.txt (added to the scale charts, which shipped none) warns whenever the
  generated-key path was taken.
- **`rag.prefetchFloor` → `RAG_PREFETCH_FLOOR`** (P1-2c): the per-lane Qdrant prefetch floor is
  now an operator knob in all three charts (code default 200; the app clamps above 1000).
  `EMBED_BATCH_CACHE_MAX` stays large-chart-only by design — the embed-batcher singleton is its
  only consumer, and the gated-feature rule keeps the key out of charts without the workload.
- **Optional `image.digest` / `qdrant.image.digest` / `redis.image.digest`** (P3-7): when set,
  every workload renders `repository:tag@sha256:...` — the tag stays readable, the pull becomes
  immutable. Default `''` = unchanged tag-only pulls.
- **qdrant now runs `readOnlyRootFilesystem: true`** (P3-8) with an emptyDir at /tmp — the last
  container in the fleet without it.

### Changed (charts — zone W3)
- The G2 site values' `trustProxyIdentity` comment no longer claims "every path traverses the
  enforcing AuthorizationPolicy" (P3-9: that policy selects only the `istio: ingressgateway`
  pods; the real protection is the D21 forwarded-token assertion) and points at
  `networkPolicy` for the full posture.
- CHANGELOG D25 self-mint entry corrected (P1-6): the default-on ruling was superseded — all
  three charts ship `security.accessSelfMint: false` (opt-in), pinned by
  `tests/full_pipeline/test_access_store_render.py::test_self_mint_is_opt_in`.
- New render tests: `tests/full_pipeline/test_zone_c_render_remediation.py` pins the gate
  presence, strict exit codes, Never+TTL, the PDB trio, requirePinnedKeys fail/pass, extraEnv
  reach, prefetchFloor, digest wiring and the qdrant rootfs hardening.


### Fixed (charts — zone W3 wave-2, execution-completeness review)
- **qdrant snapshot dir under the read-only rootfs (B1)**: the P3-8 hardening left
  `/qdrant/snapshots` (SNAPSHOTS_PATH's default) unwritable — snapshot creation failed (and
  could fail at startup). All three charts mount an emptyDir there (and keep the /tmp one);
  snapshots stay volatile by design — point the mount at a real PVC to keep them.
- **PDB topology rules (M2/M3/M5)**: a PDB below 2 replicas is inert AND falsely reassuring
  (disruptionsAllowed = healthy - (replicas - maxUnavailable) >= 1 for one pod) — no PDB renders
  below 2 replicas, so the base chart (1 API replica, 1 qdrant node) and the single-replica Redis
  ship none; qdrant maxUnavailable is FORCED to 0 below 3 peers (a 2-peer raft loses quorum on
  any single eviction) and clamped to peers-2 above; qdrant PDB gains
  `unhealthyPodEvictionPolicy: AlwaysAllow` so a NOT-Ready peer (20-min cold-join budget) never
  makes a drain impossible.
- **The API PDB no longer matches CronJob pods (M4)**: the API pod template gains
  `app.kubernetes.io/component: api` and the PDB selects on it — the bare `app=` label also
  matched every cron pod, whose 30-minute qdrant readiness gate would drop disruptionsAllowed to
  0 and block kubectl drain.
- **`podDisruptionBudget=null` renders (M7)**: `--reuse-values` produces exactly that on the
  first upgrade; the template is now nil-guarded instead of nil-pointer-failing.
- **The GitOps key warning covers BOTH REST keys (M6)**: pinning only `security.apiKey` left
  `MEDIA_TOKEN_SECRET` minted fresh per render with NO warning (proven: two renders differed);
  the NOTES warning now fires unless BOTH are pinned, and `security.requirePinnedKeys` already
  refuses the half-pinned render.
- **The P3-9 rewording extended to the remaining five example/site values files (M8)** (the g2
  values ×3, medium local g2, omnilife): the AuthorizationPolicy selects only the gateway pods;
  the D21 forwarded-token assertion is the actual control.
- **The busybox init image joins the digest discipline (m9)**: new
  `initContainer.busybox.{repository,tag,digest}` values render
  `busybox:1.37.0@sha256:...` when set.
- CHANGELOG self-mint correction cites values.g2.yaml:270 (m10 — the line moved with the wave-1
  comment fix); the wave-1 impl report's "format-only" wording corrected (m11 — the watched-sources
  test file also carries a pre-wave semantic assertion change from the protected-passwords work).

## [Unreleased] — Qdrant memory-tier migration (v1.19)

### Added
- **Folder uploads in the upload tab.** Drag a folder onto the drop zone, or
  use the new **📂 Upload Folder** button (`webkitdirectory`), and every file
  inside it is queued through the SAME batch pipeline as a file pick: the same
  bounded 5-file multipart batches, per-file progress lines, Retry-Failed
  bookkeeping and per-file `MAX_UPLOAD_BYTES` cap. Nested folders are walked
  with the entries API (its `readEntries` batches are drained to EOF), dot
  entries (`.git`, `.venv`, `.DS_Store`), Office lock files (`~$…`) and
  `Thumbs.db`/`desktop.ini` are skipped, an unreadable member never discards
  the rest of the folder, and a pick above 1000 files asks for confirmation
  before queueing. Folders are flattened onto the existing storage layout: the
  stored `files/` name is the same `uuid_<stem><suffix>` the single-file path
  produces, so a subfolder path does not become part of a citation `source`.
- **Backup CronJob can now back up password-protected datasets** via
  `backups.protectedPasswords.existingSecret`: name a user-owned Secret whose
  keys are dataset names and values the matching dataset passwords; it is
  mounted read-only into the backup pod and each protected dataset's export
  carries its `X-Dataset-Password`. (Volume mount rather than `envFrom` —
  dataset names contain hyphens/dots that `envFrom` silently drops.) A
  protected dataset without a matching key is skipped with a loud
  `SKIP-PROTECTED` log line naming the missing key — never silently.
  Leaving the key `''` (the default, and all shipped example values) keeps
  the previous always-skip behavior.

### Changed
- **OIDC env vars are app-agnostic now: `OIDC_*` / `OIDC_SSO_*` instead of
  `RAG_OIDC_*` / `RAG_OIDC_SSO_*`.** The names are deployment-wide, not
  RAG-owned — the shared verifier lives in `pcai_utils` and is consumed by
  several apps, so claiming a `RAG_` prefix was misleading (a non-RAG app had
  to fork it just to rename the variables). The `security.oidc.*` and
  `security.oidc.sso.*` values are UNCHANGED — only the env names the charts
  render changed, in all three charts. The previous `RAG_OIDC_*` names are
  still READ as a deprecated alias (one warning per name), so a pod still
  running the old chart keeps working through the roll; the alias goes away
  once every chart ships the new names. Same change adds
  `JWKS_FORCE_MIN_INTERVAL` (default 60 s): the unknown-`kid` forced-refetch
  rate limit, so an UNAUTHENTICATED garbage token with a random `kid` cannot
  drive one outbound JWKS fetch per request.
- **The Sign out button is hidden for SSO/OIDC sessions.** It only ever
  forgot a locally stored API key; an SSO session is owned by the identity
  provider (the platform edge's cookie or the D22 HttpOnly session cookie),
  so ending it from the page does not end the platform's IdP session — the
  IdP re-authenticates and the button appears to do nothing. The button now
  renders only when this browser holds a pasted/remembered key (the `paste`
  key mode), on both `/` and `/access`; SSO users sign out through the
  platform.
- **Qdrant memory placement migrated off the deprecated legacy flags** to the
  v1.19 three-valued `memory` tier (`pinned` | `cached` | `cold`). The legacy
  `QDRANT_QUANTIZATION_ALWAYS_RAM` boolean is still honoured as a fallback
  (`true` → `pinned`, `false` → `cold`) so an upgrading deployment keeps its
  current placement; the new `QDRANT_QUANTIZATION_MEMORY` wins when both are
  set. Applies to **newly created** collections only.
- **Dense originals now default to `cold`** (`QDRANT_DENSE_MEMORY`). They are
  never read on the *scoring* path (we do not rescore), so pre-warming them
  into page cache only evicted structures that are actually used. Note they
  ARE still read on some non-scoring paths — e.g.
  `mcp_server._lookup_dataset_vector` scrolls with `with_vectors=True` — so
  this trades a page fault on those rare paths for steady-state headroom.
- **Sparse (BM25) index now defaults to `cached`** (`QDRANT_SPARSE_MEMORY`)
  instead of Qdrant's `pinned` default, because `pinned` is a heap
  allocation that must fit in RAM and can OOM. Its size relative to the dense
  int8 lane is **chunk-size dependent**, and these figures are a LOWER BOUND
  (the dev checkout uses the regex tokenizer rather than the bundled Qwen one,
  and postings are float32-valued — ~7.59 B/posting, calibrated against
  Qdrant's published *uint8* BM42 figure). Measured on this repo by
  `tests/measurements/measure_sparse_footprint.py`:
  `chunk_size 2048` → ~590-660 unique terms (~1.1-1.2× dense int8);
  `chunk_size 8192` → ~1370-1380 unique terms (~2.5× dense int8).
- New `qdrant.client.*` values: `quantizationMemory`, `denseMemory`,
  `datatype`, `sparseMemory`, `shardMultiple` (large + medium charts).
- New `QDRANT_DATATYPE` (default `float32`) — set `float16` to halve the
  originals' disk/page-cache footprint. Distinct from quantization: a datatype
  replaces the originals, quantization adds a compressed copy beside them.
- New `QDRANT_SHARD_MULTIPLE` (default `1`) — `shard_number` is create-time
  only and defaults to the node count; a multiple > 1 creates
  `nodes × multiple` shards so a later scale-out has shards to move.

- **MCP tool surface consolidated 23 → 21 tools (BREAKING for MCP clients).**
  Two pairs did the same job behind the same guard funnel, so they were merged:
  - `get_dataset_file_bytes(dataset_name, file_path, password?)` →
    `get_dataset_files(dataset_name, file_path, return_bytes=True, password?)`.
    Same response payload, same `MCP_FILE_BYTES_MAX` cap and over-cap refusal;
    without `return_bytes` the tool keeps its historical behaviour (binaries
    come back as metadata + a download URL).
  - `describe_media(media_url, query?, media_type?)` and
    `transcribe_audio(audio_url, max_seconds?)` →
    `inspect_media(media_url, query?, media_type?, max_seconds?)`, which sniffs
    image/video vs audio from the URL, Content-Type and magic bytes and asks for
    `media_type` when the signals are irreconcilable. Both response shapes are
    unchanged (`description`… / `transcript`…). `query` is now refused for audio
    and `max_seconds` refused for image/video rather than silently ignored.
  In-repo consumers migrated: `scripts/media-proxy.py`, the Open WebUI filter,
  the DSH `rag-media-view` skill, the memory plugins, and the docs.
- **MCP tool descriptions dieted ~37%** — 23,019 → 14,408 characters of docstring
  prose (≈5,750 → ≈3,600 tokens shipped on EVERY request). Duplicated
  explanations, repeated bounds, worked examples and ops detail were removed;
  every parameter meaning, return-shape contract, security constraint and the
  untrusted-content notice are preserved. `documentation/MCP.md` §2 is now
  generated from the docstrings by `scripts/gen_mcp_docs.py`, so the table can
  no longer drift from the code.
- **`/api/admin/health` no longer fans out to Qdrant on every poll.** The
  per-collection points count and the cluster/replica block each ran
  `GET /collections` + one call per collection on every request, while the
  management UI polls the endpoint every 10s (~27 round trips per poll, ~162/min
  per open browser). Both fan-outs are now TTL-cached at 30s (~1 amortized
  round trip per poll); failures are never cached, so a dead Qdrant still
  surfaces on the next poll and a cached `ok` masks an outage for at most 30s.
- **Web UI request efficiency.** Three client-side defects fixed:
  (a) every mutation refetched BOTH list endpoints (3 requests per click); it now
  refreshes only the visible list and marks the hidden one stale for its tab
  entry; (b) file uploads sent one request and one 2s poller PER FILE — now one
  request and one poller per batch of up to 5 files (same-named files keep solo
  batches so per-file progress stays unambiguous); (c) the upload-history filter
  fetched 200 rows on every keystroke — now debounced 300ms.

### Fixed
- **Search results no longer mislabel a reranker score as RRF rank fusion.**
  With the reranker enabled, `DatasetManager.search` put the reranker relevance
  in `score` but left the hybrid lane's private `_score_kind` stamp inside
  `content`, so the web UI's Search tab rendered e.g.
  `#1 · score: 0.4191 (rrf rank fusion)` for a number that was never an RRF
  sum. Every search entry now carries `score_kind` — `reranker` when a rerank
  pass produced the score, `rrf` for hybrid rank arithmetic, `cosine` on
  dense-only lanes — and the private `_score_kind` / `_retrieval_score` stamps
  no longer leak into `content`. A reranked hybrid hit keeps its pre-rerank
  score visible as `retrieval_score` (rendered as `(rrf: …)` next to
  `(reranker)`), matching the contract the MCP surface already used. The
  federated `POST /api/search` path labels entries the same way and re-stamps
  the lane internally so its lane-aware merge order is unchanged.
- **Media URLs returned by `get_dataset_files` are now renderable by a chat
  client.** The binary branch returned a *relative* `download_url` with no
  signature, so a browser UI could not fetch it (an `<img>` tag cannot send
  headers), and the search hint then told the model to pull the file's base64
  "and embed it from your workspace" — advice that only works for an agentic
  harness with a filesystem. In Open WebUI that produced a ~300 KB base64 blob
  in the chat reply (~100k tokens for one capped image) that the model could
  not reproduce faithfully. The tool now returns the same absolute, HMAC-signed
  URL the search results already used (plus a ready-to-paste `markdown` link
  for images), falling back to the relative path only when `MEDIA_BASE_URL` is
  unset — and in that case the server logs a startup warning instead of
  degrading silently. The search hint now routes display to the signed URL and
  states that `return_bytes` is only for a client that can persist the bytes.

### Notes
- Only `pinned` is a heap allocation that must fit in RAM (the sole tier that
  can OOM); `cached` and `cold` are mmap files the OS evicts under pressure,
  so "pull back in as needed" is automatic. Eviction is global page-cache LRU,
  **not** per-dataset — there is no per-collection eviction control.
- Qdrant **rejects `pinned` for dense vectors** (mmap-only representation), so
  `QDRANT_DENSE_MEMORY=pinned` is downgraded to `cached` with a warning rather
  than failing collection creation.
- `QDRANT_SHARD_MULTIPLE > 1` logs a warning (instead of silently no-op'ing)
  when the Qdrant peer count cannot be determined.
- New test coverage: `tests/full_pipeline/test_qdrant_memory_tiers.py` (30
  tests) covers tier parsing, legacy→tier fallback precedence, datatype and
  shard-multiple parsing, peer-count failure modes, and the dense-pinned guard
  — the guard test calls the production helper `_qdrant_dense_memory()`, so a
  regression there fails the test rather than passing on a transcription.
- `tests/measurements/measure_sparse_footprint.py` reproduces the sparse-index
  sizing numbers above (writes `tests/measurements/sparse-footprint.json`).
- Existing collections keep their original config; re-creating a dataset is the
  only way to change `shard_number` or `datatype`.


## [Unreleased] — 2026-10-16 audit remediation wave

### Security
- **P0-1**: trust-proxy identity headers are no longer accepted on a bare header — a positive enforcing-proxy assertion (`RAG_ENFORCING_PROXY_SIGNAL` / `X-Enforcing-Proxy`, or a verified forwarded OIDC token for the same name) is required. Chart default for `security.trustProxyIdentity` flipped to `false` in all three charts; `security.accessSelfMint` default flipped to `false` (opt-in), closing the spoofed-header → durable-key escalation path.
- **P0-2**: dataset media serving no longer bypasses the dataset ACL — `api_serve_file` removed from the public-endpoint exemption; ACL enforced in-handler before token/password.
- **P1-2**: MCP media tools apply the dataset ACL to local `file://` paths (prefix allowlist alone is not an ACL).
- **P1-8**: admin password reset now revokes unlock-cache entries and saved selection passwords.

### Fixed
- **P1-3**: federated merge converts lanes to a common rank space before sorting (hybrid vs dense pools no longer compared incomparably).
- **P1-4**: `_truncate_audio_file` returns the truncated path (audio truncation/repair were dead code).
- **P1-5**: embed-path media fetches bounded by `MAX_MEDIA_FETCH_BYTES` with per-hop redirect re-validation.
- **P1-6**: ingest/dedup resolve the write vector name via the capability probe (same as search).
- **P1-7**: BM25 df decrement uses the same placeholder-stripped text as ingest.
- **P1-10**: `POST /api/datasets/{name}/search` validates `top_k`/`reranker_top_k` (mirrors GET + MCP twins).
- **P1-11**: markdown emission sites sanitize URLs and filename-derived labels (incl. the `[Source: …]` citation line).
- D26 ro gate now covers `DELETE /api/short-term-memory/{name}`; create-gate parity REST/MCP.
- Video: failed segments no longer clobber `seg{N}.mp4`; failed ffmpeg transcodes are skipped, never stored as empty tier-3 payloads (stored-doc counts for previously-empty video payloads may change).
- Charts: `MEDIA_BASE_URL` renders only while the VirtualService does (a truthy URL with no VS disengaged the own-media SSRF exemption); scale charts gained NetworkPolicies; the 0.0.0.0/0 render-fail guard is implemented; `embedBatcher.enabled=false` now removes the Deployment+Service; dead values keys removed; Qdrant STS probes added; busybox pinned 1.37.0.

## [Unreleased]

### Added (admin lost-password recovery: `POST /api/admin/datasets/{name}/reset-password` + Admin-tab UI)

- **New admin-only endpoint `POST /api/admin/datasets/{name}/reset-password` (2026-10-15) — recovery for a dataset whose owner FORGOT the password**, the one state the D23 design left permanently orphaned: the password gate deliberately applies to admins (a dataset password protects the user's data FROM the operator) and `dm.set_password` had no caller anywhere else, so a forgotten password meant the dataset could never be unlocked, re-selected, or deleted again. Body `{"new_password": "..."}` sets a fresh hash; `{}` / `{"new_password": null}` REMOVES protection entirely (the dataset becomes password-free and deletable through the normal ownership gate); `""` is refused 422 (use null, never the empty string); unknown dataset → 404. Admin-only on both layers: the `_rag_acl_path_denial` middleware 403s every registry-client key on `/api/admin/*` by construction, plus an explicit `_require_admin_identity()` when the D15 registry is on — deliberately NOT demanded when the registry is off, where the deployment key's fast path reaches admin routes without a bound identity and demanding one would 403 the very key the route exists for (caught by the E2E pass, not by inspection). Every call audit-logs `ADMIN PASSWORD RESET` at WARNING with the acting identity, action (SET/REMOVED), target dataset and prior protection state. Query-time effects: the per-replica `has_password` TTL cache (30 s) and the mtime-keyed meta cache recover on their own, and the route additionally calls `_invalidate_has_password` on the serving replica so the admin never waits out the TTL; saved selection passwords / unlock-cache entries for the old password simply stop verifying.
- **Admin tab UI affordance:** protected datasets in the full-power admin list grow a `Reset password…` button (only when `has_password`), which prompts for a NEW password or the literal word `REMOVE` (empty input aborts; the prompt names the audit trail), then calls the endpoint, refreshes the lists, and toasts the outcome. `documentation/API.md`'s admin table documents the route.

### Fixed (Stats tab Qdrant DB PVC — shard counts, per-replica columns, "3 × 25 GB" total)

- **Three follow-up fixes to the Stats tab's Qdrant DB PVC card (2026-10-15, after the cluster-total fix):** (1) **"0 shd" is gone** — `_qdrant_cluster_replicas` counted shard placement from the `/cluster` response's `collections` map, which is EMPTY in practice, so every peer rendered 0 shards; it now walks the per-collection `/collections/{name}/cluster` endpoints (the same approach `/api/admin/health` already used) and counts local + remote shards per peer. (2) **Per-replica used bytes and local points now render** — `/api/stats` computed the summed `used_bytes` from per-peer telemetry but never merged it (or the local point counts from the telemetry cache) into the `per_replica` rows it shipped, so both columns showed "—" even when the totals were correct; the merge now happens for the stats path exactly as the admin-health path already did. (3) **The Total row shows the composition** — when the deployment carries multiple replica PVCs of equal size the card reads e.g. `75.0 GB (3 × 25.0 GB)` instead of an opaque total. Replica/shard discovery (now one `/cluster` + one per-collection call + one readyz probe per peer) gained a 30 s TTL cache so the Stats tab, the admin poll and multiple UI users don't each re-issue the full fan-out. Covered by 2 new tests in `tests/security/test_d23_ownership.py` (per-collection shard counting against a stubbed Qdrant; the per-replica merge in the /api/stats payload).
- **"Used" is now ACTUAL disk, not a telemetry estimate (2026-10-15 follow-up):** the old per-peer sum used the shard-level `vectors_size_bytes`+`payloads_size_bytes` ESTIMATE fields, which exclude the payload index, WAL and other on-disk overhead — on the live 3-replica G2 cluster that reported 371 MB where kubelet + `du` ground truth shows ~1.08 GB actually on disk (~356–362 MB per replica). `_qdrant_replica_usage` now sums the per-segment `info.disk_usage_bytes` that `/telemetry` full detail exposes (Qdrant's own measure of real blocks per segment, payload index included), falling back to the estimates only when a server's telemetry detail level carries no per-segment info. Per-replica local point counts likewise prefer the per-segment `num_points`. Covered by `test_replica_usage_prefers_segment_disk_usage_bytes`. The Stats card's per-replica table now shows the REAL PVC names (`data-<statefulset>-<ordinal>`) with shards / points / used columns — a kubelet-style view sourced entirely from Qdrant's own API, and the shard count renders as a plain number ("16") instead of the misleading "0 shd" / "16 shd" suffix it carried before. **Hotfix (same day, v1.19.0 regression):** Qdrant v1.19.0 emits per-segment `info` WITHOUT `disk_usage_bytes` — the first cut picked that zero over the estimate fallback, rendering "used 0 B" per replica and hiding the whole summary card (`qd_used = 0` failed the card branch). The used-bytes pick is now tiered: real per-segment disk bytes when actually present and positive → per-segment vectors+payloads estimates → shard-level estimates — a present-but-zero `disk_usage_bytes` can no longer zero the card, and the rows-only payload shape still renders the table when used bytes are unobtainable. Regression-tested by `test_replica_usage_never_zeroed_by_absent_disk_usage`.

### Added (MCP `memory_status` tool — the memory-writer capability probe, 21st tool)

- **New MCP tool `memory_status()` (2026-10-09) — report-only caller-scoped memory-write capability probe for automated memory writers** (the gateway distiller, harness shims). It answers ONLY about the CURRENT caller (the identity already resolved from the presented `X-API-Key` / D15 registry — no arguments, no cross-identity oracle): `{memory_available, dataset, writable, unlocked, detail}` — whether a memory dataset resolves for the caller (★ binding / `MEMORY_DATASET`), whether the caller may WRITE it (D26 mode rw), and whether it is unlocked (no password, a saved selection password, or an unlock-cache hit). Report-only by construction: no unlock-cache write, no password-throttle consumption, no dataset mutation. A writer calls it BEFORE spending model tokens on a summary — `memory_available && writable && unlocked` predicts `add_memory` success (the residual failure modes are storage errors, not ACL). Embedder-independent: a DatasetManager construction failure degrades `unlocked` to unknown rather than erroring. Covered by 5 tests.
- Tool count is now **21** (was 20); `documentation/MCP.md` § 2 lists the new row and `README.md`'s MCP-server bullet reflects the count.

### Added (user-owned model Secret: `modelSecrets.existingSecret` — key material out of values, all three charts)

- **`modelSecrets.existingSecret` (2026-10): the model API keys (and optionally the model endpoints, S3 credentials and the Redis password) can now live in a Secret YOU own instead of the values file, mirroring `security.existingSecret` / `mcp.apiKey.existingSecret` semantics.** Create a Secret with the canonical key names (`MODEL_EMBEDDER_API_KEY` / `MODEL_RERANKER_API_KEY` / `MODEL_VLM_API_KEY` / `MODEL_ASR_API_KEY`, optionally `MODEL_<ROLE>_URL` endpoints, `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY`, `REDIS_PASSWORD`), set `modelSecrets.existingSecret: <name>`, and the chart wires it LAST in `envFrom` and LAST in `CONFIG_DIR` on every consuming workload — the API + MCP containers (all three charts), the embed-batcher (large chart), and the backup + watched-sources CronJobs — plus a read-only volume mount at `/etc/rag/model-keys-user`. K8s `envFrom` merges later sources over earlier ones and `model_config.apply_config_dirs` merges dirs in the same order, so **every key the user Secret carries OVERRIDES the chart-managed `<deployment.name>-model-keys` Secret and the ConfigMap, and every key it omits keeps the values-seeded / sticky stored value** — the exact per-key fallback flow (user Secret → values seeds → stored). Endpoints in the Secret override the ConfigMap URLs the same way (convenience for user-managed endpoints); `MODEL_*_URL` entries added out-of-band to the CHART Secret are now also sticky across upgrades (new `secret.yaml` lookup+re-render — previously Helm's three-way merge silently dropped them on the next upgrade). The wiring is hard-wired like `security.existingSecret` (missing Secret = `CreateContainerConfigError`, loud), key material never transits values in this mode (values seeds become optional fallbacks — blank them after the Secret is in place; never delete the chart Secret object: the REST keys live there), and rotation is kubectl/ESO-native with the ≤15s hot reload, no rollout. **Loud-failure chain for the only truly required model:** an in-cluster `helm upgrade` now FAILS THE RENDER (before anything is mutated) when NO source — user Secret, stored chart Secret, values seeds — provides an embedder URL or API key; the guard is `.Release.IsUpgrade`-scoped so offline `helm template`/CI renders stay clean, and first installs keep the existing pod-level backstop (missing URL → `DatasetManager` raises; wrong key → the startup `/v1/models` probe 401s; either way `/healthz` 503 → CrashLoopBackOff naming the role/URL/status).
- Wiring is render-gated (no `modelSecrets.existingSecret` → zero user-secret traces in the default render); NOTES.txt explains both modes (§2b); values examples + DEPLOYMENT.md §2 + ROTATION.md §3 document the flow. Covered by 5 new render tests in `tests/full_pipeline/test_model_keys_seed_render.py` (envFrom chain order on every workload incl. cronjobs, CONFIG_DIR append, volume wiring, gate-clean default render, sticky-URL keys absent offline).

### Changed (D25 self-mint — chart-default OFF since the 2026-10-16 audit remediation)

- **[CORRECTED 2026-11-10 — P1-6: the default-on ruling below was SUPERSEDED; see the correction at the end of this entry.]** Historical entry (2026-10 fleet ruling, later reversed): an SSO-authenticated identity gets the "Your API key" self-mint/rotate card on the Access page out of the box — no admin round-trip and no values edit — WHEN `security.accessSelfMint: true` is set. Rationale: the minted key carries EXACTLY the identity's existing access (never widens grants — a fresh SSO identity holds only the read-only public datasets), API-key callers can never mint (the D17 invariant), and the whole surface is inert without an SSO identity source — so default-on is safe everywhere and does the one useful thing exactly where SSO is on (G2's ezaf-gateway proxy identities, OIDC deployments). The knob semantics are unchanged: the env `RAG_ACCESS_SELF_MINT` still reads per request (flip without a restart), a bare-env deployment still defaults unset (byte-identical), and `security.accessSelfMint: false` in values restores the pre-D25 render (no env, mint 409s, flag false). The feature additionally requires the access overlay (`accessStore: true`, itself chart-default true since 2026-09-24) — nowhere to write the minted entry, no feature; the hosted-trial example profiles keep `accessStore: false`, so the knob stays inert there and their comments now say so. The G2 example values pin `accessSelfMint: true` explicitly (helm-scale-large/local/values.g2.yaml:270 — the live site values set it too; they never "inherit the default", which was false either way). **CORRECTION (2026-11-10 audit, P1-6): this entry is WRONG about the default and was superseded — all three charts ship `security.accessSelfMint: false` (opt-in) since the 2026-10-16 remediation; the default render carries NO `RAG_ACCESS_SELF_MINT` and the mint endpoints stay inert (409) until an operator sets `security.accessSelfMint: true`. Pinned by `tests/full_pipeline/test_access_store_render.py::test_self_mint_is_opt_in`; DEPLOYMENT.md §5b and API.md document the opt-in default correctly.**

### Added (D27 — MCP Inspector tab: test MCP tool calls from the browser, as your session)

- **MCP Inspector tab (fleet decision D27, 2026-10): the unified frontend grows a fifth tab — Inspector (Datasets / Access / Admin / Stats / Inspector) — a browser playground that lists the MCP tool catalog live and invokes any tool directly, authenticated as the CURRENT session's credential.** Pick a tool from the searchable catalog (fetched live via MCP `tools/list`), edit JSON arguments seeded from the tool's `inputSchema` (schema defaults, type-shaped placeholders, `dataset_name` prefilled from your first visible dataset), run it, and the result's text content blocks render inline with duration and the raw MCP result in a collapsible view; a header chip states which credential envelope is forwarded (`api-key` / `bearer-token` / `forwarded-jwt` / `sso-jwt` / `none`). **No new trust path:** the browser never talks to the MCP sidecar itself (off the ingress path; page scripts never see an SSO-derived key — the D23 hard rule) — calls are proxied through the API server, which re-derives the SAME `_presented_pairs` the auth middleware used and re-expresses each candidate for the MCP surface: `X-RAG-Api-Key`/`X-API-Key` → `X-API-Key`, `Authorization: Bearer` → unchanged, `X-Auth-Request-Access-Token` → unchanged, SSO cookie JWT → `Authorization: Bearer` (a JWT can never resolve admin on MCP), trusted-proxy identity headers → nothing forwardable (the sidecar's own 401 is surfaced). The sidecar re-resolves identity from the forwarded credential against the same registry store, so D15 ACLs ∪ D16 selections, passwords/unlocks (per-caller scoping via forwarded client IP), and the ★ memory binding apply exactly as for a native MCP client — the tab exercises the real MCP path, not an in-process shortcut. Tool-level failures (`isError` results and JSON-RPC errors) render as the tool's own error text; transport failures (sidecar unreachable / rejected credential / non-JSON) are 502/504 with the endpoint named. New REST surface: `GET /api/inspector/tools` (`{"endpoint", "session_credential", "tools"}` — never the credential itself) and `POST /api/inspector/call` (`{"name", "arguments"}` → `{"ok", "tool", "duration_ms", "result", "error"}`); both are authenticated-only (never in `_PUBLIC_ENDPOINT_NAMES`). Env (read per request): `RAG_INSPECTOR_MCP_URL` (default `http://127.0.0.1:9090/mcp` — the chart's sidecar topology; no chart changes needed) and `RAG_INSPECTOR_TIMEOUT_S` (default 300 — tool calls embed and search). See `documentation/MCP.md` § 5.
- Covered by 16 tests in `tests/security/test_inspector.py` (loopback MCP-stub harness that records forwarded headers: catalog passthrough + credential chip labels for key/none sessions, the full forwarding matrix incl. Bearer/forwarded/cookie re-envelope, proxy-identity no-forward and D19 order preservation + duplicate collapse, `X-RAG-Api-Key` never leaked by name, tool-error and JSON-RPC-error → `ok:false` with pass-through detail, empty-arguments → `{}`, body validation 400s, keyed-sidecar 401 → 502 with guidance, unreachable sidecar → 502, non-JSON response → 502, per-request timeout env fallback, open-sidecar anonymous round trip).

### Added (D26 — read-only dataset grants: every grant carries an `rw`/`ro` mode)

- **Read-only dataset grants (fleet decision D26, ratified 2026-10): every D15 dataset grant now carries a mode — `rw` (the default) or `ro` — so an operator can hand out a dataset for reading without also handing over its write path, which until now travelled inseparably with every grant.** Three wire forms carry the mode: the D17 overlay `clients.json`, whose `datasets` elements are now EITHER a plain string (`"reports"` = rw — existing files unchanged) OR an object `{"name": "reports", "mode": "ro"}`; the env ACL, whose new token form `name:ds1:ro,ds2:rw,ds3` grants per-dataset modes (the token after the second colon pair is `ro`/`rw`; a bare token = rw; the legacy `name:ds1,ds2` form means rw everywhere) with malformed entries still raising `ClientConfigError` at import — the same fail-loud rule as before; and the admin REST PATCH body, which accepts strings or `{name, mode}` objects and reports the normalized grants. **The ro gate — read unchanged, write gated:** the read surfaces (list, read, search, unlock, select, ★-bind) behave exactly as before for ro datasets, while every WRITE surface now requires an rw-mode grant: MCP `add_memory` / `delete_memory` / `forget_session` / `dataset_add_documents` / `dataset_delete_documents` / `dataset_replace_document`; REST `POST /api/datasets/{name}/documents` / `/files` / `/batch-files` / `/batch-urls` and `DELETE /api/datasets/{name}/documents/{doc_id}`; plus the dataset-manage surfaces already restricted to `*`/owner-or-admin (PATCH/DELETE the dataset, the public toggles). Admin identities — and store-off/identity-less deployments — are exempt (byte-identical default). **Globals are read-only by default (fleet-owner ruling):** a 🌐 public dataset (`public: true` in meta.json) is now INCLUDED for every authenticated registry/SSO identity — no checkbox needed — but at mode ro: every key can list, read and search it, only the creator, an explicit `rw` grant, or an admin can write it; self-selecting a global records ro and deselecting still excludes it — a deliberate revision of the D16 "public = availability, not inclusion" ruling for INCLUSION (the D16 selection store still works and the `RAG_ACCESS_DENY_SELECT` denylist still blocks selection outright). **The one-writable-memory-dataset invariant is unchanged**, and `set_memory_dataset` (the ★ binding) now REFUSES a dataset the identity can only reach ro ("…read-only for your key — bind a dataset you can write"); the single-binding resolution order is untouched (header → ★ → `RAG_MEMORY_DEFAULT` → `MEMORY_DATASET`). **Precedence — the STRONGEST restriction wins across sources:** env ACL rw ∪ overlay ro ⇒ ro; env ro ∪ overlay rw ⇒ ro; `*` behaves as rw-all unless a `*:ro` env token or an overlay `{"name": "*", "mode": "ro"}` downgrades it; an explicit per-dataset ro in ANY source overrides a `*` rw; exclusions (deselect) still hide a dataset entirely. Backward-compat: plain-string grants, the legacy ACL form and mode-less overlay files all mean rw, so deployments that never touch modes are byte-identical, and **no new env var is introduced** — modes ride `RAG_DATASET_ACLS` and the overlay. Fail-closed: a write against an ro dataset is refused, never degraded. The Admin tab's User keys grants editor is now a searchable checkbox dropdown per key — one row per dataset with ro/rw toggles, 🌐 global and 🔒 password badges, and a pinned "All datasets (*)" row (mint form unchanged). See `tests/security/test_grant_modes.py`.

### Added (`get_dataset_file_bytes` MCP tool — size-capped base64 bytes, the DSH inline-image fix)

- **New MCP tool `get_dataset_file_bytes(dataset_name, file_path, password?)` (the 20th tool) — returns ONE dataset file's raw bytes as base64 (JSON: `{dataset, file, size_bytes, type, mime_type, encoding: "base64", data}`).** The companion to `get_dataset_files` (which lists files and returns metadata + a download URL for binaries but never the bytes themselves): call `get_dataset_files` / `search_dataset` first to learn the path, then this to fetch the actual bytes. Purpose: let an MCP client (e.g. a coding-agent sandbox) decode the payload locally and render dataset media inline via its own authenticated file API — the edge SSO gate (oauth2-proxy/authservice on the shared ezaf-gateway) 302s cross-site `<img>` subresource fetches from non-browser clients regardless of the app's own `?token=` HMAC, so signed-URL markdown images are display-dead outside a top-level browser navigation; base64 through the already-authenticated MCP channel is the self-serve fix (no platform ticket, no client changes). Guard chain identical to `get_dataset_files`: D15 dataset ACL (denied before any existence check — no oracle) → dataset existence → password gate (P2 word-identical "Incorrect password" wording; a correct password also caches the unlock) → traversal-safe path resolution (`resolve()` + `relative_to(files_dir)`) → size cap `MCP_FILE_BYTES_MAX` (env, default 256 KiB, floor 1024; enough for `*_preprocessed` image previews at 50–200 KB, too small to move bulk media — an over-cap file refuses with a ToolError naming the cap and pointing at the REST download URL, never a silent truncation). MIME from `mimetypes.guess_type`; file type from the shared `_classify_file`. Runs offloaded in the MCP thread pool like every other tool. Bounded by design: one response ≤ ~341 KB of base64, keeping multimodal RAG responses inside context budgets.
- Covered by 11 new tests in `tests/security/test_get_dataset_file_bytes.py` (byte round-trip + metadata shape, JPEG magic bytes, over-cap refusal with the fallback hint, `MCP_FILE_BYTES_MAX` env override in both directions, exactly-at-cap boundary, the 1024 floor, traversal refusals + the legal-on-Linux `..\` filename nuance, missing file / missing dataset messages, D15 ACL denial without an existence oracle, password gate parity + successful unlock).

### Added (D25 — SSO self-mint: the identity mints its own long-lived key)

- **SSO self-mint (fleet decision D25, 2026-10): with `RAG_ACCESS_SELF_MINT` truthy (read per request — flip without a restart), an SSO-authenticated identity may mint — and deliberately rotate — a long-lived API key for ITS OWN registry identity from the Access page, no admin round-trip.** The bridge between the D17 admin-mint panel and SSO sign-in: D21 made JWT-only sign-in work (a verified realm token resolves to the user's fail-closed registry identity), but the long-lived credential those clients paste once still required the D17 admin panel — D25 closes the loop so a JWT-only user self-serves their first key and every rotation after it. Accepted sources are exactly the SSO ones — a verified D21 Bearer JWT, a D22 SSO session cookie, or a D24 trusted-proxy identity header; an API-key-authenticated caller is ALWAYS 403 (the D17 invariant stands: a registry key can never mint — a key is never a path to another key). The hard guarantees: the minted key carries EXACTLY the identity's existing access — self-mint never creates or widens dataset grants (the key name comes from the verified identity, never user input, so nobody mints for someone else); env-authoritative names (`RAG_API_KEY_CLIENTS`) and `blocked: true` overlay entries are refused; the key is shown exactly once (the D17 copy-once discipline; every other surface masks it) and rotation kills the old key immediately. New REST surface: `GET /api/access/key` — the owner-safe view (`{"enabled", "source": "jwt"|"proxy-identity", "identity", "has_key", "key_masked", "datasets", "created", "oidc", "blocked"}`; never the full key) — and `POST /api/access/mint-key` (body optional `{"rotate": true}`) returning the FULL key exactly once (`{"status", "name", "key", "rotated", "created", "message"}`; 409 when a key exists without `rotate`). The whoami (`GET /api/oidc-session`) authenticated shape's `flags` gains `"self_mint": bool` so the Access page renders the panel without a second probe; the anonymous whoami shape stays exactly `{"authenticated": false}`. Chart wiring (all three charts): `security.accessSelfMint` (bool, default `false`) → `RAG_ACCESS_SELF_MINT: "true"` rendered ONLY when true — the default render is byte-identical — placed with the D16 access-store keys in the ConfigMap; values-examples ship a commented `accessSelfMint: true` line in the g2 (pairs with the central ezaf-gateway SSO, `trustProxyIdentity: true`) and hosted-trial (pairs with oauth2-proxy) profiles. Enabling only makes sense when `security.oidc.enabled` (or `trustProxyIdentity` on G2) is on — there is no SSO identity to mint for otherwise. Default unset = byte-identical behaviour: the mint endpoint 409s and `flags.self_mint` reads false.
- Covered by 49 new tests in `tests/security/test_self_mint.py` (registry unit matrix — self-mint never widens grants, env-authoritative and blocked-name refusals, rotation kills the old key; REST guard matrix — knob-off 409, key-authenticated 403, SSO mint + rotate with grants preserved end-to-end, env-authoritative refusal, proxy-identity source; the whoami `flags.self_mint` signal incl. the unchanged anonymous shape; and the masked-view contract on `GET /api/access/key`).

### Added (D23 backend — dataset ownership, read-only stats, whoami flags, HTML auth gate)

- **Dataset ownership (D23): CREATE stamps `created_by` into the dataset's `meta.json`, DELETE is owner-or-admin, and the public flag gains a creator path (2026-10).** At `POST /api/datasets` the handler passes the CURRENT request identity to `DatasetManager.create_dataset(created_by=…)`: a registry/JWT/SSO identity stamps its NAME, an ADMIN identity stamps `admin` (admins act as the deployment), the D20 anonymous fallback (and any identity-less legacy call) stamps `anonymous` — a name the registry's own regex can never mint, so the stamp can never collide with a real key identity. The stamp rides the EXISTING atomic `_write_meta` path (same file, same schema — nothing else in meta.json is touched). `DELETE /api/datasets/{name}` now runs an ownership gate BEFORE the password gate (`_identity_may_manage_dataset`): only the identity whose name equals the stamp, or an admin, may delete — everyone else gets 403 `Dataset '<name>' is owned by '<created_by>' — only its creator or an admin can delete it.`; a dataset whose meta carries NO `created_by` (pre-D23, never backfilled) is ADMIN-ONLY with its own refusal text, and a corrupt/unreadable meta reads as no-creator (fail-closed — a corrupt read can never widen a non-admin's powers). The password gate stays layered AFTER (the 403 leaks nothing about protection state; owners still need the password or an unlock — ownership is NOT a password bypass). Public toggle: the admin route (`POST /api/admin/datasets/{name}/public`, unreachable for client keys) is joined by a parallel CREATOR route `POST /api/datasets/{name}/public` — a non-admin identity may publish/unpublish ONLY a dataset it created; non-creators and pre-D23 datasets 403; the password-protected-never-public rule (409) is enforced underneath unchanged. Listing stamps: `_annotate_public` (both catalog and plain listings) now also stamps `created_by` and `owned_by_me: true` (only when the current identity's name matches — admins/anonymous rows never claim ownership) via a new mtime/size-cached `clients_registry.created_by_dataset` read (the `is_public_dataset` pattern — one NFS read per stamp change, never per request).
- **Read-only `GET /api/stats` (D23) — the SPA stats tab's data source, public-schema JSON, identity-aware, poll-safe.** Shape: `{"datasets": {"total", "visible_to_you", "documents", "storage_bytes"}, "models": [{name, url, healthy}], "jobs": {"active_uploads", "recent_failures"}, "memory": {"dataset"}, "generated_at"}`. The dataset counts run the SAME `_rag_acl_filter_datasets` logic as the listing (visible = the caller's D16 world; admins see deployment-wide numbers; `total` is always deployment-wide so a caller can see how much is hidden); `storage_bytes` sums the visible datasets' `files/` trees. ZERO write operations and NO per-request model probes: model rows come from last-known state only (the periodic embedder-liveness snapshot + which optional models are configured, behind a 10s TTL cache — `/api/admin/connections` remains the only live prober); upload-job counters read the in-process tracker. Identity is resolved IN the endpoint (public endpoints skip the middleware's identity binding, exactly like the whoami) and re-bound so the executor-side filter reads it (the `_submit_with_context` contextvar discipline — a bare `run_in_executor` loses the contextvars). Anonymous callers get the same shape with an empty world and model health withheld — never an error. `api_stats` joins `_PUBLIC_ENDPOINT_NAMES`; `memory.dataset` is the caller's fail-soft ★ binding (`access_store.memory_dataset_for`), identity-scoped only.
- **Whoami flags (D23): the authenticated `/api/oidc-session` shape gains `is_admin` and snake_case `flags` — `{"can_create_datasets", "sso_enabled", "memory_dataset"}`.** `can_create_datasets` mirrors the middleware's `POST /api/datasets` rule (registry unconfigured, or the `*` grant, or admin); `sso_enabled` reports the D22 flow's configured state; `memory_dataset` is the caller's effective ★ binding or null (same source the MCP memory tools use). The ANONYMOUS shape stays EXACTLY `{"authenticated": false}` — no new keys — and the hard rule stands: an OPAQUE admin key presented still reads the anonymous shape (a JWT never resolves admin, so `is_admin: true` is structurally unreachable through this endpoint).
- **`RAG_SSO_GATE` (env, read per request): when truthy (`1`/`true`/`yes`) the HTML pages `/`, `/manage`, `/access` require a presented credential — no API key header, no forwarded JWT envelope, no SSO cookie → a minimal inline 401 "Sign in required" page (a tiny CONSTANT string, not a template; links `/oauth/login` only when the SSO flow is configured). Any presented credential keeps today's page behaviour (the gate is a sign-in REQUIREMENT, not a resolution — the handlers still govern what the page shows). Health/probes, the `/oauth/*` flow and media serving are exempt by construction. Env absent/falsy = byte-identical public pages.**
- Covered by 42 new tests in `tests/security/test_d23_ownership.py` (create-stamp per identity kind incl. JWT, owner/other/admin delete matrix with the exact 403 wording, pre-D23 admin-only rule, ownership-before-password-gate ordering, creator-vs-non-creator public toggle + admin bypass + 409 guard, listing `created_by`/`owned_by_me` stamps on plain and catalog listings, stats shape/identity-filtering/admin-wide/models-last-known-health/job-counters/memory-binding, whoami flags incl. the admin-key anonymity rule and exact anonymous shape, gate off=byte-identical / on=401 / credential-pass / SSO-cookie-pass / exempt routes / SSO-link presence, and the creator-name + gate unit matrices). The full_pipeline create-endpoint stubs gained the pass-through `created_by` parameter (no behaviour change).

### Added (the identity-gated unified frontend — decision D23, with the D22 SSO backport to the base charts)

- **The three HTML pages become ONE identity-gated shell: `RAG_SSO_GATE=true` (env, read per request — flip without a restart) requires an authenticated identity for `/`, `/manage` and `/access`, and the homepage re-glasses into a four-tab app — Datasets / Access / Admin / Stats (2026-10).** Anonymous visitors get a minimal 401 "Sign in required" page (with a link to `/oauth/login` when browser SSO is enabled); probes/health, the `/oauth/*` flow itself and media bytes stay exempt; absent/falsy = byte-identical current public-pages behavior. The tab map: **Datasets** (the existing homepage workspace, identity-scoped), **Access** (the /access page absorbed — per-identity dataset checkboxes, unlock/TTL panel, ★ memory binding), **Admin** (the operator dashboard absorbed, rendered only when the whoami says `is_admin`), **Stats** (read-only for everyone). Sign-in flow: the SSO button first (it probes the whoami — an inert D22 deployment never shows it), the API-key paste fallback, and the embedded admin key used ONLY in the key-unconfigured legacy mode. **The 8 ratified semantics** (fleet decision D23): (1) the gate comes first — SSO + admin keys are the accepted credentials (session cookie / Bearer JWT / API key); (2) the admin mints named keys — the D17 User keys panel stays the onboarding path, now inside the Admin tab; (3) users see only their datasets, including globals — listings stay identity-filtered (D15/D16) and a creator-published global dataset appears in everyone's world; (4) a per-user homepage with memory ★ + TTL unlocks — D16 bindings and per-identity unlock TTLs work unchanged inside the shell; (5) admin full power — all datasets, user management, delete anything; (6) creator-owned delete — creation stamps `created_by` in the dataset's `meta.json` (identity name; admin-key creators stamp `admin`), DELETE is owner-or-admin on REST and MCP identically, and pre-D23 datasets (no recorded creator) are admin-delete-only — ownership is never backfilled; (7) creator publish-global — a creator may toggle their own dataset public (availability semantics), non-creators are denied, and pre-D23 datasets can be made global only by an admin; (8) the Stats tab is read-only for everyone. New API surface: `GET /api/stats` — a read-only, identity-filtered summary (`{"datasets": {"total", "visible_to_you", "documents", "storage_bytes"}, "models": [...], "jobs": {"active_uploads", "recent_failures"}, "generated_at"}` — a user sees exactly their visible world (own + public), an admin the deployment; it never mutates anything); listing rows gain `created_by` + `owned_by_me`; the whoami (`GET /api/oidc-session`) gains `is_admin` + `flags: {"can_create_datasets", "sso_enabled", "memory_dataset"}` for authenticated callers while the anonymous shape stays exactly `{"authenticated": false}`. Chart wiring (all three charts): `security.ssoGate` (default `false`) → `RAG_SSO_GATE="true"` rendered into BOTH containers ONLY when `true` — the default render is byte-identical (helm-template-verified per tree); enabling ONLY makes sense when `security.oidc.enabled` or API keys are configured (an empty deployment gates to nothing); values-examples ship a commented `ssoGate: true` line in the g2 and hosted-trial profiles. **D22 backport note:** the D22 `security.oidc.sso` block had landed only in `helm-scale-large` — it is now replicated verbatim into `helm/` and `helm-scale-medium/` (values + both deployment containers), so all three trees carry D21+D22+D23 identically. Docs: README § Security hardening (`RAG_SSO_GATE` env row + the "identity-gated unified frontend" subsection), DEPLOYMENT.md (values row + § 5b "Identity-gated frontend" subsection), API.md § 1 (ownership rules, stats endpoint, whoami flags) + § 4.3 (owner-or-admin delete) + § 7 (`/api/stats` row), FEATURES.md § Security (D23 paragraph), MCP.md (one-line MCP-delete ownership-parity note).

### Added (browser SSO as a first-class flow — decision D22, the Open WebUI pattern)

- **The app is now an OIDC CLIENT: `GET /oauth/login` → realm → `GET /oauth/oidc/callback` plants an HttpOnly session cookie, and the `/access` page grows a "Sign in with SSO" button (2026-10).** No gateway configuration is needed (no `pass-access-token` dependency): the app itself runs the authorization-code flow — a CSRF `state` cookie (constant-time compared at the callback; mismatch never reaches the token endpoint), a form-POST code exchange, and token verification through the EXACT D21 machinery (RS256/JWKS, iss/aud/exp — no new trust). The session cookie (`HttpOnly`, `SameSite=Lax`, `Secure` on https, max-age capped by the token's own `exp`) is one more presented-credential envelope at the LOWEST priority — an explicit `X-API-Key` always wins, and the cookie participates only in the fall-through paths (never delegation, never admin), so SSO sessions resolve through the identical fail-closed registry machinery: same identity as the user's minted key, zero datasets by default, `/api/admin/*` still admin-keys-only. The post-login redirect target rides INSIDE the state cookie and passes the open-redirect guard (`//…`, scheme-relative, and backslash forms are refused). New routes: `/oauth/login`, `/oauth/oidc/callback`, `/oauth/logout` — all PUBLIC paths that are INERT when SSO is unconfigured (404 without `RAG_OIDC_SSO_ENABLED` + client secret + redirect URI + the D21 issuer; a loud startup warning when the flag is set but the rest is missing; default render byte-identical). The whoami (`/api/oidc-session`) gains `source: "sso-cookie"` for cookie sessions. Discovery (`.well-known/openid-configuration`) is cached with a TTL + negative cache (the D21 JWKS pattern); env overrides exist for non-Keycloak IdPs. Chart wiring (all three charts): `security.oidc.sso.*` (`enabled` / `clientId: ua` / `clientSecret` or `clientExistingSecret`+`clientExistingSecretKey` / `redirectUri` / `providerUrl` (in-cluster, plain HTTP — the external issuer stays claim-compared only) / `scopes: openid profile email` / `cookieName: pcai-sso` / `cookieMaxAgeSeconds: 43200` / `cookieSecure: true`), rendered ONLY when `sso.enabled: true`. Setup script `scripts/configure-oidc-rag.sh` (the `configure_oidc.sh` recipe): registers `https://<endpoint>/oauth/oidc/callback` in the `ua` client's redirect URIs (idempotent) and prints the ready-to-paste values block. Covered by 8 new tests in `tests/security/test_oidc_identity.py` (inert-by-default 404s, login redirect + state cookie shape, callback happy path → cookie → whoami → SAME identity machinery, state-mismatch CSRF rejection with zero token-endpoint hits, bad-code fail-closed, cookie-lowest-priority envelope ordering, open-redirect guard, logout clears cookies).

### Added (browser SSO — automatic homepage sign-in, D21 follow-up)

- **The auth-proxy's forwarded OIDC access token (`X-Auth-Request-Access-Token`, the oauth2-proxy envelope) is now an accepted presented credential on BOTH surfaces, and the homepage signs SSO visitors in automatically (2026-10, D21 increment).** The envelope rule: the header is an ENVELOPE, not a trust grant — the JWT inside is still fully RS256-verified against the realm JWKS (`iss`/`aud`/`exp`), so a forged header gains nothing; the envelope carries the D19 source label `"forwarded"` (never `"x-api-key"`), so it can NEVER outrank an explicit delegated `X-API-Key` — with no X-API-Key present it resolves through the normal fall-through, which is exactly the browser case. The served homepage probes the new public whoami `GET /api/oidc-session` (`{authenticated, identity, source: "oidc", datasets[]}`; the identical anonymous shape on every failure mode — no credentials, invalid/expired/blocked JWT, OIDC disabled, and a presented ADMIN key all read `{"authenticated": false}`, so the endpoint is not an oracle and never reveals admin status) and renders a "Signed in as `<identity>`" banner when the proxy forwarded a valid token. **Escalation guard:** a request that itself presents a resolvable JWT gets the homepage WITHOUT the embedded `rag-api-key` meta tag — the page's auth header would otherwise outrank the forwarded JWT and silently escalate every SSO visitor to admin; visitors without a resolvable JWT (including forged ones) get today's embedded-key page byte-identically, and direct `index()` callers (the `/manage` fallback, tests) keep the historical behavior. No-key/no-JWT deployments are unchanged. Platform dependency: automatic sign-in requires the gateway to forward access tokens upstream (oauth2-proxy `pass_access_token`/`set_authorization_header` — platform-side config); without forwarding, MCP/REST clients keep the D21 `Authorization: Bearer` path and the browser keeps embedded-key mode. Covered by 6 new tests in `tests/security/test_oidc_identity.py` (envelope resolution + forged refusal, forwarded-vs-X-API-Key precedence both directions, the MCP scope-level envelope shape, the whoami matrix, and the meta-suppression guard).

### Added (OIDC JWT as a second registry credential — decision D21)

- **A verified Keycloak/UA-realm JWT presented as `Authorization: Bearer <jwt>` resolves to the SAME per-user registry identity as that user's minted API key (fleet decision D21, 2026-10).** Join key = identity name — the JWT claim `preferred_username` by default (`RAG_OIDC_IDENTITY_CLAIM`, fallback `sub`), optionally an explicit `"oidc": "<alias>"` field on an overlay client entry in `{DATA_PATH}/access/clients.json`. Verification is RS256 against the realm JWKS with `iss` / `aud` (as `azp`; default `"ua"`) / `exp` validated (clock-skew tolerance `RAG_OIDC_CLOCK_SKEW_SECONDS`, default 60) — **no OIDC discovery in v1**: the JWKS URL is `RAG_OIDC_JWKS_URL` or `<issuer>/protocol/openid-connect/certs`, cached and refreshed every `RAG_OIDC_JWKS_REFRESH_SECONDS` (3600), fetches bounded by `RAG_OIDC_FETCH_TIMEOUT_SECONDS` (3), observed identities remembered for `RAG_OIDC_OBSERVED_TTL` (86400). Ratified semantics, unchanged for existing users: (1) **API keys are unchanged** — sufficient alone, valid indefinitely, rotation via the /access mint panel; (2) **JWT-only sign-in WORKS** — the user gets a valid registry identity with ZERO datasets (fail-closed) and can self-select public datasets password-free, select password-protected ones with their password (saved per identity), and bind their ★ memory dataset (chart default `RAG_ACCESS_STORE=1`); (3) **JWT identities are NEVER admin** — not even when the realm token carries `groups: ["admin"]` (a UA-realm role, not a RAG grant); (4) **operator ACL grants apply to key and JWT alike** (same name); (5) **revoking/rotating a user's key never affects their JWT path and vice versa**; (6) **a `"blocked": true` overlay entry kills the JWT path (401)** while the key entry semantics stay as today; (7) **D19 delegation precedence is unchanged** — through the LLM gateway an explicit `X-API-Key` still outranks a co-forwarded `Authorization: Bearer`, and a JWT is honored as the delegated identity only when it arrives via `X-API-Key` in that mode; (8) **observed JWT-only users appear in `GET /api/admin/clients` as `{"source": "observed"}` entries** so admins can grant them without waiting for them to ask. Chart wiring (all three charts): new `security.oidc` values block (`enabled` false / `issuer` "" / `audience` "ua" / `identityClaim` "preferred_username" / `jwksUrl` "" / `jwksRefreshSeconds` 3600 / `observedTtl` 86400 / `fetchTimeoutSeconds` 3 / `clockSkewSeconds` 60) → the `RAG_OIDC_*` envs rendered into BOTH containers (REST + MCP resolve the same identities) ONLY when `oidc.enabled: true` — the default render is byte-identical to the pre-D21 chart; enabled-without-issuer still renders `RAG_OIDC_ENABLED` (the app warns loudly and fails closed — the env is never silently dropped). Issuer is REQUIRED when enabled (recommend the Keycloak realm URL pattern `https://keycloak.<your-domain>/realms/UA`); audience is the token's azp claim ("ua" on PCAI G2). All envs are read per request — flip or re-issue configuration without restart. values-examples ship a commented-out `oidc` block in both profiles (g2: app-level OIDC is the identity source since the ezaf-gateway applies SSO centrally; hosted-trial: oauth2-proxy at the edge is complementary — edge auth gates ingress, D21 binds app identity). Docs: README § Security hardening (env row + D21 subsection), MCP.md (JWT-only client note + config snippet — re-read the notebook secret per session, tokens rotate), API.md § 1 (Bearer JWT on `/api/*`; `/api/admin/*` stays admin-keys-only for JWT identities), DEPLOYMENT.md (values row + § 5b "OIDC identity" subsection), FEATURES.md § Security (dense paragraph).

### Changed (chart: HPA-calibrated app resource requests — scale charts)

- **App-container requests recalibrated for the HPA (2026-10) — supersedes the burst-to-limit app requests; limits unchanged everywhere.** The HPA's CPU Resource metric computes utilization against the REQUEST, so the request is the autoscaler's sensitivity dial, not just a scheduling reservation: the 1Gi/500m burst shape made the benchmarked N=100–250 load (7-day G2 peak 2.37 cores on `rag-api-server`) read 474 %+ utilization — any real traffic slammed the HPA to `maxReplicas` — while idle pods read ~3 % (no resolution at either end). `resources.app.requests` is now **4Gi / 2-cpu per container (large) and 4Gi / 1.5-cpu (medium)**, putting the 70 % target at ~1.4 / ~1.05 cores of sustained per-container CPU (interactive load, 0.2–0.5 cores, never triggers scale-up); memory covers the measured ~3.1 Gi busy peak (node-pressure eviction floor). Qdrant requests STAY burst-to-limit (4Gi / 1) — deliberately NOT the HPA signal (Qdrant is excluded from autoscaling). Updated in both scale charts' `values.yaml` defaults and every example/local values file — including the SE-G2 live shape's `cpu: 100m` request (the worst hair-trigger case: a 100 m request against a 4-cpu limit). SCALE.md §12 and its tables rewritten; the render contract moves to `tests/full_pipeline/test_autoscaling_render.py` (`test_default_app_requests_hpa_calibrated`). Deploy note: the next `helm upgrade` applies a requests-only change (rolling restart) — the large chart's defaults now reserve ~44.75 Gi / 19.6 cpu of requests at 4 replicas; size `maxReplicas` to the namespace quota.

### (4.3.1 cut — 2026-09-24: everything below ships in this release)


### Revised (public datasets are AVAILABILITY, not grant — user's checkbox set is authoritative)

- **Semantic correction to the public-datasets feature after live G2 feedback (2026-10).** The first cut folded `public` into the D15 grant path, which force-added public datasets to every minted key: pre-checked on /access, un-removable (`'x' is granted to your key by the admin` toast on deselect), and present in every listing whether wanted or not. The ratified model is: **public = availability** (any key may include it, password-free, no admin action) — **not inclusion**; the user's checked set IS their world. Changes: (1) the `public` auto-grant branch is REMOVED from `clients_registry.dataset_allowed` (public appears only via self-selection, and the anonymous D20 identity is unaffected by construction); (2) **exclusion store** — `access_store` gains an `excluded` list per identity with `exclusions_for()`; `deselect_dataset` now records an exclusion (including for operator-granted datasets) instead of being a no-op-with-refusal, `select_dataset` clears it on re-select (`source: "reincluded"`), and `dataset_allowed` composes `(operator ACL ∪ selections) − exclusions` — this deliberately REVISIONS the D16 'ACL is a floor / selections only widen' rule (fleet-owner ruling 2026-10: a user must be able to exclude even admin-granted datasets); (3) `/api/datasets?catalog=1` — the /access page's view: world ∪ public-available ∪ excluded (excluded rows stamped `excluded: true`, never pre-checked; `acl_granted` reports the standing grant underneath so re-inclusion is password-free) while plain API/MCP listings keep the world-only filter (unselected public datasets never force-enter a key's world); (4) the /access page drops the deselect refusal (unchecking always works, with a 🚫 excluded state marker) and the middleware treats `POST .../deselect` as fail-soft like `/select` (it can never widen access; re-deselect must not 403); (5) MCP `select_dataset`/`deselect_dataset` docstrings and messages updated to the revised semantics. Store files are backward-compatible (missing `excluded` key defaults to `[]`). Tests: `test_access_store.py` floor-pins updated + four new exclusion tests (grant-exclusion, re-select clearing, the full public lifecycle, store-off inert); `test_public_datasets.py` grant test inverted to pin availability (`dataset_allowed` False for a minted key until selected, `is_public_dataset` True). Admin identities are never affected by exclusions.
### Added (public-to-all-keys datasets — admin flag, every minted key granted)

- **Per-dataset `public` flag (feature: public-to-all-keys, 2026-10): a dataset stamped `public: true` in its meta.json is listable/readable/searchable by EVERY authenticated registry-client key (D15/D16/D17 identities) without an explicit grant or self-selection** — controlled from the manage page's dataset editor ("Public (all API keys)" checkbox + 🌐 badge on public datasets in both renderers). Guardrails, all enforced and render/unit-tested in `tests/security/test_public_datasets.py`: (1) ADMIN-ONLY toggle — the sole REST surface is `POST /api/admin/datasets/{name}/public` (middleware 403s client keys on `/api/admin/*`), and the generic `PATCH /api/datasets/{name}` now actively REJECTS a `public` key with 400 (it is client-reachable; a client must never publish — capabilities travel with the credential); (2) a password-protected dataset can NEVER be public — refused at write time (`set_public` → 409; remove the password first) AND at read time (`is_public_dataset` ignores the flag when a `password_hash` is present, so a hand-edited meta cannot publish); (3) the D20 anonymous fallback identity is NOT a minted key — public datasets stay invisible to it (fail-closed default preserved; name `__anonymous__` is unmintable by the registry's name regex); (4) recreated datasets come back private (the flag dies with the dataset dir). Implementation: `DatasetManager.set_public` (per-dataset meta lock + atomic write, same machinery as `set_password`), `clients_registry.is_public_dataset` (mtime/size-cached meta read — the `admin_registry` pattern; toggle takes effect on the next request from any replica via the shared RWX PVC, no restart) with the grant branch in `dataset_allowed` after the ACL/`*` checks, and the admin endpoint mapping manager errors to 404/409. Query-time only: no re-ingest, no RAG rebuild.
### Fixed (chart: EzUA app-catalog status — vendor labels on pod templates)

- **The app card showed "Unknown" in the EzUA catalog because no POD carried the vendor labels.** Live-cluster comparison on G2 (2026-10): every other catalog app's pods carry `hpe-ezua/type: vendor-service` (+ `hpe-ezua/app`), this chart's pods carried none — only its Service/Deployment OBJECTS were labeled (cluster policy + the earlier embed-batcher Service fix), and the catalog derives a card's status from labeled pods. Fix: the pod TEMPLATES of every long-running workload (API Deployment, Qdrant StatefulSet, Redis + embed-batcher on the scale charts, all three charts) now render `hpe-ezua/type: vendor-service` + `hpe-ezua/app: {{ .Chart.Name }}`. Two hard bars, both render-tested in `tests/full_pipeline/test_vendor_pod_labels_render.py`: (1) the keys NEVER enter `spec.selector.matchLabels` (immutable — would break every subsequent upgrade), (2) CRON pods (watched-sources/backup jobs) stay UNLABELED with an in-template comment — labeled pods are scheduler-stamped at every admission by the platform vendor policy and become undeletable on pod update (the G2 2026-09-24 incident; `test_kyverno_vendor_labels_render.py` pins the policy's Deployment/Service-only match). The S3 watched-sources CronJob was NOT the cause — its Jobs complete and it carries no vendor labels by design.
### Added (chart: opt-in HPA for the API Deployment — scale charts)

- **`autoscaling.enabled` (default `false`) renders an autoscaling/v2 HPA for the API Deployment in the scale charts** (`templates/hpa.yaml`; medium defaults min 2 / max 6, large min 2 / max 8, CPU target 70 %, 300 s scale-down stabilization — all overridable via the new `autoscaling.*` values block). The HPA scales ONLY the API Deployment: the Qdrant StatefulSet (shard topology + per-replica PVCs) and the embed-batcher singleton (`replicas: 1` by design) are never autoscaled, and the base chart gains no autoscaling (its in-process unlock cache is not multi-replica safe). While enabled the Deployment renders NO `spec.replicas` — the HPA owns the count and `helm upgrade` can no longer reset it (the classic helm/HPA fight); disabled renders byte-path unchanged (`replicaCount`). `minReplicas` doubles as the HA floor (1 replica is not HA). Requires metrics-server on the cluster for resource metrics. Covered by `tests/full_pipeline/test_autoscaling_render.py` (default/enabled/override render contracts across the charts; helm-binary skip conventions).

### Changed (chart: burst-to-limit requests for API pods + Qdrant — scale charts)

- **Scale-chart resource requests dropped to burst-to-limit; limits unchanged.** `resources.app.requests` is now 1Gi/500m per container (was 4Gi/2 large, 2.5Gi/1.5 medium) and `resources.qdrant.requests` is 4Gi/1 per replica (was 16Gi/4 large, 10Gi/3 medium); limits are untouched (app 8Gi + 3/4 cpu, Qdrant 20/32Gi + 6/8 cpu). Idle replicas return most of their reserved headroom to the cluster and HPA scale-up schedules against real, not worst-case, capacity — with the new defaults both scale charts' total requests sit at or below the base chart's. Trade-off to watch: a Qdrant pod whose working set far exceeds its request is a node-pressure eviction candidate. SCALE.md's per-component and totals tables are recomputed (the published large-chart totals also carried stale arithmetic — now reconciled with the per-component rows).

### Changed (chart: model/S3/Redis keys are SECRET-FIRST + sticky)

- **Model-keys Secret sourcing inverted to secret-first (all three charts).** `modelSecrets.*ApiKey`, `s3.accessKeyId`/`secretAccessKey` and `redis.password` in `templates/secret.yaml` previously rendered VERBATIM from values on every upgrade — editing the values silently overwrote the Secret (and a `kubectl edit secret` was silently reverted by the next upgrade). Now the value already stored in `<deployment.name>-model-keys` WINS on every upgrade (`lookup`-reuse, the same precedence the REST keys already had); the values entries SEED the keys on first install (or after the Secret is deleted) and nothing is ever auto-generated (an empty value keeps each key's documented fallback — boto3 default chain for S3, unauthenticated Redis). Consequences: out-of-band rotations (`kubectl edit secret`) are preserved across upgrades and hot-reload live (~1s kubelet mount refresh + ≤15s `CONFIG_DIR` watcher rebuild, no rollout — verified the loader overwrites env and rebuilds models); values edits to already-seeded keys are inert, with the documented reseed path = delete the Secret, then upgrade (brief `CreateContainerConfigError` window). All consumers (deployment envFrom + `/etc/rag/secrets` mount, embed-batcher, backup/watched-sources cronjobs, redis) consume the same key names — no template changes needed there. Covered by `tests/full_pipeline/test_model_keys_seed_render.py` (12 render assertions: values seed verbatim, unset→empty (never generated), `existingSecret` REST suppression unchanged, seed-render determinism) plus the full render suites (378 passed).

### Fixed (post-launch UX, the seeded-grant case)

- **Fail-closed default for unconfigured deployments (fleet decision D20, ratified 2026-09-24).** The historical default — a deployment with NO `RAG_API_KEY` and no registry runs fully OPEN (unauthenticated listing/reads/admin) — is replaced by a fail-closed posture with exactly one backwards-compatible carve-out: an unauthenticated request binds an **anonymous registry-client identity** whose ONLY grant is the deployment's memory dataset (`MEMORY_DATASET` env, when set). Effects: `list_datasets` shows only the memory dataset (empty when unset), dataset paths 403 (401 at the password gate for the memory dataset itself), `/api/admin/*` 403, dataset creation 403 — while the memory tools keep working exactly as before via `MEMORY_DATASET` + `RAG_MEMORY_PASSWORD` (the password env is now the LAST fallback in `_resolve_memory_password`, completing the env-only single-user setup path). Public surfaces unchanged: `/`, `/manage`, `/access`, `/healthz`, `/readyz`, metrics, and self-authorizing media/staged serving (the anon check sits AFTER the public-path exemption — media serving's own password/token gate is untouched). With ANY key configured (REST, MCP keyset, registry, overlay) the normal resolution governs instead — the anon branch fires only when nothing at all is configured. MCP mirrors the posture: the middleware binds the same anonymous identity when no keys are configured; with an MCP keyset present, the presented key resolves (admin) and the gate enforces as before. Existing deployments are unaffected: any configured key (chart-managed or `existingSecret`) keeps full behavior. Covered by updated/new tests: the MCP middleware contract (anon binding with/without `MEMORY_DATASET`, MCP-keyset resolution, wrong-key 401), and the REST fail-closed shape end-to-end (memory-only listing, 403s, password-gated memory access, admin 403, public pages).

- **Delegation precedence (fleet decision D19) — per-key delegation behind an LLM gateway now works.** The PCAI LLM gateway authenticates ITSELF upstream with an admin token (`Authorization: Bearer <platform-token>`) AND forwards the caller's delegated key via a credential override (`X-API-Key: <user key>`). `resolve_presented` checked admin keys FIRST over ALL presented candidates, so the co-forwarded admin token escalated EVERY gateway request to admin — the delegated per-user identity was structurally unreachable (unfiltered listings, no ★ binding, no password sidecar; memory tools dead through the gateway even with everything else correct). Fix: header-source-aware resolution — `presented_keys_with_source()` pairs each candidate with the header that presented it, and when an `X-API-Key` candidate is present it WINS over a co-forwarded `Authorization: Bearer` (the explicit `X-API-Key` is the caller's DELEGATED identity; `Authorization` is transport/platform auth). De-escalation-only by construction: an admin-token holder can narrow itself with an X-API-Key (it could use that client key directly anyway), and an unknown X-API-Key can never escalate to the riding admin token (verified by test). Wired in BOTH middlewares (MCP `_RagClientAuthMiddleware` via the new `presented_keys_with_source`; REST middleware now collects `(key, source)` pairs across `X-RAG-Api-Key`/`X-API-Key`/`Authorization: Bearer`). Legacy single-header behavior is byte-identical (no source list → historical admin-first order, pinned by test). Covered by 5 new tests in `test_admin_registry.py` incl. the full gateway topology end-to-end (admin Bearer + delegated X-API-Key → andrew's isolated listing; memory dataset + password both resolved).

- **`list_datasets` isolation ruling (2026-09-24, reverses the D16 discovery-mode flip).** A registry key's listing shows ONLY its effective datasets — operator grants ∪ self-selections — on BOTH surfaces (REST `_rag_acl_filter_datasets` and the MCP `list_datasets` filter now compute the same D16 union; the "show all names for discovery" behaviour is removed). Access isolation is the design: a listing never surfaces names the key cannot use; users learn dataset names from their grants/admin. The per-dataset `acl_granted` stamp (the page's ✓ granted pre-check) and all tool-level union gates are unchanged. Docs updated (README, API.md, MCP.md incl. the tool table).
- **g2 values: no-expiry unlocks enabled (`rag.unlockMaxTtl: 0`).** The /access page's "No expiry (0)" lease option is now selectable on this deployment (until an explicit Lock; MCP `ttl=0` lasts until pod restart) — for a personal memory dataset's ad-hoc REST browsing. Note: the memory-seamless path remains the saved-password sidecar (a browser lease never reaches the MCP per-process cache); the endless lease is for convenience, not the memory mechanism.

- **ACL-granted datasets could not record their password ("invisibly selected") — the memory-binding gap on admin-seeded grants.** A user whose memory dataset was seeded by the admin (mint/grant via the User keys panel — comma-separated dataset list) hit a dead end: the row showed "✓ selected" (the grant), but selecting it was a silent no-op that saved NO password, so the ★ memory binding resolved the dataset while every memory call still demanded a password. Datasets NOT in the admin seed worked fine — which made the bug look like "it's already there but broken". Fix, both sides: (a) `select_dataset` on an ACL-granted PROTECTED dataset with the correct password now saves a password-only sidecar entry (`source: "acl+pw"`) — the grant stays authoritative for access (deselecting the sidecar never revokes it), and the memory tools resolve the password from it (REST + MCP responses say "Password saved … memory tools need no password now"); (b) the `/access` page PRE-CHECKS granted rows (the listing stamps `acl_granted` per dataset — "✓ granted" vs "✓ selected"), and a granted+locked protected row shows **"Add password…"** (the select form, labelled "saved for your key — password-free reads & memory") instead of a confusing repeat "Select…"; unchecking a granted row is refused with a pointer to User keys (a grant is not self-removable). Covered by 5 new tests in `test_access_store.py` (sidecar save/removal, no-password-still-minimal, verify_and_select pass-through, and the end-to-end ★-binding-resolves-password shape) — the user's exact seeded-grant scenario verified end to end (mint → listing pre-check → password → ★ → MCP resolution).

### Added

- **Admin key registry — mint and grant per-user keys from the /access page (fleet decision D17, rides the D16 knob).** The loop-closer: an ADMIN key on `/access` now gets a "User keys" panel — mint a per-user key for a name (the generated key is shown ONCE with a copy button; every other surface masks it to a `0HeC9a…` prefix), set/replace their dataset grants via a checkbox-style comma list (`*` = all), rotate a key (the old one dies immediately), and revoke — all against a file-backed overlay at `{DATA_PATH}/access/clients.json` (0600, atomic temp+replace under the cross-process fcntl lock, mtime-cached reads — the pod cannot write env, so the overlay merges: effective registry = `RAG_API_KEY_CLIENTS` env ∪ overlay, env authoritative on key conflicts, ACLs UNIONED per name so neither source can silently revoke the other). Surfaces: `GET/POST /api/admin/clients`, `PATCH/DELETE /api/admin/clients/{name}` — admin-key-only by construction (the D15 middleware denies `/api/admin/*` to registry keys; `_require_admin_identity` re-checks) and 409 when the overlay is off. `registry_configured()` now counts the overlay: an admin key resolves its identity even on a fresh deployment with an empty overlay (the mint panel needs it). The page probes `GET /api/admin/clients` once after sign-in — 200 renders the panel, 403 keeps the personal view (a registry key never sees it). Grants apply on the next request (no restart, the env-var convention). Key generation: `secrets.token_urlsafe(18)`; custom keys allowed for rotation (≥8 chars, no `:`/`;`). **Default (overlay off / `RAG_ACCESS_STORE` off): byte-identical — the module is inert.** Covered by `tests/security/test_admin_registry.py` (17 tests: copy-once masking, rotation invalidates the old key, name/dataset/key validation, env-authority on conflicts, env∪overlay ACL unions, corrupt-file degradation to env-only, and the full REST stack: admin mints → minted key authenticates + is denied the admin surface, registry key cannot mint, grant-then-revoke key lifecycle, env-client revoke refused with the pointer to the env, overlay-off 409s, validation errors).
- **Chart wiring for the D16 access store, the memory default, and the unlock TTL bound (all three charts).** `security.accessStore` → `RAG_ACCESS_STORE` (gated rendering — the default render carries NO key, byte-identical, pinned by a pruned-template comparison test), `security.accessDenySelect` → `RAG_ACCESS_DENY_SELECT` and `security.memoryDefault` → `RAG_MEMORY_DEFAULT` (both rendered only when set — empty values render nothing), and `rag.unlockMaxTtl` → `RAG_UNLOCK_MAX_TTL` (always rendered; the chart default equals the built-in default 86400 so behaviour is unchanged). The helm zero-value trap is handled explicitly: `unlockMaxTtl: 0` (the no-expiry opt-in) renders `"0"`, NOT the default — `| default 86400` treats 0 as empty, so the template keys off `hasKey` instead (caught by the render test before it could ship). Covered by `tests/full_pipeline/test_access_store_render.py` (15 render assertions across helm / helm-scale-medium / helm-scale-large: unconditional TTL render + value tracking incl. 0, access-store gating both ways, denylist/memory-default set-vs-unset, and the byte-identical default render); all example values files verified to still render unchanged.
- **Self-service dataset selection + per-identity access store (feature: the /access checkbox model — fleet decision D16, OPT-IN via `RAG_ACCESS_STORE=1`).** The ratified evolution of D15: instead of operator-only grants, a registry-key user grows their own dataset set — any authenticated key now SEES all dataset names (discovery: names only, never content) and SELECTS the ones it wants; a public dataset is a free checkbox, a password-protected one demands its correct password AS PROOF, and that password is then SAVED per identity so every REST and MCP call works without sending it again. Effective access = **operator ACL ∪ selections** (the ACL is a guaranteed floor — deselect removes only self-added widening; `RAG_ACCESS_DENY_SELECT="ds1,ds2"` datasets refuse selection outright; the admin surface and dataset creation stay D15-gated). Core: `utils/access_store.py` (stdlib-only) — one JSON per identity under `{DATA_PATH}/access/<name>.json` (shared RWX PVC, 0600, atomic temp+replace under the cross-process fcntl lock, mtime-cached reads, per-path writer lock so in-process threads serialize before flock). Surfaces: the `/access` page gains a per-dataset checkbox column with an inline password form (protected selection), a "✓ selected" state chip, and the ★ star becoming a SERVER-side per-key binding when the store is on (localStorage stays the store-off fallback); four REST endpoints (`GET /api/access/selections` — password-free by construction, `POST /api/datasets/{name}/select` — deliberately EXEMPT from the per-dataset ACL middleware pre-check since it is how access is gained, `POST /api/datasets/{name}/deselect`, `POST /api/access/memory-dataset`); three MCP tools (`select_dataset`, `deselect_dataset`, `set_memory_dataset`, 16→19); `list_datasets` (both servers) flips to discovery mode with the store on (all names + `[selected]` marks, honest "shown for discovery only" note). The saved selection password rides the existing D10 unlock machinery: MCP `_is_unlocked` and REST `_require_dataset_password` fall back to it (identity-scoped — a key can only ever read its own store), so a selected protected dataset IS unlocked for that key. Memory resolution order becomes: explicit arg → request header → the caller's saved ★ binding → `MEMORY_DATASET` env (with `RAG_MEMORY_DEFAULT` as an optional deployment-wide fallback) — **opencode can now drop `RAG_MEMORY_DATASET` / `RAG_MEMORY_PASSWORD` entirely**: paste the API key once, select your memory dataset (with its password, once), star it. Store off (default): byte-identical D15 behaviour everywhere (pinned by tests: ACL-filtered listings, fail-closed gates, selection endpoints 409). Covered by `tests/security/test_access_store.py` (29 tests: store mechanics incl. concurrent-writer serialization + corrupt-file recovery + hostile-identity-name rejection, denylist enforcement, union/floor semantics, memory binding round-trip + accessibility fail-soft, MCP gate union + tool flow end-to-end + saved-password unlock satisfaction + unchanged env fallback, and the full REST stack: discovery listing, select-no-body/select-wrong-password/select-right-password, unselected-still-403, password-free selections endpoint, deselect revocation, admin refusal).
- **`/access` page — the per-user key-holder's view (Phase 1 of the access-management plan).** A new public HTML page (like `/` and `/manage`; the page IS its own auth boundary) where a user pastes **their own** API key (sessionStorage, optional "remember on this device" in localStorage) and manages their personal access: their ACL-filtered dataset list (with the honest "n hidden by access policy" note), per-dataset unlock with a TTL selector (30 min / 1 h / 6 h / 24 h default / **No expiry (0)** — the 0 option is meaningful only on deployments that opt in via `RAG_UNLOCK_MAX_TTL=0`, see below), one-click Lock (revocation), and a ★ "use as memory dataset" marker persisted client-side (`localStorage['rag-memory-dataset']`; client-side preference this release — server-side memory-dataset binding arrives with Phase 2). The server deliberately injects NO key meta tag into this page (unlike `/`, which embeds the deployment key for its operator context): under D15 the page is used with per-user registry keys, and injecting the deployment key would leak admin credentials onto a public page. Dataset passwords are never stored by the page. Covered by `tests/security/test_access_page.py` (public under auth alongside `/` and `/manage`, no key material in the render, TTL-bound meta injection, graceful fallback when the template is missing).
- **Unlock TTL bounds via `RAG_UNLOCK_MAX_TTL` (default `86400` = the historical 24 h cap) with an explicit no-expiry opt-in.** Both unlock surfaces (REST `POST /api/datasets/{name}/unlock` and the MCP `unlock_dataset` tool) now clamp explicit TTLs to a configurable bound read per request (rotation without restart; malformed/negative values fall back to the default). `RAG_UNLOCK_MAX_TTL=0` opts the deployment into **no-expiry unlocks**: `ttl=0` caches the unlock with no deadline — REST: until `POST /api/datasets/{name}/lock` (Redis keys set without `ex`; in-memory entries use an infinity sentinel); MCP: until process restart, with the bounded-entry cache guard still applying under pressure (fail-soft — the caller re-unlocks). Bounded by default, opt-in to open: a no-expiry unlock holds a dataset's plaintext password in the unlock store indefinitely, so the knob is deliberately NOT enabled by default. The `/access` page reads the bound via `<meta name="rag-unlock-ttl-max">` so its TTL selector always matches the server. Covered by `tests/security/test_access_page.py` (default 24 h, per-call env reads, ttl=0 rejected by default on both surfaces, accepted under the opt-in, clamping, non-integer rejection, and lock-revokes-no-expiry end-to-end).
- **Contextual retrieval (feature: contextual retrieval — ingest-time LLM context injection; DECISIONS 2026-09, values-gated DISABLED by default).** For every chunk that carries real extracted text, one small LLM call — `rag.vlm`, the same text-capable ChatModel the caption path uses, **no new model role** — writes 1–2 sentences of document-level context, prepended to the chunk text as a visibly-labeled `[Document context]:` line BEFORE embedding (stage 0a½ in `aadd_to_vector_store`, right after `_preprocess_docs`, before the sub-batch loop — so the base embedding AND the text-only twins embed the contextualized text, and the BM25 lexical lane indexes it for free via `_bm25_indexable_text`). Three gate levels make "disabled by default" real: the chart knob `rag.contextual` → `RAG_CONTEXTUAL_DEFAULT` only stamps NEW datasets at create time (gated configmap rendering — a disabled deployment renders no config key and the default chart render is byte-identical across all three charts); the per-dataset `meta["contextual"]` flag (`create_dataset(contextual=…)` / `PATCH` allowlist, riding the existing caption-changed RAG-cache invalidation) gates the pipeline; and the module is a no-op without a VLM. Surfaces: a `contextual` checkbox on the dashboard's create form and dataset-detail flag row (with `<meta name="rag-contextual-default">` injected only when the deployment default is on), and `POST /api/admin/datasets/{name}/contextual-preview` — a LABELED ESTIMATE (live Qdrant count, ×2 for hybrid-capable collections since real-text chunks get context-carrying text twins, × the token math of one context call: shared preamble + chunk input + ~80 output tokens, plus the configured VLM name) shown as the UI confirm line next to the checkbox. Mechanics: the doc preamble (filename + `RAG_CONTEXTUAL_DIGEST_CHARS`, default 512, excerpt) is byte-stable per document and chunks are contextualized per document in producer order with the first call completed before its siblings fan out — vLLM/SGLang prefix caching absorbs the shared prefix; in-flight calls bounded by `RAG_CONTEXTUAL_CONCURRENCY` (default 8, ≤0 unbounded; the `MODEL_EMBED_MAX_CONCURRENCY` semaphore pattern). Skips: pure-media docs (no `_has_real_text` — a context line would newly count as real text and flip the twin gating; media docs already have the caption-twin path), `memory_kind`-tagged docs (memories stay verbatim), and twins; fail-open everywhere — any LLM error stores the plain chunk + a non-fatal ingest warning (the caption-skip discipline), never failing the ingest. Introspectability: every stored point carries `metadata.contextualized: bool`, and `meta.json` records `contextual` next to the embedder fingerprint — a later mode mismatch WARNS (never errors; mixed-embedding datasets are explicitly permitted per the decision; Recreate makes a dataset uniform). `DATASET_SCHEMA_VERSION` deliberately NOT bumped (no collection-shape change). **The honest enable story: affects NEW ingests only** — re-uploading existing files hits content-hash dedup (the context changes the embedding, not the file hash), so adopting existing content = Recreate, the existing flow. Covered by `tests/full_pipeline/test_contextual_retrieval.py` (37 tests: contextualizer unit tests on a stub VLM — prepend+stamp, fail-open, empty completion, preamble stability, concurrency bound, first-call-before-fan-out, prompt cap, media/memory skips, no-VLM identity; end-to-end ingest through the in-memory and local-Qdrant stores incl. the BM25-lane flow and the caption-twin exclusion; the flag rail create/PATCH/cache-invalidation; preview math incl. the twin multiplier and the Qdrant-failure fallback; the fingerprint warn-not-error cases; template + meta-injection gating + configmap gating across the three charts).
- **Weighted-RRF per-dataset defaults (feature: weighted RRF — the "home page weights" dataset-defaults slice).** `meta.json` gains `rrf: {dense_weight, sparse_weight, k}`: per-dataset rank-space lane tilts for the hybrid dense+BM25 fusion (qdrant scores each lane `1/((pos+1)/w + k − 1)` — a tilt, NOT a score multiplier). Resolution order per search is explicit caller override > dataset default > global default (1.0/1.0, unpinned k), and a dataset default that equals the global default is stored as *absent* so the executed request stays byte-identical to the historical `FusionQuery` form (the k-default trap: emitting an `RrfQuery` for a default would pin the client's implicit k and silently change rank arithmetic). Surfaces: `create_dataset(rrf=…)` + `PATCH /api/datasets/{name} {"rrf": …}` (clamped like the REST/MCP search slices — weights 0.0–10.0/3 decimals, k 1–1000; a global-default or empty payload removes the stored default), the home page (create-form weight inputs with deployment-default placeholders, dataset-detail edit row with the rank-space/multimodal-exclusion tooltip, `<meta name="rag-rrf-default">` injected from `RAG_RRF_DEFAULT`), the MCP `search_dataset` tool (dataset default applies when the caller passes no weight; the `rrf` block reports the effective parameters), and the deployment knob `rag.rrfDefault` → `RAG_RRF_DEFAULT` (`"dense,sparse[,k]"`, **disabled by default** — stamps NEW datasets at create time only, existing datasets untouched; default chart render verified byte-identical across all three charts). Ruling preserved: caller weights win uniformly; federated search ignores per-dataset defaults (pinned by test — the fan-out runs the default fusion form even when `meta["rrf"]` is set). Existing datasets adopt defaults via PATCH only; no recreate, no schema bump. Covered by 12 new tests in `test_hybrid_search.py` + 4 in `test_create_dataset_endpoint.py` (resolution order, RrfQuery-emission rules, PATCH validation/clamps, env stamping on/off, federated ruling, MCP tool, REST create, UI render incl. `node --check` on every script block).
- **Embedder alias groups** — `models.embedder.extra.alias` (a model id, a list, or a comma-separated string) declares ids that must be treated as THE SAME embedder by the dataset fingerprint guard, e.g. a quantized (FP8) redeploy of the same base model: datasets indexed under an aliased id keep working after the swap without a recreate. Aliases excuse the model **name** only — a dimension mismatch still fails loudly. Flows through the existing `MODEL_EMBEDDER_EXTRA` JSON plumbing, so no chart/template changes are needed. Covered by `tests/full_pipeline/test_embedder_compat_guard.py`; the staging fix is covered by regression tests in `test_import_dataset.py`.
- **Watched S3 sources** (feature: watched sources; DECISIONS.md 2026-09 — values-gated, OFF by default, S3/MinIO prefixes only). Three pieces:
  - **The reconciler CronJob** (`helm/templates/watched-sources-cronjob.yaml`, all three charts): with `watchedSources.enabled` the chart renders a CronJob that, on each tick and serially per source, POSTs the configured `s3://` prefixes to `POST /api/datasets/{dataset}/batch-urls` with `{"sync": true}` and the deployment key as `X-RAG-Api-Key` (from the model-keys Secret via `envFrom`), then polls the ingest job to completion so a slow embed batch can never overlap the next tick (`concurrencyPolicy: Forbid`). Same app image, config+model-keys `envFrom`, and pod hardening as the backup cron; one failing source is logged and never kills the run. Values are validated at `helm template` time — non-`s3://` prefixes, single-object `s3://bucket/file.ext` URLs (mirroring the server's `_sync_prefixes` refusal), wildcards/query strings/whitespace, missing `dataset`/`prefixes`, duplicate datasets, unknown reserved `type:` values, and an empty sources list all **fail the render**, not the 3 a.m. cron log. Default (`enabled: false`) renders nothing — verified byte-identical default render across all three charts.
  - **The per-dataset ETag/Size skip state** (`files/.watched_state.json`, the feature-carrying part): on sync paths `add_urls_batch` now consults a sidecar next to `.hashes.json`/`.ingested_hashes.json` recording, per object key, the ETag+Size of the last successfully ingested version. A listed object whose ETag+Size still matches is dropped from the download set **before any bytes move** — no re-download, no re-embed attempt (previously every sync tick re-downloaded every object and let the content-hash dedup discard the identical bytes). The state is written after the batch, under the same `_cross_process_lock` discipline as the other sidecars (atomic promote, mtime-cached reads), for exactly the objects whose ingest demonstrably succeeded (stored chunks or a content-hash dedup skip) — a failed/zero-output object stays unrecorded and is re-attempted next tick, and same-basename collisions inside one batch are never recorded (fail-soft over false skips). Content changed under the same key flips the ETag and re-ingests (ETag+Size together is the fingerprint; multipart-upload ETags are opaque, so ETag alone would not do). Sync's prune half forgets the fingerprints of upstream-deleted sources so the documented pruned-and-reappeared heal keeps working; `sync_dry_run` reports the split as `would_download` vs `unchanged` (plus the existing `would_ingest`/`would_prune`). The state is an optimisation, never a correctness gate: a corrupt/missing file degrades to re-downloading everything; once state exists, deleting a source's documents out-of-band sticks (the reconciler no longer resurrects them — documented). Dataset delete/Recreate clears it alongside the dedup hashes. Non-sync URL ingest never consults the state. Backed by `tests/full_pipeline/test_s3_sync.py` (11 new tests: unchanged-skip, ETag-change re-download, new-object ingest, failed-object non-recording, prune-forget interplay, concurrent-writer lock, recreate-clear, corrupt-file degradation, dry-run split, docstring regression, non-sync passthrough) and `tests/full_pipeline/test_watched_sources_render.py` (22 render assertions incl. the byte-identical-disabled check).
  - **The backup-cron 401 fix** (verified latent bug from the implementation review): `helm/templates/backup-cronjob.yaml` sent no `X-RAG-Api-Key`, so under `security.apiKey` every scheduled backup call (datasets list + export download) returned 401 and the cron "worked" only by exporting nothing. Both httpx calls now present the deployment key from the same model-keys Secret (all three charts), with a loud warning when the key env is empty.
- **`_list_s3_prefix` docstring corrected** (verified doc bug): the listing has always been **recursive** — it paginates `list_objects_v2` with the `Prefix` filter only, walking the whole subtree — but the docstring claimed "only the immediate level is listed". The docstring now states the actual behaviour (which is exactly what S3 sync and watched sources rely on); a regression test pins it.


### Fixed
- **The vendor-label ClusterPolicy no longer matches Pod kind — the undeletable-pod incident cannot recur (G2 2026-09-24).** The chart's pre-install ClusterPolicy (`add-vendor-app-labels-<release>-<chart>`, `templates/kyverno.yaml` in all three variants) stamped `hpe-ezua/type: vendor-service` + `hpe-ezua/app: <chart>` on Pods/Deployments/Services in the release namespace. The EzAF platform ships its own admission policy (`assign-custom-scheduler-for-ezua-user-vendor-pods`, failurePolicy=Fail via the shared Kyverno resource-mutating webhook) that selects pods by exactly that `hpe-ezua/type` label and stamps `spec.schedulerName: scheduler-plugins-scheduler` on EVERY admission — CREATE and UPDATE. A labelled pod created before that stamping (or otherwise carrying `default-scheduler`) becomes **undeletable**: every update — the Job controller's `batch.kubernetes.io/job-tracking` finalizer removal, `kubectl delete pod`'s deletionTimestamp write — gets schedulerName rewritten in the request, and pod-update validation rejects the immutable-field change ("pod updates may not change fields other than ..."). Confirmed live: two mm-rag watched-sources cron pods carried orphaned finalizers for 24–35 h, the Job never reached Complete, and `concurrencyPolicy: Forbid` suppressed 145 cron ticks until the stale Job was deleted by hand; `--force`, finalizer-strip patches, and value-carrying merge patches are all rejected the same way (the validator compares live vs post-webhook objects). The labels exist for EzUA console app-discovery, which reads Deployment/Service objects — Pods never needed them. The policy now matches **Deployment + Service only**; pod templates are untouched and never match. Deploying this chart version permanently immunizes the release against the platform policy. Covered by `tests/full_pipeline/test_kyverno_vendor_labels_render.py` (12 render assertions across the three charts: policy renders, kinds == [Deployment, Service] exactly, no Pod kind ever, labels still land on metadata of the right objects). One-time cleanup for already-stuck pods (the `hpe-ezua/type` label on a Succeeded pod keeps it matched on update): strip the LABEL along with the finalizer in one patch — `kubectl patch pod <p> --type=json -p='[{"op":"remove","path":"/metadata/finalizers"},{"op":"replace","path":"/metadata/labels/hpe-ezua~1type","value":"__removed__"}]'` — after which the update no longer matches the platform policy and the pending deletion completes; see `.dev/s3watch/STUCK_PODS_FIX.md`.
- **Concurrent preprocessing can no longer corrupt stored media ("the video can't be played because the file is corrupt").** `_preprocess_video_file` wrote ffmpeg's output directly onto the final shared `*_preprocessed.mp4` path — no temp file, no lock, and only a `size > 0` check. With multiple `rag-mcp-server` replicas on the shared dataset PVC (and three independent call sites: ingest-time, query-time `describe_media`, staged-file preprocessing), two finalizations racing on one path splice two `moov` atoms together and leave an `mdat` overrunning EOF: the file parses at the head, so indexing succeeds, but every player refuses it. `_preprocess_image_file` and `_truncate_audio_file` had the same pattern, and `_split_audio_segments` wrote deterministic `{stem}_segment_NNN` names straight into `files/`. All four writers now produce into a unique hidden temp location (extension preserved — ffmpeg infers the muxer from it; the segment muxer works in a temp dir and moves validated segments in), validate before promoting (ffprobe streams+duration plus an MP4 top-level atom walk that flags truncation and duplicated `moov`; full PIL `verify()` for images), and promote atomically (`os.replace` / per-segment renames under the files-dir lock); a writer also skips work when a *valid* result already exists (idempotency), so replicas converging on one file don't redo each other's work. Diagnosed against the two corrupt preprocessed videos in `andrew-test-dataset` (originals were byte-perfect; reproduced the exact moov/moov/free/mdat-overrun signature with two local concurrent transcodes).
- **New repair path for already-corrupted preprocessed media.** `DatasetManager.repair_preprocessed_media()` scans a dataset's `files/` directory, validates every `*_preprocessed` sibling against its tier-1 original, and re-runs preprocessing for each broken copy (guarded by the files-dir cross-process lock, unlink-first so the writers' valid-sibling check can't skip regeneration). Exposed as `POST /api/admin/datasets/{name}/repair-preprocessed` with `?dry_run=true` for a report-only pass. Synchronous and re-embed-free: only broken files are re-transcoded, so it returns the full report directly. Covered by `tests/full_pipeline/test_preprocess_atomicity.py` (11 tests: validator truncation/duplicate-moov/healthy cases, the deterministic 3-writer race, idempotency, regenerate-on-broken-sibling, failed-transcode promotion guard, image atomicity, and the repair routine including dry-run and missing-original cases).
- **Derived media files are served with `Cache-Control: no-cache`.** The file route sent no cache policy, so browsers heuristically cached `*_preprocessed` URLs and kept serving stale (historically: corrupt, pre-repair) bytes for days without revalidating — repaired files looked "still corrupt" even though the server held healthy bytes with a fresh etag. Derived files (`*_preprocessed`, `*_segment_*`, `*_truncated`) now force conditional revalidation (FileResponse already sends etag/last-modified), so regenerated bytes are picked up immediately; originals (content-hash names, immutable) cache normally.
- **`.webm` (and other incompatible containers) are no longer transcoded — the last generator of corrupt preprocessed files.** `_preprocess_video_file` always emits libx264+aac, but ffmpeg picks the output muxer from the file extension, and the WebM muxer cannot legally carry that codec pair. Every webm preprocess was therefore doomed: ffmpeg wrote the container header and died on the first packet (or burned the full 300s timeout on large files), leaving a tiny EBML stub that passed the old `size > 0` check and got promoted — found live as a 39-byte "preprocessed" sibling of a 654 MB webm in `andrew-test-dataset` (dry-run of the new repair endpoint surfaced it). The writer now short-circuits for containers that cannot hold the output codec pair (`.webm` etc.; `.mp4/.m4v/.mov/.mkv` proceed); embedding is unaffected since frame extraction decodes the container regardless. `repair_preprocessed_media` reports such files as expected failures (stub removed, original kept) instead of silently re-promoting.
- **Creating a dataset with a space in the name no longer fails with an opaque HTTP 500.** `POST /api/datasets` only mapped `FileExistsError`, so the `ValueError` that `_validate_name` raises for `"my dataset"` escaped as an unhandled 500. The endpoint now auto-converts whitespace runs to `_` (a hand-typed `"my dataset"` becomes `my_dataset` — the obvious intent) and maps remaining validator rejections (e.g. `bad name!`) to a proper HTTP 400 carrying the validator message; the admin import endpoint already behaved this way. The dashboard name field converts as you type, so the form always shows the name that will actually be created. Covered by `tests/full_pipeline/test_create_dataset_endpoint.py`.
- **Dataset listings are ordered alphabetically regardless of case.** `DatasetManager.list_datasets` sorted the datasets directory with a plain ASCII sort, so every uppercase-initial name jumped ahead of all lowercase ones (the dashboard showed `MLS` above `alejandro-memory`). The listing key is now `(name.lower(), name)` — case-insensitive alphabetical, with the raw name as a deterministic tie-break so a hypothetical `MLS`/`mls` pair stays adjacent, uppercase first. Cursor pagination resumes with the same key (the token is pre-keyed for the keyed bisect), and the fix flows to every surface that renders the server order: REST `/api/datasets`, the MCP `list_datasets` tool, the dashboard, and the OpenWebUI dataset hint. Covered by `test_list_datasets_orders_case_insensitively` / `test_list_datasets_cursor_walk_survives_case_ties` in `tests/full_pipeline/test_wave4_performance.py`.
- **Export / documents listing are no longer blocked by the embedder fingerprint guard.** The guard fired inside `stream_all_documents` / `list_documents` / the documents-download stream, so after an embedder swap a mismatched dataset answered HTTP 409 on every payload read — making the documented export→import recovery impossible without out-of-band PVC surgery. Payload-only reads (dataset listing, `GET /documents`, export, documents download) now run with `check_embedder=False`: they embed nothing, and re-embedding happens on the import side. Search/ingest keep the guard.
- **Dataset export no longer fails with an empty HTTP 200.** The streaming export sent response headers before the generator produced anything, so a failure inside the stream surfaced to the client as a 0-byte 200 (Starlette: "Caught handled exception, but response already started") instead of the real error. The collection is now resolved (one-point probe scroll) before the response starts, converting the common failure modes (missing dataset/collection) into proper HTTP errors.
- **Import-with-overwrite no longer destroys the original on a bad archive** (delete-then-fail ordering): `prepare_import` deleted the target dataset *before* unpacking, so an archive that failed mid-extract or turned out to be unrestorable ("nothing to restore") left the target gone. Restores now stage into a hidden `.<name>.importing-*` sibling dir and swap only after the archive is fully unpacked and a restorable mode is determined; a staging failure cleans up the staging dir and leaves the original dataset untouched.

## [3.6.3] — 2026-09-11

### Fixed
- **Hybrid search scores were mislabeled as embedding similarities** — the "why is every memory-recall score exactly 0.5?" bug. Text queries on bm25-capable collections run as Qdrant RRF-fusion requests whose score is rank arithmetic (`Σ 1/(rank+2)` per lane, K=2) — not a cosine similarity. The fused value passed through `_points_to_docs` verbatim and `_format_retrieval_result` printed it as `score: %.4f`; worse, with no reranker running it was **aliased into `embedding_score`** in the MCP result JSON, so callers read `embedding_score: 1.0` for a short query vs an 8k-token chunk (a structurally impossible cosine — that 1.0 is "#1 in both lanes") and `0.5` for a certain keyword hit that won exactly one lane and missed the other lane's top-k. That single-lane-win pattern is the modal outcome for memory/session-history stores, where the dense and BM25 lanes disagree at rank 1 almost every query (boilerplate-heavy near-duplicate chunks + rare-token queries are dense noise), which is why the same handful of discrete values (0.5 / 0.3333 / 0.25 / 0.6667 / 1.0) kept recurring. `_arerank_with` had the same defect: it stamped the pre-rerank score as `_embedding_score` on every path, so even reranked hybrid results reported the RRF value as the embedder cosine.

### Added
- **Honest score labeling across the retrieval surface**: every result now carries a `score_kind` (`rrf` | `cosine` | `reranker`) in both the formatted context (`[Result 1] (rrf score: 0.5000)`) and the JSON entries; hybrid responses additionally get an explanatory header ("rank-based, not similarity — trust the order, not the magnitude"). `embedding_score` is now `null` instead of an aliased fused score, and the pre-rerank value travels as `retrieval_score` when a rerank ran. The vector store stamps `_score_kind` on hybrid-lane results in `similarity_search_with_score_by_vector_batch` (dense-only results default to cosine); `_arerank_with` labels the incoming score truthfully per lane.
- **True dense cosines for hybrid results at zero extra query cost**: Qdrant's fusion API cannot return per-lane scores (verified against qdrant-client 1.19.0 models and the hybrid-queries docs: `QueryRequest`/`Prefetch` expose no intermediate-score surface and `ScoredPoint` carries exactly one `score`) — but the fusion request itself can carry back each point's **stored dense vector** (`with_vector=["dense"]`; Qdrant fetches vectors by id after fusing). Hybrid requests now do exactly that, and the store recomputes the true dense cosine client-side against the query embedding it already holds — no second query, no second HNSW traversal — including for sparse-only hits the dense lane never ranked (exactly the score fusion hides). Kill-switch: `RAG_HYBRID_EMBEDDING_SCORES=0` skips the vector transfer. Covered by `test_hybrid_results_carry_true_dense_cosine`, which cross-checks the recomputed cosine against a direct dense-only search over the same stored vectors.


## [3.5.1] — 2026-09-03

### Security
- **Document media refs are now validated** (input-handling audit H-1): media refs inside user-supplied documents (`POST /api/datasets/{name}/documents`, MCP `add_memory` — the `image`/`video`/`audio`/`preprocessed_*` keys) are checked before the pipeline reads them. The server fetches these refs at embed time and again at query time, so a bare path, `file:///etc/...`, or a blocked http(s) URL in
  a document dict was an arbitrary-file-read / internal-SSRF channel. New shared modules: `utils/url_policy.py` (the SSRF guards, re-exported from `dataset_manager`) and `utils/media_paths.py` (the `MEDIA_ALLOW_PATH_PREFIXES` allowlist, re-exported from `mcp_server`, plus `MediaRefError`). Enforcement: at `aadd_to_vector_store` entry (validation; `MediaRefError` → HTTP 400 on REST, `ToolError` on
  MCP) and at the read primitives (`_afetch_media_bytes`, `_file_url_to_data_url`, `_resize_media_in_docs`) so legacy stored payloads fail closed too. http(s) media fetches additionally gained the redirect policy and a `MAX_MEDIA_FETCH_BYTES` (default 512 MB) streamed cap. `s3://` refs in document media fields are rejected (ingest S3 via `/batch-urls`); `MEDIA_ALLOW_PATH_PREFIXES="*"` is the
  dev/test escape hatch.
- **Backup-import overwrite is password-gated** (audit H-2): `POST /api/admin/datasets/import` with `overwrite=true` deletes the target dataset — now only after the target name (from `new_name` or the archive's `meta.json`, peeked via the new `DatasetManager.peek_backup_meta` before anything is touched) passes the same `_require_dataset_password` gate as delete/recreate/migrate/backfill.
  Previously the API key alone could replace a password-protected dataset.
- **S3 bucket allowlist** (audit M-5): `INGEST_ALLOW_S3_BUCKETS` (comma-separated) — when set, `_download_s3`/`_list_s3_prefix` refuse any bucket not on the list, so ingest credentials can't be pointed at other tenants' buckets on a shared MinIO. Unset preserves current behavior.

### Fixed
- **CSV/TSV row-grouping budget was dead code** (audit M-2): `_build_docs` measured `r.get("text")` on raw row dicts (always empty for a normal CSV), so the flush condition never fired and an entire CSV collapsed into ONE document — a 500k-row CSV produced a single ~100 MB doc for the embedder. Row groups are now measured against the serialized text actually emitted (verified: 60 rows → 3
  budget-sized docs).
- **Backup import is bounded** (audit M-1): `prepare_import` now audits declared member sizes (`MAX_IMPORT_EXTRACT_BYTES`, default 8 GiB) and member count (`MAX_IMPORT_MEMBERS`, default 20000) before extracting, caps `meta.json` reads at 4 MB, and streams the `documents.jsonl` row count instead of buffering the whole member — closing the gzip-bomb-to-PVC path the ingested-archive path already
  guarded against.
- **EPUB decompression bounds** (audit M-3): every `zf.read()` in `ebook_processor` is now gated by declared-size caps (`MAX_EPUB_MEMBER_BYTES`, default 256 MB per member; `MAX_EPUB_TOTAL_BYTES`, default 1 GiB cumulative) — a ZIP-bomb EPUB fails the file instead of ballooning RAM, and the image-read `except (KeyError, Exception): pass` no longer swallows bound violations.
- **PDF raster geometry guard** (audit M-4): OCR page rasters and the `Matrix(2,2)` page-render image fallback skip rendering when the estimated pixel count exceeds `PDF_MAX_RASTER_PIXELS` (default 64 M) — a crafted huge-MediaBox page can no longer drive a giant pixmap allocation.
- **Text chunking robustness** (audits L-2/L-3): `_split_by_chars` caps the overlap at 80 % of the chunk size (an overlap ≥ chunk size previously looped forever on a pathological config — the same guard `pdf_processor` already had); `json_processor`/`notebook_processor` handle pathologically deep nesting gracefully (`RecursionError` from both the scanner and the flattener) instead of failing the
  file with a raw traceback.

### Changed
- `image_processor.process_url`/`_read_file` are documented as internal-only (they open any path and must never be wired to user-controlled input — API/MCP media refs are validated centrally in `rag_system`).

## [3.4.0] — 2026-09-01

### Added
- **Metadata-filtered search**: optional filter dict on every search surface (REST GET/POST dataset search, MCP `search_dataset`, federated search) — `file_types`, `severities`, `source_prefix` (Qdrant `MatchPrefix`), `date_from`/`date_to` — AND-combined and applied server-side before ranking. `metadata.file_type` is stamped at ingest; new collections get payload indexes automatically; older
  datasets via the idempotent `POST /api/admin/datasets/{name}/backfill-search-metadata`.
- **Hybrid dense + BM25 (RRF)**: new collections carry a named `dense` vector plus a sparse `bm25` vector (`schema_version: 2`); text queries run server-side RRF fusion over both lanes (batcher semantics unchanged; multimodal queries stay dense-only). Per-dataset BM25 document frequencies in `files/.bm25_stats.json`; `RAG_HYBRID_SEARCH` / `RAG_BM25_K1` / `RAG_BM25_B` knobs; legacy collections keep
  flat dense search with a one-time recreate nudge.
- **Backup restore/import**: `POST /api/admin/datasets/import` accepts an export `.tar.gz` (multipart) or `{"s3_uri": ...}`. Exports carry no vectors, so restore **re-embeds** — datasets with `files/` go through the recreate flow (twins/captions/tiers rebuilt); raw-documents backups replay their `documents.jsonl` text. Optional `new_name`/`overwrite` (409 without it)/`password` (exports strip the
  hash by design). Backup CronJob gained `backups.retentionDays` pruning (default 0 = keep forever).
- **S3 sync with pruning**: `sync: true` on `/batch-urls` reconciles an S3 prefix — sources deleted upstream are pruned from the dataset; URLs without stored points are force-re-ingested. `sync_dry_run: true` reports the `would_ingest`/`would_prune` diff. Known limitation: content changed under the same key keeps its old points (source-keyed pruning cannot see versions).
- **Prometheus `/metrics`** (API container): HTTP request count/latency by route template, ingest files/chunks/jobs, Qdrant op latency (the batched-search bottleneck, now continuous), cache hit/miss/eviction, hybrid-vs-dense search counts. Bounded labels only. `prometheus-client` added to requirements (import-optional at runtime); charts ship an opt-in ServiceMonitor (`metrics.serviceMonitor`).
- **OCR fallback for scanned PDFs**: dataset-level `ocr` flag (create/PATCH, default off) — pages with images but an empty text layer are rasterized and OCR'd through the tesseract CLI (added to the image) into `[OCR page N]` text blocks, making scanned archives text-searchable and BM25-indexable. Env: `OCR_LANG`/`OCR_DPI`/`OCR_TIMEOUT_S`. New-dataset default is server-configurable via chart
  values `rag.ocr` -> `RAG_OCR_DEFAULT` (default false; explicit per-dataset flag still wins).
- **MCP memory management tools**: `delete_memory` (explicit point IDs only — no similarity-directed deletion), `list_memories` (newest-first, kind/tag filters, previews + ids), `forget_session` (wipes one session's `session_history`). Same header-based identity resolution as the other memory tools.
- **Federated multi-dataset search**: MCP `search_datasets(datasets | "all", ...)` and `POST /api/search` — concurrent per-dataset fan-out, dataset-labelled merged results with per-dataset scores, dataset-qualified dedup, one optional rerank over the merged pool. Password-protected datasets without a cached unlock are skipped with a note; there is deliberately no password parameter (v3.0.0 rule
  preserved).

### Changed
- **ToC/Index noise filtering hardened**: PyMuPDF flattens whole ToC/Index pages into run-on lines that defeated the line-oriented heuristic — detection is now content-based (dot-leader runs, header prefixes incl. Index, section-ref + page-number repetition, index-entry patterns), with the flattened DeepSeek-paper sample as a regression test. Existing chunks persist until re-ingest/Recreate.
- **OCR fallback in the web UI**: create-dialog + manage-page checkboxes, pre-checked from the server default; new-dataset default via `rag.ocr` → `RAG_OCR_DEFAULT`.
- MCP tool count 9 → 13 (`delete_memory`, `list_memories`, `forget_session`, `search_datasets`).
- `_arun_retrieval` split into retrieval-core / postprocess / formatter stages (output-preserving) so federated search can reuse the single-dataset pipeline.
- Docker image now includes `tesseract-ocr`; `prometheus-client` added to requirements.

## [3.2.0] — 2026-08-31

### Added
- **Documents download**: `GET /api/datasets/{name}/documents/download?format=md|jsonl` — every document as one streamed file (readable Markdown by default, JSONL for scripts), no binary files, heavy tier-3 base64 stripped, tier-2 refs kept; UI "Download Docs" button on the manage page (named to avoid the existing "Documents" viewer button).
- **Opt-in backup CronJob** (`backups.enabled`): exports non-protected datasets to an S3/MinIO bucket on a schedule.

### Fixed
- **API-key middleware exemptions never matched**: `scope["route"]` is not set inside an http middleware (routing happens later), so once `security.apiKey` shipped a default (v3.1.0), every exempt route — dataset media serving, staged media, the HTML pages' JS fetches — returned 401 `Missing or invalid API key`. The middleware now resolves the matched endpoint explicitly.
- **Default API key + auto-wiring** (`security.apiKey`): charts ship a default key; the served UI embeds it for the browser, and the Open WebUI filter gained an `RAG_API_KEY` valve — direct/scripted callers send `X-RAG-Api-Key`. Same chart-known-default tradeoff as the token secret.
- **Optional Redis auth** (`redis.password`) and container hardening (read-only rootfs, no privilege escalation, dropped capabilities, no SA token automount) across all charts.

### Performance
- Two-phase media fetch: searches skip the tier-3 base64 transfer when the VLM conversion would be caption-skipped anyway (`_media_payloads_needed`).
- `_rag_cache` is now LRU-capped (`RAG_CACHE_MAX`, default 64) and closes evicted Qdrant clients.
- File copies during ingest no longer hold the cross-process hash lock.
- **Idle early-flush for the embedding query batchers (v2, batch-guarded)**: when the query queue stops growing and holds at most 2 items, it flushes after `EMBEDDING_QUERY_IDLE_WAIT_MS` (chart default 50ms) instead of waiting the full 200ms window; bursts never split, because the idle check only fires on a stalled small queue.  (The unguarded v1 — 10ms, no guard — was benchmark-convicted:
  mid-burst splitting collapsed N=100 from 53 to 15 r/s — and reverted.)  v3.1.8 A/B: single-query mean 238ms (was ~370-550 with the full window), N=100 49.3 r/s and N=250 72.8 r/s (p99 5.2s vs v1's 51s), 100% success at every load.

### Changed
- **Chart defaults**: the idle early-flush is promoted into the `helm-scale-large` / `helm-scale-medium` values (`app.embeddingQueryIdleWaitMs: 50`) and scale-large is restored to **4 replicas × 4 workers** — the old "4 workers → ~8 req/s" result predates the shared embed-batcher singleton and does not reproduce (the same 4×4 shape measured 49.3 / 72.8 r/s on v3.1.8).  The single-replica `helm/`
  chart has no batcher tuning surface and keeps the disabled (0) default.
- **Release tooling**: `automation.sh` bumps versions BEFORE the docker build (previously the image baked the previous release's version), and the package carries `__version__` (surfaced in FastAPI `/docs`; in-cluster self-identification: `python3 -c "import multimodal_rag; print(multimodal_rag.__version__)"`).

## [3.0.0] — 2026-08-31

*(Shipped as 3.0.0: mandatory `MEDIA_TOKEN_SECRET` and password-gated destructive routes are breaking changes.)*

Second audit round (documentation / performance / security). Supersedes two descriptions in the 2.5.0 notes below: **signed media tokens are mandatory, not opt-in** (both servers refuse to start without `MEDIA_TOKEN_SECRET`, and the legacy `?password=` suffix was fully removed — commit `c27ddab`), and **per-client unlock scoping no longer keys on `X-Forwarded-For`** (dropped as spoofable; identity
now comes from auth-proxy headers when `RAG_TRUST_PROXY_IDENTITY` is set, else the socket peer).

### Security

- **Destructive routes are now password-gated**: `DELETE`/`PATCH /api/datasets/{name}`, `/api/admin/datasets/{name}/recreate` and `/migrate-tier-schema` require the dataset password (`X-Dataset-Password` header or a cached unlock) — previously a password-protected dataset could be deleted or rewritten by a caller who never knew the password. The frontend passes `passwordHeader()` on
  delete/recreate/poll/patch.
- **Query-time SSRF guard**: media URLs supplied at query time (REST search `image`/`video`/`audio`, MCP `search_dataset`, `describe_media`, `transcribe_audio`, and `add_memory` at write time) are now checked with the same host policy as ingest (`_check_media_url_policy`) — private and link-local ranges (incl. cloud metadata) are blocked by default; loopback is allowed so clients can pass the
  server's own media URLs back; `INGEST_ALLOW_HOSTS` remains authoritative. `_afetch_media_bytes` also gained a bounded timeout (previously none).
- **Proxy identity headers are opt-in** (`RAG_TRUST_PROXY_IDENTITY`, helm `security.trustProxyIdentity`): `X-Auth-Request-*`/`X-Email`/`X-User` are client-spoofable, so they are only trusted when the operator confirms an enforcing auth proxy overwrites them; the default is the socket peer. Charts set it `true` (oauth2-proxy deployments).
- **RAR fallback hardening**: the `unrar` CLI fallback now pre-lists members (entry cap + traversal check), rejects symlink members and enforces the size caps on the extracted bytes (`_sweep_extracted_tree`), fails closed when no RAR tooling exists, and checks the CLI exit code. Bare `.gz`/`.bz2`/`.xz` (non-tar) files now decompress correctly with a streamed byte cap instead of always failing in
  tarfile.
- Startup warning when `RAG_API_KEY` is unset (admin surface unauthenticated).
- Frontend `escHtml` escapes quotes — dataset-controlled values interpolated into attributes (`href=`/`src=`/`onclick=`) can no longer break out (stored XSS).

### Performance

- Dedicated thread pools: `_QDRANT_IO_POOL` (`QDRANT_POOL_SIZE`, 4) for Qdrant upserts/scrolls/dedup/batched searches and `_MEDIA_POOL` (`MEDIA_POOL_SIZE`, 2) for ffmpeg work — previously sync Qdrant upserts ran on the event loop (a media-heavy sub-batch froze every concurrent request) and long ingest jobs shared the default executor with the search batcher.
- `_require_dataset_password` is async: PBKDF2-600k verification (~0.2–0.5 s CPU) and NFS `has_password`/`get_dataset` meta reads run in `sync_pool` instead of on the event loop (`get_dataset`'s cross-pod retry loop could block the loop up to 2 s).
- MCP query-embedding cache stores packed `array('f')` vectors — ~65 MB at cap instead of ~530 MB for 4096-dim Python lists.
- Batch ingest coalesces `.hashes.json` writes into one merged write per batch (`_flush_hash_index_writes`) and caches `.ingested_hashes.json` reads — both were full-file rewrites/re-parses per stored file (O(n²) NFS I/O).
- Charts set `QDRANT_CLIENT_TIMEOUT=30` (code default remains no-timeout).

### Documentation

- README security table corrected: `MEDIA_TOKEN_SECRET` required (not optional-with-fallback), `INGEST_BLOCK_PRIVATE_HOSTS` defaults `true`, `MEDIA_ALLOW_PATH_PREFIXES` defaults fail-closed, embedder health does not gate `/healthz`/`/readyz`; new env vars documented (`RAG_TRUST_PROXY_IDENTITY`, `QDRANT_CLIENT_TIMEOUT`, `QDRANT_POOL_SIZE`, `MEDIA_POOL_SIZE`).
- DEPLOYMENT.md: image tag `v2.5.1` (was `v2.5.0`), only the embedder is required (reranker/vlm/asr optional), VLM example updated to the shipped default, `captionWith*` chart defaults (`true`), VirtualService timeout tiers (300s/3600s, was 660s).
- SCALE.md: `helm-scale-large` is 2 replicas × 2 workers (was documented as 4×4/1024-concurrency; actual 2×2 = 256, matching the shipped values and their benchmarking note); summary/resource totals recomputed.
- MCP.md / FEATURES.md / MEMORY.md: the MCP unlock cache is per-process, not Redis-backed (Redis backs the REST unlock cache only).
- USAGE.md: programmatic quickstart now passes the required embedder; create-dataset fields corrected (`caption_with_asr`/`caption_with_vlm`/ `keep_originals`).
- API.md: `POST /lock` and `POST /media-token` added to the endpoint table; create-dataset defaults follow server config.
- Open WebUI README: `REPAIR_MEDIA_URLS` valve documented; relative link and troubleshooting row fixed.

## [2.5.0] — 2026-08-27

Audit-hardening release: caption twins for media, unified "skip entirely" drop + on-disk cleanup, ingest-warning surfacing to the UI, and Low-severity audit clean-ups. Committed over the `checkpoint-pre-audit-fixes` baseline.

### Wave 1 — MCP/REST hardening (no behavior change by default)

- **MCP tool-limit clamps** (`search_dataset`, `search_memory`): `top_k` is coerced into `[1, 100]` and `reranker_top_k` into `[1, min(50, top_k)]`, preventing a single tool call from ballooning into a huge Qdrant/VLM/memory request. Non-integer or `<=0` values raise a `ToolError`.
- **Per-client unlock scoping**: the MCP server's dataset unlock cache is now keyed by the caller's identity (auth-proxy headers → `X-Forwarded-For`; otherwise a shared `"default"`), so unlocking a dataset no longer opens it for every MCP client on the pod. Configurable size cap via `UNLOCK_CACHE_MAX`.
- **Bounded caches**: `_query_emb_cache`, `_file_hash_cache`, `_asr_transcript_cache` are capped (`QUERY_EMB_CACHE_MAX`, `FILE_HASH_CACHE_MAX`, `ASR_TRANSCRIPT_CACHE_MAX`) and evict LRU-style so a long-running server never accumulates unbounded memory.
- **Single-query dataset-vector lookup**: replaced the per-field Qdrant scrolls (up to 10 round-trips) with one OR-filtered scroll.
- **Media output escaping**: filenames/labels in the generated markdown image/audio/document blocks are escaped to prevent crafted filenames from breaking out of markup.
- **File serving**: non-media files (and SVG) are served with `Content-Disposition: attachment` instead of inline, mitigating stored-XSS.
- **Staging `DATA_PATH` fix**: the staging/sweep/serve paths now resolve `DATA_PATH` from the environment at call time, fixing `--data-path` in CLI mode.

### Wave 2 — ingestion + transport guards (opt-in via env)

- **Download size caps**: remote and S3 ingests stream to disk and abort past `MAX_REMOTE_DOWNLOAD_BYTES` (`Content-Length` pre-check + streamed check).
- **URL policy**: `INGEST_ALLOW_HOSTS` allowlist and `INGEST_BLOCK_PRIVATE_HOSTS` private-range block for http(s) ingestion.
- **Archive-bomb bounds**: `ARCHIVE_MAX_TOTAL_BYTES`, `ARCHIVE_MAX_MEMBER_BYTES`, `ARCHIVE_MAX_ENTRIES` are audited from the archive headers *before* extraction (recursively for nested archives).
- **Media path allowlist**: `MEDIA_ALLOW_PATH_PREFIXES` constrains which `file://` / local paths the MCP media tools read.
- **Signed media tokens**: when `MEDIA_TOKEN_SECRET` is set, media URLs carry a short-lived HMAC `?token=<expiry>.<sig>` (TTL `MEDIA_TOKEN_TTL`) instead of the clear dataset password; the file-serving endpoint validates tokens.
- **REST API auth**: `RAG_API_KEY` enables `Bearer`/`X-RAG-Api-Key` enforcement over `/api/*`, with probes/pages/media-serving exemptions.
- **Password throttling**: per-identity failure counters (`PW_MAX_FAILURES` / `PW_FAIL_WINDOW`) rate-limit unlock/verify/search flows.

### Post-audit follow-ups

- **PyMuPDF import migration**: PDF extraction now uses `import pymupdf` instead of the deprecated `fitz`, silencing the "`fitz` API is deprecated" startup warning (PyMuPDF ≥ 1.24 exposes the new module under `pymupdf`).
- **`qdrant-client` floor pinned to ≥1.19**: the gRPC auth interceptor only guards its deprecated `asyncio.iscoroutinefunction()` call since 1.19; older releases emit a `DeprecationWarning` once per Qdrant search on Python 3.14 (re-logged at INFO by the MCP SDK). `qdrant-client>=1.19.0,<2` prevents a future build from regressing to a warning-spamming release.
- **MCP sidecar probes**: the MCP server now serves `/healthz` (SSE and streamable-http transports) and the Helm deployment configures startup/liveness/readiness probes for the sidecar container.
- **`describe_media` modality detection**: URLs are classified by their *path* extension (query/fragment ignored), so `…/photo.jpg?hmac=…` is recognised as an image even though the string does not end in `.jpg`; for extension-less CDN URLs it falls back to a bounded network probe (Content-Type + first-chunk magic bytes), and extension-less local files / `data:` URLs are sniffed via magic bytes /
  MIME prefix. A new optional `media_type` parameter ("image"/"video") lets the caller force the expected modality, and the query wording (e.g. "describe the image") is used as a low-confidence hint when detection is ambiguous. The response now reports the resolved `media_type`.
- **Hash-index cache**: `.hashes.json` reads are mtime-cached per process so large file sets are not re-read/re-parsed on every upload.
- **No base64 media in the LLM result JSON**: `search_dataset`/`search_memory` result JSON no longer carries heavy tier-3 `image`/`video`/`audio` base64 data URLs. The Postprocessor still consumes them internally to generate descriptions, but the JSON handed back to the LLM drops a media key when no tier-2 `preprocessed_*` ref exists to attach a viewable URL — a matched video segment previously
  dumped megabytes of `data:video/mp4;base64,...` into a text-only LLM's context (tens of thousands of wasted tokens). Tier-2 refs are still substituted and converted to signed HTTP URLs as before.
- **Model connectivity monitoring**: the embedder is probed in the background every `MODEL_HEALTH_INTERVAL` (default 60 s); `/api/admin/health` exposes `models.embedder` status. The embedder gate drives the **readiness** probes (`/readyz` on the API and a new `/readyz` on the MCP sidecar, which the Helm charts now use for the MCP readiness probe) after `MODEL_HEALTH_FAIL_THRESHOLD` (default 3)
  consecutive failures — liveness is untouched, so a remote vLLM/SGLang embedder outage drops the pod out of rotation without a restart loop. A new `GET /api/admin/connections` endpoint live-checks every configured model (`healthy` / `not_provided` / `unhealthy`), and the management page gained a "Test connections" button plus a live embedder status indicator.

### Caption twins for media (dual-embedding ingest)

- **Caption twins for image/video/audio**: pure-media docs (whose text is a media placeholder + an ingest-time VLM/ASR caption) now get a *second* embedding — the same media embedded **with** the caption text — in addition to the base media-only embedding (which strips captions via `_strip_embed_caption`). Caption wording is therefore searchable by text queries that the raw-media embedding would
  miss. Gated by `_media_caption_twin_needed()`: created only when the embedder supports the doc's media modality AND a caption is present. If the embedder can't embed the media but a VLM/ASR module can, the Preprocessor collapses the media to caption text and embeds that (existing behaviour, unchanged); if neither supports it, the media is skipped entirely. Twins share the parent's `(source,
  page, chunk_index)` identity and are tagged `_twin=True`, so retrieval `_dedup_twins()` still prefers the parent when both match.
- New offline tests: `tests/full_pipeline/test_twins.py` (helper gating + end-to-end ingest through the in-memory store with a stub embedder).

### Ingest-warning surfacing fix

- **Skip/caption warnings now reach the UI**: ingest warnings (media dropped because neither the embedder nor a VLM/ASR supports it, ASR/VLM unavailable, caption skipped) are collected per request and returned to the frontend as `warnings` — single-file uploads and `POST /documents` return them in the response body; batch-files/batch-urls attach them to the job result the UI polls. Previously the
  collector (a `contextvars.ContextVar`) was invisible to the thread-pool/background-loop workers that actually run ingestion, so the `warnings` list always came back empty in every path. The four ingest call sites in `api_server.py` now submit through `_submit_with_context`, which copies the request context into the worker threads. Regression test: `tests/full_pipeline/test_ingest_warnings.py`.

### Audit clean-up (Low-severity)

- **PIL file handle released** (`dataset_manager.py`): `Image.open(...)` in `_preprocess_image_file` now runs under a `with` block, so the decoded image's file handle is closed right after the size check instead of being left to GC.
- **Media-payload strip no longer silent** (`dataset_manager.py`): `_strip_media_payloads` logs a warning when the Qdrant retrieve fails or a `set_payload` group fails, instead of bare `return`/`continue` swallowing the error.
- **Deprecated FastAPI startup hooks removed**: `api_server.py` and `embed_batcher.py` replaced `@app.on_event("startup")` with a `lifespan=` context manager (the `on_event` API is removed in FastAPI 0.99+). Both apps still run the same eager init / config-watcher / health loop / upload-prune work at startup; verified via `app.router.lifespan_context`.

### Unified "skip entirely" drop + on-disk cleanup

- **Uniform drop rule for all media types** (`rag_system.py`): audio, image and video now behave identically when the embedder can't ingest the media and no VLM/ASR can convert it to caption text — the media is removed and, if nothing embeddable remains (no supported media, no caption text, no real text — a bare `[Video: x.mp4] [0s–32s]` placeholder doesn't count), the whole document is
  **omitted** and logged + surfaced as an ingest warning. Previously image (kept but never embedded) and video (left a placeholder-only doc) diverged from audio's drop.
- **On-disk cleanup of dropped files** (`dataset_manager.py`): when every document a file produced is dropped, the stored copy in `files/` (and its `*_preprocessed` tier-2 sibling) is deleted and its content-hash entry forgotten — a file that can never be used no longer occupies PVC space. Deleting is guarded by a vector-store reference check (`_file_referenced`), so a file still referenced by any
  Qdrant point is never orphaned; remote (URL) ingests are never deleted. Wired into both the batch consumer and the single-file/URL ingest path. New offline tests: `tests/full_pipeline/test_ingest_drop_cleanup.py`.

### Deployment fixes (found in mm-rag production)

- **Recreate now actually re-embeds** (`dataset_manager.py`): `recreate_dataset` clears the per-dataset ingest-dedup index (`.ingested_hashes.json`) before re-processing, so it no longer skips every previously-ingested file as "already ingested" and leaves the freshly-dropped collection empty. Previously, "Recreate" dropped the Qdrant collection and then stored **0** documents (files are skipped
  by content-hash dedup on the second pass).
- **Job progress is now shared across workers/pods** (`api_server.py`): `_UploadJobTracker` mirrors each job to Redis (when `REDIS_URL` is set) with a 6h TTL, so the poll-based `upload-status` endpoint answers from any API process. The in-memory-only tracker returned `404 Job … not found` under the scale chart (4 replicas × 4 gunicorn workers) whenever the load balancer routed the progress poll to
  a different process than the one that created the job — breaking progress for batch uploads and recreate. Falls back to in-memory-only when Redis is unavailable.
- New offline tests: `tests/full_pipeline/test_job_tracker_recreate.py`.

### Known limitations / future work

- The RAG `need_media` flag is still on for *every* search when a VLM is configured, even when ingest-time captions let the Postprocessor skip the VLM call (the skip happens after the payload transfer). A two-pass fetch (lightweight first, then re-fetch only the docs that will actually hit the VLM) would eliminate the residual traffic — deferred.
- `.hashes.json` is kept as a JSON + fcntl format (not SQLite) because the RWX PVC is NFS-backed, where in-process SQLite locking is unreliable.

## [1.8.1] — previous release

Text-only twins for multimodal documents at retrieval de-duplication, `keep_originals` flag, VLM captioning of videos when `caption_with_vlm` is enabled, and 4-image VLM batching fixes. See git history for details.
