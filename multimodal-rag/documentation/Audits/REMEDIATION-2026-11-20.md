# Remediation — AUDIT-2026-11-20 findings

**Date:** 2026-11-20 · **Scope:** the defect findings of [AUDIT-2026-11-20.md](AUDIT-2026-11-20.md)
**Method:** 7 zone implementers with **file-level write ownership** (no two agents ever held the same file),
then 2 direction-matched cross-validation reviewers (DeepSeek = factual integrity, GLM = execution
completeness), then lead integration of every cross-zone patch.

## Final gate (measured by the lead, not reported by an agent)

    before:  2064 passed / 2 skipped /  0 failed in 80.36s
    after:   2272 passed / 2 skipped / 1 xpassed / 0 failed in 92.57s
             +208 tests, zero regressions

**Working-tree integrity (the non-negotiable):** 190 dirty files before, 205 after; the set of pre-wave
dirty files is a strict subset of the post-wave set — **zero files lost**. Hardlink mesh intact
(`bump_version.sh» 15 links, `mypy.ini»/`ruff.toml» 17, `hardlinker.py» 15); the one shared fleet script
touched was rewritten **in place** (same inode) precisely to avoid detaching it. Pre-wave snapshot retained
at `.scratch/remediation-2026-11-20/» (1.5 MB tracked diff + 3.1 MB untracked tarball).

## Status by finding

| Sev | Fixed | Deferred |
|---|---|---|
| P0 | **2 / 2** | — |
| P1 | **18 / 22** | 4 |
| P2 | **33 / 38** | 5 |
| P3 | **7 / 12** | 5 |

**Correction (2026-11-20, after the Tier 0/1 closing wave):** an earlier revision of this
table claimed "P3 9/12" and "P1 17/22, P2 31/38". Those P3 and P2 counts were over-claims —
the P3 figure had not been individually verified, and several P2s were listed as deferred
when they had in fact never been assigned. The numbers above are verified item by item.

### The two P0s — both verified by the lead against the audit's own reproduction

- **P0-1 (irreversible memory deletion).** Archiving now requires *positive access evidence*; a record
  whose counter was never stamped can never be archived, and `apply_plan» refuses such a row as defence
  in depth. The audit's 7-record table now yields `archive: []» (was 5 of 7).
- **P0-2 (twin collapse).** Collapse now requires an actual `_twin»-tagged participant *and* refuses an
  identity carried by two or more non-twins. Lead reproduction: 5 chunks of one JSON file → **5
  survivors** (was 1); a genuine parent/twin pair still → **1**; the `_to_documents» path → **3 of 3**.
  The implementer went stricter than the audit's suggested one-liner because the literal fix broke the
  legitimate cross-lane parent/twin merge.
### Cross-validation caught a BLOCKER that the whole wave's tests missed

The P0-2 fix was **incomplete in a way 45 new tests did not detect**: the lane-window payload projection
did not include `metadata._twin», so on the shipped hybrid path *no* hit ever looked like a twin and
**nothing collapsed at all** — the false-collapse bug had been traded for silent duplication of every
parent/twin pair. `rag_system._dedup_twins» masked it in the common path, which is why the suite stayed
green. Fixed by adding the marker to the projection; both scenarios now hold simultaneously.

Also caught and fixed from the review waves: **P2-29 made redis require a password that no client sent**
(a regression this wave introduced — it silently killed the unlock cache, the dataset-exists cache and
P2-20's shared rate-limit buckets); a missed `maxsim» consumer in the federated merge; a lock-map eviction
that could drop a *held* lock and reintroduce the lost update it was added to prevent; a reclaim path that
trusted a drift-prone `document_count» instead of an exact count; and a test that only passed alone (a
`sys.modules» monkeypatch blindspot where the real module lingers as a package attribute).

## Deferred, with the reason

| Finding | Why not in this wave |
|---|---|
| **P1-11** MCP progress/cancellation | A transport redesign (drop `json_response=True» for SSE) with client-visible consequences. Deliberately out of a bug-fix wave. |
| **P1-12** agentic total deadline | Not assigned — a wave-scoping omission on the lead's part, not a judgement call. Next wave. |
| **P1-20** job admission bound + restart reconciliation | Needs a per-dataset lock + startup sweep; interacts with the Redis job mirror. |
| **P1-21** `/metrics» multiprocess registry | Straightforward but touches process startup on all three charts; should land with its own test. |
| **P1-22** query-path retry/Retry-After | Small, but a behaviour change on the latency path; wants a fault-injection test. |
| **P2-4, P2-5, P2-7, P2-9, P2-24, P2-34, P2-38** | Rotation wiring, audit trail, judge-injection hardening, federated judge determinism, pool split, mm-gate tests, media-proxy prune. |
| ~~**P2-28** tokenizer checksum~~ | **CLOSED 2026-11-20.** Was PARTIAL (all-zero ARG default = fail-closed build) because the authoring host had no egress. A real build attempt surfaced the computed digest, and it matched the value three prior runtime-evidence sessions had independently recorded («def76fb0…b4b50a», 11,423,705 bytes, byte-identical across the base and FP8 repos). Pinned as the ARG default, so a plain «docker build» is hermetic; a regression test now rejects the all-zero placeholder. |
| **P2-31** digest bump | Fixed, but `bump_version.sh» is a **shared hardlinked fleet script** — the change must be propagated to the other 14 links via the fleet channel, not assumed live. |
## Behaviour changes a reviewer must know about

1. **`access_count: 0» now means "counted, never accessed"; an ABSENT counter means "unknown" and never
   archives.** Since nothing writes access counters yet, the archive branch is effectively report-only
   until the recall-path counter work lands. That is what the finding prescribes, but it makes the
   destructive branch dead code today — deliberately.
2. **Playbook counter inheritance is now auditable, not blocked.** A re-emission with the same key + steps
   still inherits counters (blocking it would delete the feature — a legitimate re-emission always rewrites
   the prose), but the inherited patch is stamped `evidence_inherited» / `inherited_text_changed». The
   laundering path is *visible*, not closed; the residual is that `rank_playbooks» still labels it "proven".
3. **Listings no longer include tier-3 media bytes** (`include_media=True» restores the old shape).
4. **`get_dataset_files» truncates inline text over `MCP_FILE_BYTES_MAX»** with a `truncated» flag and a
   `download_url».
5. **Scale charts now generate a sticky `REDIS_PASSWORD»**; redis-server always requires it, and both Python
   redis clients now send it. **Upgrading a live site: restart the API and redis pods together** so both
   sides pick up the same password.
6. **`resolve_presented» precedence changed** (explicit credential now outranks the proxy name, per its own
   docstring). One pre-existing test that pinned the old precedence was retitled.
7. **Docker image moved 3.14 → 3.12** to match the CI-tested interpreter.

## Test-contract updates (intended, not regressions)

13 tests in `test_memory_consolidation.py» and 1 in `test_late_ingest_wiring.py» asserted the *buggy*
behaviour as correct; 5 render tests and 1 contextual-preview test pinned pre-fix math or non-deterministic
renders; 2 playbook fakes needed the new `new_text» parameter; 1 self-mint test pinned the superseded
precedence. Each was updated with a comment naming the finding.

## Residual risks

1. **P1-2 is single-pod.** The playbook counter lock is process-local; multiple MCP replicas scoring one
   memory concurrently can still lose an outcome. Needs an atomic increment in the store.
2. **P1-4's `order_by» needs a `memory_ts» payload index.** Created lazily and best-effort; if the store
   refuses it, the scan silently falls back to the old unordered slice.
3. **P1-5's reclaim deletes a dataset** on four ANDed fail-closed conditions. The reaper half is pinned by
   13 tests; the MCP create-path half is pinned by the memory suite.
4. **P1-7's token cap truncates long chunks' token matrices** (2048 → 512 tokens by default): a
   retrieval-quality tradeoff on long chunks, env-tunable, logged per ingest batch.
5. **P1-8 leaves orphan sidecar points** when the main upsert fails after a successful sidecar write —
   invisible to search, but nothing GCs them.
6. **Two review HYPOTHESES remain unproven** and need a real cluster: the memory cursor's handling of
   memories with no `memory_ts», and concurrent-supersession journal last-writer-wins.

*Per-zone reports: `.scratch/audit-2026-11-20/» (audit) and `.scratch/remediation-2026-11-20/» (reviews +
snapshot).*

## Tier 0/1 closing wave (2026-11-20, after the main remediation)

A second, deliberately small wave closed the low-risk deferred items. Gate: **2304 passed / 2
skipped / 1 xpassed / 0 failed** (+32 tests on top of 2272). Snapshot at
`.scratch/tier01-2026-11-20/»; zero pre-wave dirty files lost (205 → 207).

| Item | Tier | What changed |
|---|---|---|
| **P1-12** agentic total deadline | 1 | New `deadline_s» on `AgenticConfig», clamped like `judge_timeout_s» (0/None/NaN/unparseable ⇒ default 120 s, ceiling 600 s, never unbounded); each search now runs under `asyncio.wait_for(remaining)» so an over-budget search is **cancelled**, and the loop fails open with `stop_reason="deadline"». 14 new tests. |
| **P2-9** federated judge determinism | 1 | `_federated_judge» walks `sorted(targets)», so `["a","b"]» and `["b","a"]» pick the same model. |
| **P2-38** media-proxy cache bound | 1 | A daemon thread re-prunes every `RAG_MEDIA_PROXY_PRUNE_INTERVAL_S» (default 900 s) instead of only at startup; failures are logged, never fatal. |
| **P3-4** STM collision message | 0 | The refusal now names the remedy (call `end_short_term_memory», or use a new `session_id») without disclosing the dataset name. |
| **P3-7** name-squatting prerequisite | 0 | `DEPLOYMENT.md» now states that the D21 `preferred_username» → registry-name join is only safe when the realm forbids self-registration and self-service username changes. |
| **P2-34** mm-gate coverage | 0 | 18 tests pinning the vLLM 0.31 `mm_processor_kwargs» gate: absent by default, falsy flag values keep it off, truthy values enable it, text-only requests never carry it, tier-3 media drops the client-enforced keys while `min_pixels» survives, remote media keeps the full set. |
| **Report corrections** | 0 | Status table corrected (see above). |

**P3-12 (dead `preview_utils.py») was NOT deleted**, contrary to the earlier plan: the file has
**2 hardlinks** — it is part of the shared fleet mesh, so removing it here could break another
repo that still imports it. Deleting a shared file is a fleet decision, not a local cleanup.

Still deferred (unchanged): **P1-11** (transport/SSE redesign), **P1-20** (job admission),
**P1-21** (metrics multiprocess), **P1-22** (query retry), **P2-4, P2-5, P2-7, P2-24**, and
**P3-1/2/3/6**. These touch startup, concurrency topology, or the product surface, and they
are ordinary reversible work **once the tree is committed** — doing them on an uncommitted
tree is what makes them risky.

## P2-28 closure (2026-11-20, post-build)

The first real image build failed at the tokenizer step — by design, since the ARG default was
the all-zero placeholder. The failure was also the fix: Docker prints the digest it computed for
the downloaded file, and that value
(`sha256:def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a») matches what three
prior runtime-evidence sessions recorded for `tokenizer.json» (11,423,705 bytes, byte-identical
between `Qwen/Qwen3-VL-Embedding-8B» and `RamManavalan/Qwen3-VL-Embedding-8B-FP8»).

Corroboration matters here: a digest printed by a failed download is only trustworthy if the
download actually succeeded, and an HTML error page would hash to a plausible-looking value.
Two independent sources agreeing (Docker's computed digest + three recorded sessions) is what
makes this safe to pin rather than a guess.

The default is now that verified hash, so `docker build» needs no arguments. To re-verify at any
time:

    curl -fsSL https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/resolve/main/tokenizer.json | sha256sum

A mismatch means upstream legitimately changed the file (re-pin deliberately) or something is
intercepting the download (investigate). Either way the build refuses to ship it.
