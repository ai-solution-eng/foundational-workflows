# REST API Reference

How to drive the Multimodal RAG API server directly from `curl`, Python, or any HTTP client — no HTML frontend required. You can create datasets, upload files, ingest URLs, add raw documents, delete content, and search.

The API server also ships an interactive **Swagger UI** at `/docs` on the running server (e.g. `http://localhost:8000/docs`) with every endpoint, request schema, and a "Try it out" button.

---

## 1. Basics

**Base URL:** the API server listens on port `8000`. Locally (after `kubectl port-forward deployment/rag-mcp-server 8000:8000`) it is `http://localhost:8000`. In-cluster it is the `rag-mcp-server-api` service (see [DEPLOYMENT.md](DEPLOYMENT.md)).

**Authentication:**

- **Dataset password** — for password-protected datasets send the password in the `X-Dataset-Password` request header on every call (JSON endpoints), or as a `password` form field on multipart uploads. Legacy `?password=` is accepted **only** on the media file-serving route, and only for a dataset that freshly proves password-protected — every other route takes the header (or a cached unlock) only; prefer signed `?token=` media URLs. Access logging is query-safe: the medium/large charts pin gunicorn `--access-logformat` to the path-only `%(U)s` form and the base chart’s uvicorn path installs a query-redacting access filter, so a legacy `?password=` URL is not written to the access log (it still rides the caller’s own URL/history — treat it as legacy). `POST /api/datasets/{name}/unlock` verifies the password once and caches it for ~30 min (Redis across pods), so subsequent calls can omit it. Unprotected datasets need none of this. Unlock TTLs are bounded by `RAG_UNLOCK_MAX_TTL` (default `86400` = 24 h; a deployment may set it to `0` to opt into **no-expiry** unlocks — `ttl=0` then persists until `POST /api/datasets/{name}/lock`).
- **Optional API key** — if `RAG_API_KEY` is set on the server, every `/api/*` request must carry `Authorization: Bearer <key>` or `X-RAG-Api-Key: <key>`. Health/probe routes, the HTML pages and staged media stay open; the HTML pages embed **no** credential (2026-12-21 audit Critical 2) — the SPA starts signed-out and prompts for a key (or uses SSO), and scripted callers send the header themselves. Dataset media serving is **self-authorizing, not open**: on a key-configured deployment (registry/D15/D17/OIDC/access-store/proxy identity OR a single `RAG_API_KEY`) an anonymous media fetch is refused with 403 unless it carries a valid HMAC media token or the dataset’s correct password (a valid deployment key on the request counts as authenticated); an unconfigured deployment keeps the legacy password/unlock flow. The MCP server runs its **own** middleware instead (keyed by `RAG_API_KEYS` / `MCP_API_KEYS` — see [MCP.md](MCP.md) § 1).
- **Multi-user keys → dataset ACLs (decision D15 — opt-in).** Setting `RAG_API_KEY_CLIENTS="name:key;name:key"` mints per-user keys accepted on **both** the REST and MCP surfaces, and `RAG_DATASET_ACLS="name:ds1,ds2;name2:*"` binds each name to its datasets (`*` = all). Access is **fail-closed** (a registry key with no ACL entry sees no datasets); ACL'd keys cannot reach `/api/admin/*` or create datasets unless granted `*`, while the plain deployment keys (`RAG_API_KEY` + `MCP_API_KEYS` / `RAG_API_KEYS`) keep full admin access. Default (registry unset): single-key behaviour, unchanged. Envs are re-read per request (rotation without restart).
- **Self-service dataset selection (decision D16 — opt-in, gated by `RAG_ACCESS_STORE=1`).** With the access store enabled, the checkbox model replaces operator-only grants: a key's listing shows only its EFFECTIVE datasets (grants ∪ selections — access isolation; names a key cannot use are hidden) and **selects** the ones it wants — public datasets freely, password-protected ones only with their correct password, which is then **saved per identity** (one JSON per key under `{DATA_PATH}/access/`, 0600, atomic writes under a cross-process lock) so every REST and MCP call works without sending the password again. Effective access = **operator ACL ∪ selections** (the ACL is a guaranteed floor; deselect removes only the self-added widening; `RAG_ACCESS_DENY_SELECT="ds1,ds2"` datasets can never be self-selected). Both surfaces enforce the union: the MCP tools' `_require_dataset_acl` and the REST middleware use it, and federated `"all"` expands over it. REST endpoints: `GET /api/access/selections` (the caller's state — never returns passwords), `POST /api/datasets/{name}/select` (optional `{"password": …}` — the one path exempt from the per-dataset ACL pre-check, since it is how access is gained), `POST /api/datasets/{name}/deselect`, `POST /api/access/memory-dataset` (bind/unbind the caller's ★ memory dataset server-side), `POST /api/access/playbook-dataset` (bind/unbind the caller's shared-playbook dataset server-side — see *Shared-playbook access fields* below). MCP tools: `select_dataset`, `deselect_dataset`, `set_memory_dataset`, `set_playbook_dataset`. When the store is off: byte-identical D15 behaviour (ACL'd names only, fail-closed).
- **OIDC JWT as a second credential (decision D21 — opt-in via `OIDC_ENABLED=true`).** When the deployment enables OIDC, a verified `Authorization: Bearer <jwt>` (Keycloak/UA-realm token; RS256 against the realm JWKS, `iss`/`aud`/`exp` validated) is accepted on `/api/*` as a SECOND credential resolving to the **same per-user registry identity** as that user's minted API key (join key = `preferred_username`, fallback `sub`) — a JWT-only caller gets a fail-closed identity with zero datasets and self-selects via the D16 endpoints above. JWT identities are **never admin**: `/api/admin/*` stays admin-keys-only for them (realm `groups` like `["admin"]` are UA roles, not RAG grants). Operator ACL grants apply to key and JWT alike; revoking or rotating one credential never affects the other; a `"blocked": true` overlay entry kills the JWT path (401). Through the LLM gateway (D19) a JWT is honored only as the `X-API-Key` delegated identity — the explicit `X-API-Key` still outranks a co-forwarded `Authorization: Bearer`. Chart wiring: `security.oidc.*` ([FEATURES.md § Security](FEATURES.md#security)).
- **Dataset ownership + the identity-gated frontend (decision D23, 2026-10).** Dataset creation stamps `created_by` in the dataset's `meta.json` — the caller's registry identity name; a creator authenticated by an admin deployment key stamps `admin`. The stamp drives three rules, enforced identically on REST and MCP: (1) **DELETE is owner-or-admin** (`DELETE /api/datasets/{name}` succeeds for the dataset's creator or an admin identity; everyone else gets 403) — datasets created before D23 have no `created_by` on record, so they are admin-delete-only, and ownership is never backfilled; (2) **the public toggle opens to creators** — a creator may make their own dataset public (available to every identity); non-creators are denied, and pre-D23 datasets can be made public only by an admin; (3) **listings gain `created_by` + `owned_by_me`** per row, so clients can render ownership without a second call. The whoami (`GET /api/oidc-session`) gains `is_admin: true|false` and `flags: {"can_create_datasets": …, "sso_enabled": …, "memory_dataset": <the caller's ★ binding or null>}` for authenticated callers (the anonymous shape stays exactly `{"authenticated": false}`). When the deployment enables `RAG_SSO_GATE` (chart `security.ssoGate`), the HTML pages (`/`, `/manage`, `/access`) require an authenticated identity — anonymous visitors get the minimal 401 "Sign in required" page (a `/oauth/login` link when SSO is configured); probes/health, the `/oauth/*` flow and media bytes stay exempt; disabled = byte-identical public pages. `GET /api/stats` is a NEW read-only, identity-filtered summary for the Stats tab: `{"datasets": {"total", "visible_to_you", "documents", "storage_bytes"}, "models": [...], "jobs": {"active_uploads", "recent_failures"}, "generated_at"}` — a user's numbers cover exactly their visible world (own + public datasets), an admin's cover the deployment; it never mutates anything. Full semantics: [FEATURES.md § Security](FEATURES.md#security) (D23).
- **SSO self-mint (decision D25 — env `RAG_ACCESS_SELF_MINT`; chart-default off — opt-in via `security.accessSelfMint`).** When the knob is truthy, an SSO-authenticated identity (a verified D21 Bearer JWT, a D22 SSO session cookie, or a D24 trusted-proxy identity header) may mint — and deliberately rotate — a long-lived API key for **its own** registry identity, no admin round-trip (D21 made JWT-only sign-in work; D25 closes the key loop). Guarantees: the minted key carries exactly the identity's current access (self-mint never creates or widens dataset grants; the name comes from the verified identity, never user input); an API-key-authenticated caller is always 403 (a registry key can never mint — the D17 invariant); env-authoritative and `blocked` names are refused; the key is shown exactly once and rotation kills the old key immediately. When the knob is unset the endpoints are inert (mint → 409, the whoami flag reads false) — byte-identical behaviour; the charts ship the knob OFF by default since the 2026-10-16 audit remediation (`security.accessSelfMint: false` — set `true` to opt in). Chart wiring: `security.accessSelfMint` ([FEATURES.md § Security](FEATURES.md#security), D25 subsection). The two endpoints:

  `GET /api/access/key` — the caller's owner-safe key view (masks the key like every other surface; never returns the full key):

  ```json
  {"enabled": true, "source": "jwt", "identity": "andrew",
   "has_key": true, "key_masked": "0HeC9a…",
   "datasets": ["my_dataset", "*"], "created": "2026-10-02T16:00:00Z",
   "oidc": true, "blocked": false}
  ```

  `POST /api/access/mint-key` — body optional `{"rotate": true}`; returns the FULL key exactly once, `409` when a key already exists without `rotate`:

  ```json
  {"status": "ok", "name": "andrew", "key": "Xk3vQ9mZ2pLr8sT1uW4yB6nA",
   "rotated": false, "created": "2026-10-02T16:00:00Z",
   "message": "API key minted for 'andrew' — shown only once, copy it now."}
  ```

  Keys are `secrets.token_urlsafe(18)` — 128-bit, no prefix. The whoami (`GET /api/oidc-session`) authenticated shape's `flags` gains `"self_mint": true|false`; the anonymous whoami shape stays exactly `{"authenticated": false}`.

### The /access page

`GET /access` serves a per-user key page — the key-holder's counterpart to the operator dashboard (`/`). Like `/` and `/manage` it is public: the page IS its own auth boundary. The user pastes **their own** API key (a D15 registry key, or the deployment key), and the page then makes every API call with that key as `X-RAG-Api-Key`. The server injects **no** credential into this page — nor into `/` any more (2026-12-21 Critical 2): all three HTML pages start signed-out and prompt for the key (or use SSO).

What the page does, per key:

- **Dataset list** — `GET /api/datasets` renders exactly the caller's view: ACL-filtered for registry keys (with an "n hidden by access policy" note), each row showing lock state (the `unlocked` flag reflects the caller's own unlock cache).
- **Unlock with a TTL** — per-dataset unlock form calling `POST /api/datasets/{name}/unlock` (TTL options 30 min … 24 h, plus **No expiry (0)** when the deployment opts in via `RAG_UNLOCK_MAX_TTL=0`), and a **Lock** button (`POST /api/datasets/{name}/lock`) to revoke immediately.
- **Memory-dataset star** — a per-dataset ★ marking which dataset the user's MCP client should use for long-term memory. With the access store on (chart default) it is a **server-side per-identity binding**: `POST /api/access/memory-dataset` stores it (shared PVC, 0600) and the MCP memory tools resolve dataset and password from it — it also surfaces as `flags.memory_dataset` on the whoami. `localStorage['rag-memory-dataset']` is only the store-off fallback; dataset passwords are never stored by the page. See MCP.md § 2 and MEMORY.md § 2.3.
- **Shared-playbook binding (📘)** — a second per-dataset binding naming the store where the user's new playbooks are written and from which shared playbooks are recalled. It mirrors the ★ and lives server-side per key: `POST /api/access/playbook-dataset {"dataset": name}` stores the explicit binding; omitting `dataset` (or sending `{}` / `""` / `null`) clears it so the caller follows the deployment-wide default (`RAG_PLAYBOOK_DEFAULT`) again. When shared playbooks are enabled (`RAG_PLAYBOOKS_ENABLED`, chart default on) the page shows a status line naming the effective playbook dataset / deployment default; the per-row control mirrors the ★ with glyphs **📘** (bound) and **▷** (unbound), and clicking the bound row or the **Use deployment default** button clears the explicit binding. With the access store off the status line stays (read-only note) but the per-row control is hidden (a per-key binding has nowhere to live); with the feature off both are hidden. A bound dataset that has since become inaccessible keeps the stored binding and the status says it is falling back to the deployment default. Binding the user's own memory dataset is the opt-out (playbooks then stay personal). The default shared dataset is bindable by any caller who can READ it; a custom playbook dataset must be accessible and writable. See MEMORY.md § 3.7 for resolution and the scoring allowance.

**Shared-playbook access fields.** `GET /api/access/selections` keeps its existing keys and adds four playbook fields. They are reported even when the access store is off (the feature flag is independent of `RAG_ACCESS_STORE`); a pre-feature server simply omits them, and the page treats absent fields as "feature off":

```json
{"enabled": true,
 "selections": {"team-dataset": {"selected_at": "2026-12-17T09:00:00Z", "source": "self", "has_password": false}},
 "memory_dataset": "andrew-memory",
 "playbooks_enabled": true,
 "playbook_default": "team-playbooks",
 "playbook_dataset": null,
 "playbook_effective": "team-playbooks"}
```

- `playbooks_enabled` — the deployment feature flag (`RAG_PLAYBOOKS_ENABLED`; on unless explicitly disabled).
- `playbook_default` — the deployment-wide default playbook dataset (`RAG_PLAYBOOK_DEFAULT`), or `null` when unset.
- `playbook_dataset` — the caller's STORED explicit binding (per-user keys only; `null` when none, for an admin key, or when the access store is off). It is reported even if the bound dataset has since become inaccessible.
- `playbook_effective` — the dataset the MCP playbook tools actually resolve for this caller right now: the accessible explicit binding, else the deployment default when the caller can read it, else `null`. It is `null` whenever the feature is off, and an inaccessible default is never advertised as effective.

`POST /api/access/playbook-dataset` binds or clears the explicit binding. Body `{"dataset": "team-playbooks"}`; omit `dataset` (or send `{}` / `""` / `null`) to clear:

```json
{"status": "ok", "message": "Playbook dataset bound: 'team-playbooks'.",
 "playbook_dataset": "team-playbooks", "playbook_effective": "team-playbooks"}
```

The same per-user-key guard as the memory binding applies (`_require_select_identity`): an admin/deployment key or a store-off deployment gets a **409**. Setting a dataset requires it to be accessible **and** writable, **unless** it equals the deployment default (the default shared store is bindable by any caller who can read it — the read-only team-store exception; binding does not grant write access, and emitting a playbook still needs rw); clearing carries no accessibility requirement and returns the caller to the deployment default. Both bind and clear are refused while the feature is off, and every other access-store refusal (`SelectionDenied` — inaccessible dataset, read-only non-default dataset, feature disabled) maps to a **409** with its caller-safe message. The MCP equivalent is `set_playbook_dataset`; resolution semantics are in [MEMORY.md](MEMORY.md) § 3.7 and [MCP.md](MCP.md) § 2.

Because the unlock cache is keyed per-caller (D10/D15: a registry key resolves to the stable `key:<name>` identity), an unlock made on this page is visible only to the same key — use the *same* key in your MCP client for the page and the client to share unlock state on the REST surface. The MCP surface keeps its own in-process unlock cache (see MCP.md § notes).

Throughout this document `BASE=http://localhost:8000` and `DATASET=my_dataset`.

---

## 2. Create a dataset

```bash
curl -X POST "$BASE/api/datasets" \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "my_dataset",
    "description": "My research papers",
    "caption_with_asr": false,
    "caption_with_vlm": true,
    "keep_originals": true,
    "password": "secret"
  }'
```

Response: `{"status":"ok","dataset":{...}}`

Fields (all optional except `name`):

| Field | Default | Meaning |
|---|---|---|
| `name` | — | Must match `[A-Za-z0-9._-]` and start alphanumeric |
| `description` | `""` | Free-text description |
| `caption_with_asr` | server config (`RAG_CAPTION_WITH_ASR`, chart default `true`) | Transcribe audio tracks from uploaded videos during ingestion (auto-disables when no ASR model is configured) |
| `caption_with_vlm` | server config (`RAG_CAPTION_WITH_VLM`, chart default `true`) | Describe images/videos with the VLM during ingestion (auto-disables when no VLM is configured) |
| `keep_originals` | `true` | Keep full-quality originals on disk after preprocessing |
| `password` | unset | Protect the dataset; all reads/ingests then require it |
| `rrf` | deployment default (`RAG_RRF_DEFAULT`, chart `rag.rrfDefault` — disabled by default) | Optional weighted-RRF defaults `{"dense_weight": …, "sparse_weight": …, "k": …}` (any subset; weights 0.0–10.0 clamped to 3 decimals, k 1–1000). Applied to this dataset's hybrid text searches when a search carries no explicit override. A payload equal to the global default (1.0/1.0, no k) stores nothing. |
| `contextual` | deployment default (`RAG_CONTEXTUAL_DEFAULT`, chart `rag.contextual` — disabled by default) | Enable ingest-time contextual retrieval for this dataset: one small LLM call per real-text chunk writes 1–2 sentences of document-level context, prepended as a `[Document context]:` line before embedding. Requires a VLM model (no-op without one). Affects NEW ingests only — Recreate re-contextualizes existing files. Preview the cost first: `POST /api/admin/datasets/{name}/contextual-preview`. |
| `ocr` | deployment default (`RAG_OCR_DEFAULT`, chart `rag.ocr`) | Scanned-page OCR fallback for PDFs. Omitted → server-wide default; an explicit `false` always wins. |
| `chunk` | unset (inherit the embedder model config) | Per-dataset chunk overrides: any subset of `chunk_size`, `chunk_overlap`, `code_chunk_size`, `code_chunk_overlap` (integers; sizes ≥ 1, overlaps ≥ 0; unknown keys ignored). Omitted stores nothing; `{}` clears all. Affects NEW ingests only — Recreate re-chunks existing files. |

> Naming note: dataset names are validated against `^[A-Za-z0-9][A-Za-z0-9._-]*$` (prevents path traversal).

**Python:**

```python
import httpx

resp = httpx.post(
    "http://localhost:8000/api/datasets",
    json={
        "name": "my_dataset",
        "description": "My research papers",
        "caption_with_vlm": True,
        "password": "secret",
    },
)
resp.raise_for_status()
print(resp.json())
```

### Update a dataset (dynamic captioning config)

Captioning settings are **not** frozen at create time — patch them whenever you like; they apply to subsequent ingests/retrievals (no restart, no recreate). Already-ingested content keeps its stored captions.

```bash
curl -X PATCH "$BASE/api/datasets/$DATASET" \
  -H 'Content-Type: application/json' \
  -d '{"caption_with_asr": true, "caption_with_vlm": true}'
```

Any subset of `description`, `caption_with_asr`, `caption_with_vlm`, `keep_originals`, `ocr`, `contextual`, `rrf`, `chunk` and `features` may be sent. `rrf` is query-time only (no re-ingest): patch `{"rrf": {"sparse_weight": 3.0}}` to tilt the BM25 lane for this dataset's hybrid searches, or `{"rrf": {}}` to remove the stored default (falls back to the global 1.0/1.0). `contextual` flips ingest-time contextual retrieval (rebuilds the cached RAG like the caption flags); it affects NEW ingests only — run Recreate to re-contextualize existing files.

Unknown fields are rejected with **400** (audit 2026-12-21) — a typo’d key is an error, never a silent 200.

`chunk` accepts any subset of the four chunk keys with MERGE semantics: an explicit `null` clears that one override, `{}` clears the whole block (restoring "inherit the embedder model"), and the cached RAG is rebuilt so the next ingest uses the new values. `features` is a generic per-feature opt-in block: pass `{"features": {"<name>": {...}}}` to merge feature configs (they live in `meta.json`, survive export/restore and invalidate the cached RAG); `{}` or `null` removes the whole block. `public` is **not** accepted here — use `POST /api/admin/datasets/{name}/public` (admin) or `POST /api/datasets/{name}/public` (the D23 creator path); the generic PATCH rejects `public` with 400.

---

## 3. Add content

### 3.1 Single file upload (multipart)

Supported types: PDF, image (jpg/png/gif/bmp/webp), video (mp4/mkv/avi/mov), audio (mp3/wav/flac/ogg), and text files. Files are processed (chunked / transcribed / described) and embedded into the dataset's Qdrant collection.

```bash
curl -X POST "$BASE/api/datasets/$DATASET/files" \
  -F 'file=@paper.pdf' \
  -F 'password=secret'          # only for protected datasets
```

Response: `{"status":"ok","file":"paper.pdf","chunks":17,...}`.

**Python:**

```python
import httpx

with open("paper.pdf", "rb") as f:
    resp = httpx.post(
        f"http://localhost:8000/api/datasets/{DATASET}/files",
        files={"file": ("paper.pdf", f, "application/pdf")},
        data={"password": "secret"} if protected else {},
    )
    resp.raise_for_status()
```

### 3.2 Batch upload (recommended for many files)

Returns a `job_id` immediately; poll the status endpoint until `status` is `complete` or `error`.

```bash
curl -X POST "$BASE/api/datasets/$DATASET/batch-files" \
  -F 'files=@a.pdf' -F 'files=@b.png' -F 'files=@clip.mp4' \
  -F 'password=secret'
# → {"job_id":"...","status":"uploading","total_files":3}
```

Poll progress (every 2–3 s):

```bash
curl -H 'X-Dataset-Password: secret' \
  "$BASE/api/datasets/$DATASET/upload-status/<job_id>"
```

The response contains `status`, per-file events, and aggregate counters; stop polling once `status` is `complete` or `error`.

### 3.3 Ingest from URLs (S3 / HTTP)

```bash
curl -X POST "$BASE/api/datasets/$DATASET/batch-urls" \
  -H 'Content-Type: application/json' \
  -H 'X-Dataset-Password: secret' \
  -d '{"urls": ["https://example.com/a.pdf", "s3://bucket/b.jpg"]}'
# → {"job_id":"...","status":"uploading","total_files":2}
```

Poll `GET /api/datasets/$DATASET/upload-status/<job_id>` as above. Note the server-side `INGEST_ALLOW_HOSTS` / `INGEST_BLOCK_PRIVATE_HOSTS` settings (see [README](../README.md) security table) can restrict which hosts are ingestible.

> **Ingest webhooks (opt-in).** Set `RAG_WEBHOOK_URL` and every completed ingest fires one small JSON event (`{"dataset", "doc_count", "status", "timestamp"}`) to that URL — a batch (files or URLs) fires exactly one event, not one per file. `RAG_WEBHOOK_SECRET` adds an `X-RAG-Webhook-Secret` header, and the POST is timeout-capped by `RAG_WEBHOOK_TIMEOUT` (seconds, default 5). Failures are logged, never fatal; unset `RAG_WEBHOOK_URL` (the default) means zero behaviour, and bulk replays (dataset restore/import) are muted.

### 3.4 Add raw text / structured documents

```bash
curl -X POST "$BASE/api/datasets/$DATASET/documents" \
  -H 'Content-Type: application/json' \
  -H 'X-Dataset-Password: secret' \
  -d '[
    "A plain text note",
    {"text": "A caption", "image": "https://example.com/i.jpg"},
    {"text": "Two images", "image": ["https://.../a.jpg", "https://.../b.jpg"]}
  ]'
```

Accepts a JSON array, or a single string/dict. Document dicts may mix `text`, `image`, `video`, `audio` keys; each media key takes a URL, data-URL, or list. Response:

```json
{"status": "ok", "stored_ids": ["...", "..."], "count": 2}
```

---

## 4. List and delete content

### 4.1 List documents (to find IDs)

```bash
curl -H 'X-Dataset-Password: secret' \
  "$BASE/api/datasets/$DATASET/documents?limit=100"
# → {"documents": [{"id": "9b1d...", "payload": {...}}], "count": 42}
```

`limit` defaults to 50, max 1000. Optional cursor pagination: pass `cursor` (the opaque token from a previous page's `next_cursor`) and/or `limit`; the response then also carries `next_cursor` (`null` = last page). The other endpoints that paginate are `GET /api/datasets` (`cursor`, `limit`, `catalog`) and `GET /api/memory/consolidation/jobs` (returns all of the caller's jobs; `unreadable` counts rows that could not be summarised).

### 4.2 Delete one document

```bash
curl -X DELETE -H 'X-Dataset-Password: secret' \
  "$BASE/api/datasets/$DATASET/documents/<doc_id>"
# → {"status": "ok", "deleted": "<doc_id>"}
```

> **About "deleting files":** deletion is at the **document (Qdrant point) level** — the ID you delete is the vector/point ID returned by list-documents, not a filename. This removes the entry from
> search. The on-disk original under `/data/datasets/<name>/files/` is kept (it is reused for retrieval/media display), so there is no per-file-path delete endpoint.

### 4.3 Delete the whole dataset (collection + files)

```bash
curl -X DELETE "$BASE/api/datasets/$DATASET"
# → {"status": "ok", "deleted": "my_dataset"}
```

> **Ownership (D23):** deletion is **owner-or-admin** — the dataset's `created_by`
> identity (stamped at create; admin-key creators stamp `admin`) or an admin
> identity. Other identities get 403. Datasets created before D23 carry no
> `created_by` and are admin-delete-only (ownership is never backfilled).
> Password-protected datasets additionally require the `X-Dataset-Password`
> header (or a cached unlock) exactly as before — deleting must not be easier
> than reading.

### 4.4 Download a full dataset backup

```bash
curl -H 'X-Dataset-Password: secret' \
  "$BASE/api/datasets/$DATASET/export" -o my_dataset-backup.tar.gz
```

Streams a `.tar.gz` containing `meta.json` (password hash stripped), `documents.jsonl` (every Qdrant point as `{"id","payload"}` JSON Lines), and `files/` (all on-disk files referenced by the dataset). The inverse is the management page's **Restore…** button (admin credentials only) or `POST /api/admin/datasets/import` — it takes the `.tar.gz` or an `s3://` URI from the backup bucket and re-embeds, because exports carry no vectors. Text-only export: to re-add just the documents, use `POST /documents` with the `documents/download?format=jsonl` rows, or `POST /batch-files` for the raw files.

---

## 5. Embedding-model changes and dataset recreate

Vectors are embedded at ingestion time; nothing re-embeds them later, and there is **no automatic rebuild** when you swap the embedding model. Each dataset records the embedder model + dimension in its `meta.json`; if you change the embedder the server **fails loudly** (HTTP 409) on search/ingest for existing datasets instead of silently mixing incompatible vectors. Payload-only reads (dataset listing, `GET /documents`, export) are exempt from the guard — export→import stays usable as the recovery path across a swap. To treat two model ids as the same embedder (e.g. a quantized FP8 redeploy of the same base model), set `models.embedder.extra.alias` in the chart values to the other id — datasets fingerprinted under an alias keep working without a rebuild.

To rebuild a dataset with the new embedder, drop the old collection and re-ingest its on-disk originals (this also re-records the fingerprint):

```bash
curl -X POST "$BASE/api/admin/datasets/$DATASET/recreate"
# → {"job_id":"...","status":"recreating","total_files":N}
```

Poll until `status` is `complete` or `error` (same endpoint as uploads):

```bash
curl "$BASE/api/datasets/$DATASET/upload-status/<job_id>"
```

New datasets created after the swap are unaffected (fresh collection at the new model's dimension). Delete-and-re-upload works too, but `recreate` skips the upload since the originals are already on disk.

---

## 6. Verify with a search

```bash
# Text search (GET)
curl -H 'X-Dataset-Password: secret' \
  "$BASE/api/datasets/$DATASET/search?q=aurora+borealis&top_k=5&use_reranker=true&reranker_top_k=3"

# Multimodal search (POST) — text + image/video/audio in one query
curl -X POST "$BASE/api/datasets/$DATASET/search" \
  -H 'Content-Type: application/json' \
  -H 'X-Dataset-Password: secret' \
  -d '{
    "query": {"text": "a green sky over mountains", "image": "https://example.com/photo.jpg"},
    "top_k": 10,
    "use_reranker": false
  }'
```

`GET` params: `q` (required), `top_k` (1–100, default 10), `use_reranker` (default false), `reranker_top_k` (1–50, default 3). `POST` accepts the same params in the body plus the `query` dict and an optional `password` field.

**Weighted RRF** (optional, both surfaces): `dense_weight` / `sparse_weight` (0.0–10.0, clamped to 3 decimals — rank-space tilts, NOT score multipliers; trust the order, not the magnitude) and `k` (ranking constant, 1–1000). Omitted params resolve per search: explicit override > the dataset's stored defaults (the `rrf` field above) > global default (1.0/1.0, unpinned k — the request then keeps the historical fusion form unchanged). The response carries `"rrf": {dense, sparse, k, applied}` reporting the EFFECTIVE parameters; `applied=false` when the search degraded to dense-only (hybrid off, no BM25 stats, multimodal query) rather than labelling dense results with weights. Federated `POST /api/search` deliberately takes no weight parameters — per-dataset defaults do not apply there by ruling.

**Score fields:** each result entry carries `score` plus `score_kind` describing WHAT that number is — `reranker` when a rerank pass produced it, `rrf` when it is hybrid RRF rank arithmetic, `cosine` on dense-only lanes — so a fused rank score is never read as a similarity. `embedding_score` / `reranker_score` are included when available, and a reranked hybrid hit also reports `retrieval_score` (its pre-rerank RRF score). Federated `POST /api/search` entries carry the same fields alongside `dataset`.

---

## 7. Other useful endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/datasets` | List all datasets with metadata |
| `GET` | `/api/datasets/{name}` | Get one dataset's metadata |
| `PATCH` | `/api/datasets/{name}` | Update metadata (`description`, caption flags) |
| `POST` | `/api/datasets/{name}/verify-password` | Verify a password → 200 / 401 / 403 |
| `POST` | `/api/datasets/{name}/unlock` | Unlock for ~30 min (REST cache is Redis-backed when Redis is enabled) |
| `POST` | `/api/datasets/{name}/lock` | Immediately revoke a cached unlock |
| `POST` | `/api/datasets/{name}/media-token` | Mint a short-lived dataset-scoped HMAC media token (`?token=`) so the password never travels in a URL; authenticate with `X-Dataset-Password` or a prior unlock (no `?password=` query) |
| `GET` | `/api/datasets/{name}/files/{path}` | Serve a stored file (header, `?password=`, or `?token=`) |
| `GET` | `/api/datasets/{name}/export` | Download full dataset backup (`.tar.gz`: `meta.json` + `documents.jsonl` + `files/`) — password-protected datasets require `X-Dataset-Password` (the export strips the password hash) |
| `POST` | `/api/admin/datasets/import` | Restore a dataset from an export `.tar.gz` (multipart `file`) or `{"s3_uri": ...}` (straight from the backup bucket) — re-embeds; optional `new_name` / `overwrite` / `password`; returns a `job_id`. The management page's **Restore…** button drives the same call. Size caps differ per source: `MAX_UPLOAD_BYTES` (multipart, 1 GiB default, `extraEnv` only), `MAX_REMOTE_DOWNLOAD_BYTES` (`security.maxDownloadBytes`, 1 GiB default) and `MAX_IMPORT_EXTRACT_BYTES` (8 GiB unpacked) — the export side is uncapped, so raise these before backing up a dataset bigger than they allow |
| `GET` | `/api/datasets/{name}/documents/download?format=md\|jsonl` | Download every document as one file — readable Markdown (default) or `{"id","text","metadata"}` JSONL; no binary files, heavy base64 media stripped. Password-protected datasets: `X-Dataset-Password` header or prior unlock only (no query password) |
| `POST` | `/api/admin/datasets/{name}/recreate` | Rebuild a dataset from its on-disk files with the current embedder (drops old collection, re-embeds; poll `upload-status/{job_id}`; password-protected datasets require the `X-Dataset-Password` header) |
| `POST` | `/api/admin/datasets/{name}/contextual-preview` | Cost preview for enabling contextual retrieval — a LABELED ESTIMATE (live point count ×2 for hybrid collections, one context call's token math, configured VLM name); read-only, no side effects |
| `POST` | `/api/admin/datasets/{name}/reset-password` | **Admin-only lost-password recovery**: set a fresh password (`{"new_password": "…"}`) or remove protection (`{}` / `{"new_password": null}` — never `""`). Deliberately reverses the operator-cannot-read rule for the orphaned-dataset case; every call audit-logged. Query-time: visible on all replicas within the 30s `has_password` TTL |
| `POST` | `/api/admin/datasets/{name}/migrate-tier-schema` | One-time migration of a dataset's points to the three-tier media schema (idempotent; password-gated) |
| `GET` | `/api/admin/health` | Health: model endpoints, Qdrant status + per-replica shard placement, PVC |
| `GET` | `/api/admin/models` | Discovered model names per role |
| `GET` | `/api/stats` | **D23** — read-only, identity-filtered stats for the Stats tab: dataset counts (`total` / `visible_to_you`), document count, storage bytes, model health, job state (`active_uploads` / `recent_failures`), `generated_at`. A user sees their own footprint (own + public datasets), an admin sees the deployment; never mutates anything |
| `GET` | `/api/inspector/tools` | **D27** — MCP Inspector tab: MCP `tools/list` through the session credential; `{endpoint, session_credential, tools}` (`session_credential`: `api-key`/`bearer-token`/`forwarded-jwt`/`sso-jwt`/`none` — never the credential itself). Authenticated-only |
| `POST` | `/api/inspector/call` | **D27** — invoke ONE MCP tool as the session: `{"name", "arguments"}` → `{"ok", "tool", "duration_ms", "result", "error"}`; tool-level failures (`isError`/JSON-RPC error) are 200 `ok:false`, transport failures are 502/504. Authenticated-only |
| `POST` | `/api/short-term-memory` | **Short-term memory** (opt-in `shortTermMemory.enabled`, shipped by `helm-scale-large` only) — create an ephemeral session dataset: `{"session_id": "…", "ttl_seconds"?: N, "name"?: "…"}`. Mints the non-guessable name `stm-<base32(hmac_sha256(salt, session_id))[:16]>` (explicit `name` overrides), `kind=short_term`, lifetime capped at `shortTermMemory.maxTtlHours`, granted to the creating identity only; NO password (reapable by design) and hidden from the catalog — the returned name is the only handle. Errors: 400 bad input / ttl above the cap, 409 name collision (the minted name is never echoed), 503 when `RAG_STM_NAME_SALT` is unset or the storage layer lacks lifetimes yet. Note: the per-identity quota (`RAG_STM_MAX_PER_IDENTITY`) and expired-same-session reclaim are enforced by the MCP `create_short_term_memory` tool only — this REST route does neither yet |
| `DELETE` | `/api/short-term-memory/{name}` | **Short-term memory** — explicit teardown. Owner-or-admin (D23) and refuses any dataset whose `kind != "short_term"` (409) — never a general dataset-deletion backdoor. A non-owner gets ONE generic 403 whether or not the dataset exists (no existence oracle); the specific 404 is reserved for vetted callers. A hand-set password is still demanded (no password bypass anywhere) |

## 8. Memory summary and consolidation (LLM synthesis)

The server ships an on-demand, LLM-backed consolidation suite that rewrites a growing personal memory store into fewer curated cards. It is distinct from the report-only MCP lifecycle tool `consolidate_memories` (see [MEMORY.md](MEMORY.md) § 3): the REST suite calls a chat model to merge clusters of memories, and the merged cards are written only through an admin-approved apply. Planning and previewing write nothing.

**UI.** The homepage has a **Consolidate** card (store summary, Plan, job polling, card preview and the admin Apply action) and the Admin view has a **Consolidation model** card (endpoint URL, model id, write-only API key, Test, Save, Clear).

**Memory-store resolution.** The caller’s memory dataset resolves exactly as on the MCP memory tools: the caller’s ★ binding when accessible, else the `MEMORY_DATASET` env (admins and store-off deployments use the env directly). These routes take no explicit dataset argument.

**Gates and flags.**

- `RAG_MEMORY_CONSOLIDATION_ALLOWED` (default **off**; read per call): the deployment default for **non-admin** identities. Admins, identity-less deployments and the unconfigured-registry anonymous operator may always consolidate; a per-user `allow_consolidation` override on the D17 client overlay (Admin user panel) beats the deployment default in either direction.
- `RAG_MEMORY_CONSOLIDATION_COOLDOWN_SECONDS` (default `86400`, i.e. one run per day; read per call): minimum seconds between plan runs for one identity. The daily slot is stamped when the plan starts — planning is where the model cost is incurred — and an admin can clear it.
- `GET /api/memory/summary` and the whoami `GET /api/oidc-session` `flags` expose `may_consolidate`, `is_admin`, `consolidation_cooldown_seconds` and `consolidation_cooldown_remaining_seconds`. `may_consolidate` reads `false` while no memory dataset is bound.

**Routes.**

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/api/memory/summary` | caller | Summarise the caller’s OWN memory store (never another identity’s). `{enabled, dataset, document_count, total_chars, by_project, by_kind, newest_ts, oldest_ts, may_consolidate, is_admin, cooldown_seconds, cooldown_remaining_seconds, last_run, consolidator}`; `consolidator` (deployment override config, never a key) is admin-only. With no bound memory dataset it returns `enabled: false`, `dataset: null` and zero counts. |
| POST | `/api/memory/consolidation/plan` | caller allowed to consolidate | Start a plan job for the caller’s own store. Body optional: `{"config": {...}, "cluster_timeout_s": 180}` — planner tuning (`min_cluster_size`, `records_per_card`, `max_cards_per_cluster`, `max_cluster_chars`, …; unknown keys are reported in the plan’s `ignored_config_keys`) and a per-cluster model-call timeout (10–1800 s). **403** when the identity may not consolidate; **429** during the cooldown (message carries the remaining seconds); **409** when a plan is already running for the identity; **400** when no memory dataset is bound. Returns `{job_id, dataset, cluster_timeout_s}`. |
| GET | `/api/memory/consolidation/jobs` | caller | The caller’s own consolidation jobs, newest first (an admin sees all): `{jobs, identity, unreadable}`. Survives a page reload — jobs are backed by the shared job mirror and the durable proposal copy on the PVC. |
| GET | `/api/memory/consolidation/jobs/{job_id}` | owner or admin | Poll one plan job (404 for an unknown job or another owner’s): `job_id`, `status`, `dataset`, `model`, `units_done`, `units_total`, `additions`, `deletions`, `errors`, `current`, `updated_at`, `result`, `error`, `created_at`, `completed_at`. Never returns the raw proposal. |
| GET | `/api/memory/consolidation/jobs/{job_id}/preview` | owner or admin | Sample the merged cards a plan would write: query `limit` (1–20, default 3) and `chars` (200–8000, default 1200). Returns `{job_id, cards, deletions, sources_total, sources_present, model, samples: [{index, chars, covers, merged_from, text}]}`; `sources_present` re-probes how many source ids named by the plan still exist (`null` = probe failed). 404 when no proposal is stored. |
| POST | `/api/memory/consolidation/apply` | **admin only** | Apply a COMPLETED plan, bound to its `job_id` (body `{job_id, force}`). Additions and deletions are read back from the job/durable proposal, never from the request, and protections are re-read from the live store before writing. Deletes only sources covered by a merged card’s `metadata.merged_from_ids`; `playbook` records are never deleted. **404** unknown job; **409** already applied / currently applying / not finished / no cards; `force: true` re-applies an already-applied plan. A durable `applied_at` marker makes a plan non-re-appliable after a Redis wipe. |
| GET | `/api/admin/memory/consolidation/jobs` | admin | Every consolidation job — the pending-plan review queue (`{jobs, unreadable}`), including PVC-only plans created before a rollout. |
| POST | `/api/admin/memory/consolidation/reset` | admin | Clear one user’s daily consolidation slot: body `{"identity": "<client name>"}` → `{identity, cleared}`. The escape hatch for a run that produced nothing. |
| GET | `/api/admin/memory/consolidator` | admin | Read the deployment-level consolidator model override: `{configured, url, model, has_api_key, enabled}` — the API key is NEVER returned. |
| PUT | `/api/admin/memory/consolidator` | admin | Set the override: body `{url?, model?, api_key?}`; an absent `api_key` KEEPS the stored key, `""` clears it, and `{"clear": true}` removes the override (falling back to the RAG system’s configured model). Stored at `{DATA_PATH}/access/memory-consolidator.json` (0600, atomic write under a cross-process lock); a trailing `/v1` is stripped from the URL so `url + "/v1/chat/completions"` resolves. |
| POST | `/api/admin/memory/consolidator/test` | admin | Probe an endpoint/model BEFORE saving: body optional `{url?, model?, api_key?}` (blank key = use the saved one). Runs the same model discovery the client runs; returns `{ok, url, base, model, model_present, served_models, error}`. |

---
## 9. Complete endpoint inventory

**79 method-routes over 70 distinct path templates**, extracted from the `@app.<method>` decorators in `src/multimodal_rag/api_server.py` (`GET /favicon.png` and the HTML routes included). Recount: GET 37 + POST 34 + DELETE 5 + PATCH 2 + PUT 1 = **79**; **70** unique paths both as written and after normalising `{param}` names; 8 paths carry more than one method (`/api/datasets`, `/api/datasets/{name}`, `/api/datasets/{name}/documents`, `/api/datasets/{name}/search`, `/api/admin/clients`, `/api/admin/clients/{name}`, `/api/admin/upload-history`, `/api/admin/memory/consolidator`). Routes marked **admin** require a deployment/admin identity; the `/api/admin/*` prefix is enforced by the auth middleware.

| Method | Path | Purpose |
|---|---|---|
| GET | `/metrics` | Prometheus exposition (process-local counters/histograms); unauthenticated unless `RAG_METRICS_AUTH` is set |
| GET | `/healthz` | Liveness (`{"status":"ok"}`); no model probe |
| GET | `/readyz` | Readiness: DatasetManager initialised + Qdrant `/readyz` reachable; deliberately not gated on the embedder |
| GET | `/api/admin/models` | **admin** — discovered model names per role |
| GET | `/api/admin/connections` | **admin** — live-check every configured model endpoint (`/v1/models`) |
| GET | `/api/admin/health` | **admin** — model endpoints, Qdrant status + per-replica shard placement, PVC usage |
| GET | `/api/admin/storage` | **admin** — PVC disk usage + per-dataset file-type breakdown |
| GET | `/api/admin/upload-history` | **admin** — recent upload/batch jobs |
| DELETE | `/api/admin/upload-history` | **admin** — clear upload history (optionally `?dataset=`) |
| GET | `/api/stats` | D23 read-only identity-filtered stats (own footprint for a user, deployment for an admin) |
| GET | `/api/oidc-session` | Whoami: anonymous shape `{"authenticated": false}` or identity + `is_admin` + `flags` (`can_create_datasets`, `sso_enabled`, `memory_dataset`, `self_mint`, `may_consolidate`, `is_admin`, `consolidation_cooldown_seconds`, `consolidation_cooldown_remaining_seconds`) |
| GET | `/oauth/login` | D22 browser-SSO authorization-code start (CSRF state cookie) |
| GET | `/oauth/oidc/callback` | D22 callback: code exchange + token verification + session cookie |
| GET | `/oauth/logout` | Clear the app-side SSO session cookie |
| GET | `/oauth/logged-out` | Public post-sign-out landing page |
| GET | `/api/access/key` | D25 self-mint: caller’s owner-safe (masked) key view |
| POST | `/api/access/mint-key` | D25 self-mint: mint/rotate the caller’s own key (body optional `{"rotate": true}`) |
| GET | `/api/access/selections` | D16 caller state + shared-playbook fields (`playbooks_enabled`, `playbook_default`, `playbook_dataset`, `playbook_effective`) |
| POST | `/api/datasets/{name}/select` | D16 select a dataset (optional `{"password": …}`) |
| POST | `/api/datasets/{name}/deselect` | D16 remove a self-selection |
| POST | `/api/access/memory-dataset` | D16 bind/unbind the caller’s ★ memory dataset |
| POST | `/api/access/playbook-dataset` | Bind/clear the caller’s shared-playbook dataset (📘) |
| GET | `/api/admin/clients` | **admin** — list clients (registry + observed JWT users) |
| POST | `/api/admin/clients` | **admin** — mint/rotate a client key (the only full-key response) |
| PATCH | `/api/admin/clients/{name}` | **admin** — replace dataset grants; optional `oidc`, `blocked`, `can_create_datasets`, `allow_consolidation` (null clears) |
| DELETE | `/api/admin/clients/{name}` | **admin** — revoke a client |
| POST | `/api/datasets` | Create a dataset (fields in § 2) |
| GET | `/api/datasets` | List datasets; optional `cursor`/`limit`/`catalog` pagination |
| GET | `/api/datasets/{name}` | Get one dataset’s metadata |
| PATCH | `/api/datasets/{name}` | Update metadata/caption flags/`ocr`/`contextual`/`rrf`/`chunk`/`features` |
| DELETE | `/api/datasets/{name}` | Delete dataset + Qdrant collection (owner-or-admin) |
| POST | `/api/datasets/{name}/verify-password` | Verify a password → 200 / 401 / 403 |
| POST | `/api/datasets/{name}/unlock` | Unlock for a TTL (default ~30 min; `RAG_UNLOCK_MAX_TTL` bounds it) |
| POST | `/api/datasets/{name}/lock` | Immediately revoke a cached unlock |
| POST | `/api/datasets/{name}/media-token` | Mint a short-lived dataset-scoped HMAC media token (`?token=`) |
| POST | `/api/datasets/{name}/late-interaction` | Feature D: enable/disable MaxSim late interaction (`{enabled, token_dim?}`); fails closed without `RAG_TOKEN_EMBEDDER_URL` |
| POST | `/api/datasets/{name}/public` | D23 creator path: set `{public: true\|false}` for a dataset the caller created |
| POST | `/api/admin/datasets/{name}/public` | **admin** — set `{public: true\|false}` (409 for a password-protected dataset) |
| POST | `/api/datasets/{name}/documents` | Add raw text/structured documents |
| POST | `/api/datasets/{name}/files` | Single file upload (multipart) |
| POST | `/api/datasets/{name}/batch-files` | Multi-file upload → `{job_id,...}` immediately; poll upload-status |
| POST | `/api/datasets/{name}/batch-urls` | S3/HTTP URL ingestion → `{job_id,...}`; supports `sync`, `sync_dry_run` |
| GET | `/api/datasets/{name}/upload-status/{job_id}` | Batch/recreate job status, per-file events and counters |
| GET | `/api/datasets/{name}/search` | Text search (`q`, `top_k`, rerank, metadata filters, optional RRF weights) |
| POST | `/api/datasets/{name}/search` | Multimodal or text search (JSON body) |
| POST | `/api/search` | Federated search across datasets (`datasets` or `"all"`) |
| GET | `/api/datasets/{name}/documents` | List stored documents (`cursor`, `limit` 1–1000, default 50) |
| DELETE | `/api/datasets/{name}/documents/{doc_id}` | Delete one document (Qdrant point) |
| GET | `/api/datasets/{name}/export` | Download full dataset backup (`.tar.gz`) |
| GET | `/api/datasets/{name}/documents/download` | Download all documents as `?format=md` (default) or `jsonl` |
| GET | `/api/datasets/{name}/files/{filepath:path}` | Serve a stored file (header, `?password=`, or `?token=`) |
| POST | `/api/staging` | Stage an upload for MCP tools (returns `file://`/`http://` URLs) |
| GET | `/api/staging/{staging_id}` | Download a staged file by id |
| POST | `/api/admin/datasets/{name}/reset-password` | **admin** — lost-password recovery; set or remove a password |
| POST | `/api/admin/datasets/{name}/migrate-tier-schema` | **admin** — idempotent three-tier media schema migration |
| POST | `/api/admin/datasets/{name}/backfill-search-metadata` | **admin** — idempotent `metadata.file_type` backfill + payload indexes |
| POST | `/api/admin/datasets/{name}/recreate` | **admin** — rebuild a dataset from on-disk files with the current embedder |
| POST | `/api/admin/datasets/{name}/repair-preprocessed` | **admin** — validate/regenerate broken `*_preprocessed` media; `?dry_run=true` reports only |
| POST | `/api/admin/datasets/{name}/contextual-preview` | **admin** — labeled cost estimate for enabling contextual retrieval |
| POST | `/api/admin/datasets/import` | **admin** — restore from an export (multipart or `s3_uri`); re-embeds |
| POST | `/api/short-term-memory` | Create an ephemeral `short_term` session dataset |
| DELETE | `/api/short-term-memory/{name}` | Explicit STM teardown (owner-or-admin; `kind` must be `short_term`) |
| GET | `/api/memory/summary` | Caller’s memory-store summary + consolidation flags (§ 8) |
| POST | `/api/memory/consolidation/plan` | Start a synthesis plan job (§ 8) |
| GET | `/api/memory/consolidation/jobs/{job_id}` | Poll one plan job (§ 8) |
| GET | `/api/memory/consolidation/jobs` | Caller’s plan jobs (§ 8) |
| GET | `/api/admin/memory/consolidation/jobs` | **admin** — pending-plan review queue (§ 8) |
| POST | `/api/admin/memory/consolidation/reset` | **admin** — clear an identity’s daily slot (§ 8) |
| GET | `/api/memory/consolidation/jobs/{job_id}/preview` | Sample cards a plan would write (§ 8) |
| POST | `/api/memory/consolidation/apply` | **admin** — apply a completed plan (§ 8) |
| POST | `/api/admin/memory/consolidator/test` | **admin** — probe the consolidator endpoint/model (§ 8) |
| GET | `/api/admin/memory/consolidator` | **admin** — read consolidator override, never the key (§ 8) |
| PUT | `/api/admin/memory/consolidator` | **admin** — set/clear consolidator override (§ 8) |
| GET | `/api/inspector/tools` | D27 MCP Inspector: `tools/list` via the session credential |
| POST | `/api/inspector/call` | D27 MCP Inspector: invoke one MCP tool as the session |
| GET | `/` | HTML frontend (Datasets/Access/Admin/Stats/Inspector tabs) |
| GET | `/favicon.png` | Frontend icon |
| GET | `/manage` | HTML storage management view (redirects into the Admin tab under the D23 shell) |
| GET | `/access` | Per-user Access/key page (redirects into the Access tab under the D23 shell) |
