# REST API Reference

How to drive the Multimodal RAG API server directly from `curl`, Python, or any HTTP client — no HTML frontend required. You can create datasets, upload files, ingest URLs, add raw documents, delete content, and search.

The API server also ships an interactive **Swagger UI** at `/docs` on the running server (e.g. `http://localhost:8000/docs`) with every endpoint, request schema, and a "Try it out" button.

---

## 1. Basics

**Base URL:** the API server listens on port `8000`. Locally (after `kubectl port-forward deployment/rag-mcp-server 8000:8000`) it is `http://localhost:8000`. In-cluster it is the `rag-mcp-server-api` service (see [DEPLOYMENT.md](DEPLOYMENT.md)).

**Authentication:**

- **Dataset password** — for password-protected datasets send the password in the `X-Dataset-Password` request header on every call (JSON endpoints), or as a `password` form field on multipart uploads. `POST /api/datasets/{name}/unlock` verifies the password once and caches it for ~30 min (Redis across pods), so subsequent calls can omit it. Unprotected datasets need none of this. Unlock TTLs are bounded by `RAG_UNLOCK_MAX_TTL` (default `86400` = 24 h; a deployment may set it to `0` to opt into **no-expiry** unlocks — `ttl=0` then persists until `POST /api/datasets/{name}/lock`).
- **Optional API key** — if `RAG_API_KEY` is set on the server, every `/api/*` request must carry `Authorization: Bearer <key>` or `X-RAG-Api-Key: <key>`. Health/probe routes, the HTML pages (the served page embeds the key for its JS), dataset media serving, and staged media stay open. The MCP server runs its **own** middleware instead (keyed by `RAG_API_KEYS` / `MCP_API_KEYS` — see [MCP.md](MCP.md) § 1).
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

`GET /access` serves a per-user key page — the key-holder's counterpart to the operator dashboard (`/`). Like `/` and `/manage` it is public: the page IS its own auth boundary. The user pastes **their own** API key (a D15 registry key, or the deployment key), and the page then makes every API call with that key as `X-RAG-Api-Key`. Unlike `/`, the server injects **no** key meta tag into this page — under D15 it is used with per-user keys, and embedding the deployment key would leak admin credentials onto a public page.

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

The same per-user-key guard as the memory binding applies (`_require_select_identity`): an admin/deployment key or a store-off deployment gets a **409**. Setting a dataset requires it to be accessible **and** writable, **unless** it equals the deployment default (the default shared store is bindable by any caller who can read it — the narrow score/emit allowance); clearing carries no accessibility requirement and returns the caller to the deployment default. Both bind and clear are refused while the feature is off, and every other access-store refusal (`SelectionDenied` — inaccessible dataset, read-only non-default dataset, feature disabled) maps to a **409** with its caller-safe message. The MCP equivalent is `set_playbook_dataset`; resolution semantics are in [MEMORY.md](MEMORY.md) § 3.7 and [MCP.md](MCP.md) § 2.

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

Any subset of `description`, `caption_with_asr`, `caption_with_vlm`, `keep_originals`, `ocr`, `contextual`, `rrf` may be sent. `rrf` is query-time only (no re-ingest): patch `{"rrf": {"sparse_weight": 3.0}}` to tilt the BM25 lane for this dataset's hybrid searches, or `{"rrf": {}}` to remove the stored default (falls back to the global 1.0/1.0). `contextual` flips ingest-time contextual retrieval (rebuilds the cached RAG like the caption flags); it affects NEW ingests only — run Recreate to re-contextualize existing files.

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

`limit` defaults to 50, max 1000.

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
| `POST` | `/api/datasets/{name}/media-token` | Mint a short-lived dataset-scoped HMAC media token (`?token=`) so the password never travels in a URL |
| `GET` | `/api/datasets/{name}/files/{path}` | Serve a stored file (header, `?password=`, or `?token=`) |
| `GET` | `/api/datasets/{name}/export` | Download full dataset backup (`.tar.gz`: `meta.json` + `documents.jsonl` + `files/`) — password-protected datasets require `X-Dataset-Password` (the export strips the password hash) |
| `POST` | `/api/admin/datasets/import` | Restore a dataset from an export `.tar.gz` (multipart `file`) or `{"s3_uri": ...}` (straight from the backup bucket) — re-embeds; optional `new_name` / `overwrite` / `password`; returns a `job_id`. The management page's **Restore…** button drives the same call. Size caps differ per source: `MAX_UPLOAD_BYTES` (multipart, 1 GiB default, `extraEnv` only), `MAX_REMOTE_DOWNLOAD_BYTES` (`security.maxDownloadBytes`, 1 GiB default) and `MAX_IMPORT_EXTRACT_BYTES` (8 GiB unpacked) — the export side is uncapped, so raise these before backing up a dataset bigger than they allow |
| `GET` | `/api/datasets/{name}/documents/download?format=md\|jsonl` | Download every document as one file — readable Markdown (default) or `{"id","text","metadata"}` JSONL; no binary files, heavy base64 media stripped |
| `POST` | `/api/admin/datasets/{name}/recreate` | Rebuild a dataset from its on-disk files with the current embedder (drops old collection, re-embeds; poll `upload-status/{job_id}`; password-protected datasets require the `X-Dataset-Password` header) |
| `POST` | `/api/admin/datasets/{name}/contextual-preview` | Cost preview for enabling contextual retrieval — a LABELED ESTIMATE (live point count ×2 for hybrid collections, one context call's token math, configured VLM name); read-only, no side effects |
| `POST` | `/api/admin/datasets/{name}/reset-password` | **Admin-only lost-password recovery**: set a fresh password (`{"new_password": "…"}`) or remove protection (`{}` / `{"new_password": null}` — never `""`). Deliberately reverses the operator-cannot-read rule for the orphaned-dataset case; every call audit-logged. Query-time: visible on all replicas within the 30s `has_password` TTL |
| `POST` | `/api/admin/datasets/{name}/migrate-tier-schema` | One-time migration of a dataset's points to the three-tier media schema (idempotent; password-gated) |
| `GET` | `/api/admin/health` | Health: model endpoints, Qdrant status + per-replica shard placement, PVC |
| `GET` | `/api/admin/models` | Discovered model names per role |
| `GET` | `/api/stats` | **D23** — read-only, identity-filtered stats for the Stats tab: dataset counts (`total` / `visible_to_you`), document count, storage bytes, model health, job state (`active_uploads` / `recent_failures`), `generated_at`. A user sees their own footprint (own + public datasets), an admin sees the deployment; never mutates anything |
| `GET` | `/api/inspector/tools` | **D27** — MCP Inspector tab: MCP `tools/list` through the session credential; `{endpoint, session_credential, tools}` (`session_credential`: `api-key`/`bearer-token`/`forwarded-jwt`/`sso-jwt`/`none` — never the credential itself). Authenticated-only |
| `POST` | `/api/inspector/call` | **D27** — invoke ONE MCP tool as the session: `{"name", "arguments"}` → `{"ok", "tool", "duration_ms", "result", "error"}`; tool-level failures (`isError`/JSON-RPC error) are 200 `ok:false`, transport failures are 502/504. Authenticated-only |
| `POST` | `/api/short-term-memory` | **Short-term memory** (opt-in `shortTermMemory.enabled`, shipped by `helm-scale-large` only) — create an ephemeral session dataset: `{"session_id": "…", "ttl_seconds"?: N, "name"?: "…"}`. Mints the non-guessable name `stm-<base32(hmac_sha256(salt, session_id))[:16]>` (explicit `name` overrides), `kind=short_term`, lifetime capped at `shortTermMemory.maxTtlHours`, granted to the creating identity only; NO password (reapable by design) and hidden from the catalog — the returned name is the only handle. Errors: 400 bad input / ttl above the cap, 409 name collision (the minted name is never echoed), 503 when `RAG_STM_NAME_SALT` is unset or the storage layer lacks lifetimes yet |
| `DELETE` | `/api/short-term-memory/{name}` | **Short-term memory** — explicit teardown. Owner-or-admin (D23) and refuses any dataset whose `kind != "short_term"` (409) — never a general dataset-deletion backdoor. A non-owner gets ONE generic 403 whether or not the dataset exists (no existence oracle); the specific 404 is reserved for vetted callers. A hand-set password is still demanded (no password bypass anywhere) |

Full endpoint inventory: [FEATURES.md](FEATURES.md) § API Server.