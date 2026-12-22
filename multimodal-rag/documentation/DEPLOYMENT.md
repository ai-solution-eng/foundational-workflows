# Deployment Guide

Deployment on PCAI is a **values** problem. The chart is packaged and imported into PCAI once; from then on the operator's only surface is the chart's values in the PCAI *Helm Values* editor. This guide states that contract, then the prerequisites that cannot be values (Secrets and cluster objects), then the values themselves, then import, upgrade and troubleshooting.

<div align="center"><img src="./images/deployment_flow-1.png" width="900" alt="Deployment architecture: clients -> Istio gateway/oauth2-proxy -> API server + MCP sidecar + embed-batcher + Redis -> Qdrant cluster + PVC -> MLIS model endpoints, with security layers annotated"></div>

> **Section map for older references.** The chart's `values.yaml` header comments and the example values files predate this restructure and cite section numbers: `§2` is now **§3 (Values)**, `§5b` is now **§3.5 (the identity stack)** and **§3.9 (deployment profiles)**, and `§7b` is now **§3.8 (S3, backups and watched sources)**. Everything they describe is unchanged.

## 1. The deployment contract

1. **The chart is packaged and imported into PCAI once.** The deliverable is a chart tarball — `rag-mcp-server-7.2.0.tar.gz`, `rag-mcp-scale-medium-7.2.0.tar.gz` or `rag-mcp-scale-large-7.2.0.tar.gz` — imported through AI Essentials / an `EzAppConfig`. PCAI uploads it to ChartMuseum and its own controller installs it. You do not run `helm install`.
2. **The operator's only surface is the values editor.** Every site-specific decision must be a value: model endpoints, key Secret names, PVC sizes, identity posture, ingress endpoint, S3 wiring. No template edits, no post-render patching, no editing rendered manifests — an edited object is reverted by the next apply.
3. **What PCAI does for you.** It substitutes the domain placeholder in submitted values (the deployed release stores the resolved endpoint), renders the Istio `VirtualService` and the `ezua` block, creates the namespace, and applies the platform's admission policies.
4. **What you must do out-of-band**, because it cannot be a value: create the **Secrets** (§2.1) and make sure the **cluster objects** the chart attaches to exist (§2.2).
5. **Upgrade = import the new chart version, keep the values, re-apply** (§6). Rollback = re-apply the previous chart version with the same values.
6. **`/healthz` is not the acceptance test.** The release can be Ready while media URLs are wrong, the network zone silently denies Prometheus, or the SSO stack is half-enabled. §5 lists what to check.

**Secondary path, for developers only.** `helm template` / `helm upgrade` from a checkout is how the charts are validated, not how they are deployed. It has one trap the PCAI path does not: a raw `helm upgrade -f helm/values-examples/values.g2.yaml` passes the literal domain placeholder through, the Istio validation webhook denies the `VirtualService` (invalid host), and the release marks `failed` after earlier objects have already applied. Resolve the placeholder first (`sed "s/.../<site-domain>/g" values.g2.yaml > values.resolved.yaml`). The plain-Helm equivalents are collected in §6.1.

## 2. Prerequisites

Ordered by what blocks an install soonest. Everything in this section is **outside** the chart: if it is missing, no values edit fixes it.

### 2.1 Secrets the operator creates

The chart ships **no key material** (P0-7). It creates exactly one Secret of its own — `<deployment.name>-model-keys` (default `rag-mcp-server-model-keys`) — and that Secret holds both the REST keys and the seeded model/S3/Redis keys. Everything else is a Secret **you** own and reference by name.

| Secret | Keys | Consumed by | Why it exists | Fails how without it | Create with |
|---|---|---|---|---|---|
| `security.existingSecret` (recommended; example name `rag-platform-keys`) | `RAG_API_KEY`, `MEDIA_TOKEN_SECRET` (key names configurable via `security.existingSecretApiKey` / `security.existingSecretMediaTokenKey`) | both containers, via `secretKeyRef` | the REST API key and the HMAC secret that signs short-lived media URLs | **no `MEDIA_TOKEN_SECRET` → both containers refuse to start** (the legacy clear `?password=` media URLs were removed, so the secret is not optional); no API key → the D20 fail-closed posture (anonymous callers reach only the memory dataset) | `kubectl -n <ns> create secret generic rag-platform-keys --from-literal=RAG_API_KEY="$(openssl rand -hex 16)" --from-literal=MEDIA_TOKEN_SECRET="$(openssl rand -hex 32)"` |
| `<deployment.name>-model-keys` | `MODEL_EMBEDDER_API_KEY`, `MODEL_RERANKER_API_KEY`, `MODEL_VLM_API_KEY`, `MODEL_ASR_API_KEY`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `REDIS_PASSWORD`, `QDRANT_API_KEY`, `EMBED_BATCHER_TOKEN`, plus the REST keys above | API + MCP containers, embed-batcher, Qdrant StatefulSet, all CronJobs (`envFrom` + mounted at `/etc/rag/secrets`) | the chart-managed store for every deployment credential, including the internal service-auth keys | created **by the chart** — do not create it yourself, and **never delete it**: the REST keys and the sticky state live there | chart-managed; seeded from `modelSecrets.*ApiKey` / `s3.*` / `redis.password` / `qdrant.apiKey` / `embedBatcher.token` on first install (the internal keys are generated sticky when empty) |
| `modelSecrets.existingSecret` (optional, recommended for key-material hygiene) | the canonical names above (model keys, S3, Redis, **plus the internal service-auth keys `QDRANT_API_KEY` and `EMBED_BATCHER_TOKEN`**), optionally `MODEL_<ROLE>_URL` endpoint overrides | same as above — wired **last** in `envFrom` and in `CONFIG_DIR`, so every key it carries wins | keeps key material out of values entirely | the Secret is hard-wired: a **missing** Secret name (typo, wrong namespace) = `CreateContainerConfigError` on every workload | build from the tracked full-scope placeholder template `helm*/values-examples/secrets.template.yaml` (identical in all three charts; G2 companion `helm-scale-large/values-examples/secrets.g2.yaml`), fill it OUTSIDE git, then `kubectl apply -n <ns> -f secrets.<site>.yaml` |
| `mcp.apiKey.existingSecret` (optional) | one key, name from `mcp.apiKey.existingSecretKey` (default `api-keys`) holding a comma-separated list | the MCP container | gates every `/mcp` request on `X-API-Key` / Bearer | **unset → MCP runs open** with a loud startup warning (the REST-side D20 fail-closed still applies) | `kubectl -n <ns> create secret generic mcp-fleet-apikeys --from-literal='api-keys=<key1>,<key2>'` |
| `backups.protectedPasswords.existingSecret` (optional) | one key per dataset **name**, value = that dataset's password | the backup CronJob (mounted read-only) | lets scheduled backups export password-protected datasets | those datasets are **skipped** with a loud `SKIP-PROTECTED` log line naming the missing key; the rest of the backup succeeds | `kubectl -n <ns> create secret generic rag-dataset-passwords --from-literal=<dataset-name>=<password>` |
| `metrics.serviceMonitorBearerSecret` (optional) | a key holding a valid API key (default `RAG_API_KEY`; `metrics.serviceMonitorBearerSecretKey` names the key) | the rendered ServiceMonitor | lets Prometheus scrape a deployment with `security.metricsAuth: true`; when left empty the ServiceMonitor automatically presents the chart-managed `RAG_API_KEY` (or `security.existingSecret` / `existingSecretApiKey`) as its bearer | the scrape 401s and targets go down | create the Secret, then set the value |

Two rules that decide most of the pain:

- **Precedence, REST keys:** `security.existingSecret` > inline `security.apiKey` / `mediaTokenSecret` > the stored release value > **fresh auto-generation on first install**. So the common case needs no pre-created Secret at all — but a GitOps/offline render does (see §3.10).
- **Precedence, model/S3/Redis keys: sticky in the opposite direction** — the value already stored in `<deployment.name>-model-keys` WINS on every upgrade and the values entries are only the **seed**. A values edit to an already-seeded key is inert; delete the Secret to reseed, or rotate out-of-band. Rotation runbook: `helm/ROTATION.md`.

**User-secret mode (`modelSecrets.existingSecret`) and the internal service-auth keys.** In this mode the chart **never generates** key material: whatever the Secret carries wins per-key, and anything it omits falls back to the chart-managed copy — which is **empty** for a credential that was never generated there. `QDRANT_API_KEY` (all charts), `EMBED_BATCHER_TOKEN` (large chart, batcher enabled) and `REDIS_PASSWORD` (scale charts) therefore have to be in the user Secret — the full-scope template `helm*/values-examples/secrets.template.yaml` (and the G2 companion `secrets.g2.yaml`) carries all of them with `<FILL:...>` placeholders — or pinned via the values seeds `qdrant.apiKey` / `embedBatcher.token` / `redis.password`; otherwise **Qdrant and the embed-batcher run open** (no auth) even though the chart generated keys for them in chart-managed mode. Verify with `kubectl -n <ns> exec deploy/<release> -c rag-mcp-server -- env | grep -cE '^(QDRANT_API_KEY|EMBED_BATCHER_TOKEN)=.+'` → `2` on the large chart, `1` on base/medium. Apply/rotation semantics: the app pods' `CONFIG_DIR` watcher picks up mounted-Secret changes in ~15 s, but the Qdrant StatefulSet and Redis read their env only at process start — after changing `QDRANT_API_KEY` / `EMBED_BATCHER_TOKEN` / `REDIS_PASSWORD`, apply the Secret and roll `deployment/<release> deployment/<release>-embed-batcher statefulset/<release>-qdrant` (CronJob pods read the Secret fresh on each run).

### 2.2 Patches and cluster objects

These are the things that are not values. The first four are rendered by the chart but **attach to platform objects you must already have**; the rest are objects you create.

| Object | Why it is required | What breaks without it | Verify |
|---|---|---|---|
| Namespace + an RWX StorageClass (default `gl4f-filesystem`) | the data PVC is mounted **concurrently** by several consumers, which is why the claim must be `ReadWriteMany`: the root init container (`fix-pvc-permissions`, which chowns the tree), the `rag-api-server` and `rag-mcp-server` containers in the same pod, and — on the scale charts — every API replica (2 or 4 pods) mounts the same claim. **No CronJob mounts it**: the backup and watched-source jobs reach datasets through the REST API. The Qdrant claims come from the same class (RWO per replica on the scale charts) | PVCs stay `Pending` and every pod stays unschedulable — the release never reaches Ready | `kubectl -n <ns> get pvc` → all `Bound` |
| Istio gateway `istio-system/ezaf-gateway` | the rendered `VirtualService` binds to it; `ezua.virtualService.istioGateway` names it | render fails while `ezua.enabled` and the endpoint is unset; with a wrong gateway name the route is never programmed and the endpoint 404s | `kubectl -n <ns> get virtualservice` shows the host; open the endpoint |
| oauth2-proxy provider (`oauth2-proxy` in `istio-system`, or the platform's equivalent) | the rendered `AuthorizationPolicy` (`ezua.authorizationPolicy.enabled`, default `true` — **on in both shipped site profiles, G2 included**) names that provider. It selects only the ingressgateway pods, so it protects the gateway path and **not** a direct ClusterIP call | the policy is ineffective: no 401/redirect at the gateway, so the app is reachable unauthenticated through the ingress (and the D21 token assertion becomes the only boundary — see §3.5) | unauthenticated browser request to the endpoint must redirect or 401, not render the app |
| Kyverno (EzAF admission) | a **pre-install hook** creates a `ClusterPolicy` that labels Deployments and Services in the release namespace with `hpe-ezua/type: vendor-service` and `hpe-ezua/app: rag-mcp-server` | the EZUA ingress does not discover the service → **404 at the VirtualService endpoint**, and the app-catalog card shows **Unknown** (catalog status is derived from labeled **pods**) | `kubectl -n <ns> get deploy,svc --show-labels | grep vendor-service` |
| `networkPolicy` (opt-in; the template and the values surface are **identical in all three charts**) | the ingress allowlist; once enabled, anything unmatched is **denied**. Besides the API/MCP pod, the chart renders per-service policies that select **Qdrant** (admits Qdrant peers for raft/internal traffic, all this release’s workload pods — app, reaper, and the backup/watched-sources `/readyz` init gates — on HTTP/gRPC), **Redis** (when enabled; admits only the API pod — `app.kubernetes.io/component: api`) and the **embed-batcher** (when enabled; admits the API pod and the stm-reaper pod); egress stays unrestricted. **Node-originated kubelet probes / `kubectl port-forward` are admitted only through `networkPolicy.probeCidrs`** (default `[]`): when set, those ipBlocks apply to **every** selected workload — API/MCP (`http`+`mcp`), Qdrant (HTTP), Redis and the embed-batcher — with `probeExceptCidrs` carving the pod CIDR back out. Entry validation (when the zone is enabled): every entry in both lists must be a non-blank `<address>/<prefix>` CIDR with a **numeric prefix ≤ `/128`** — blank, malformed or prefix-less entries fail the render; a `probeCidrs` prefix **shorter than `/8`** (`0.0.0.0/0`, `::/0`, `/1`–`/7`) is rejected **unless** `probeExceptCidrs` holds a non-empty carve-out — so `0.0.0.0/0` + a pod-CIDR `probeExceptCidrs` is accepted (broad range, with cross-namespace pod traffic carved back under the namespace rules). With `networkPolicy.enabled: true` and an empty `probeCidrs` the render **fails** unless `networkPolicy.allowNoProbeRelief: true` explicitly accepts that node probes/port-forward are not admitted | an unlisted in-cluster caller times out (deny by absence); an unlisted Prometheus scrape namespace dies **silently**; non-release pods lose direct access to Qdrant/Redis/embed-batcher; enabling the zone without `probeCidrs` (or `allowNoProbeRelief: true`), or with a blank/prefix-less/sub-`/8`-without-carve-out probe entry, fails the render | from an allowed namespace: HTTP 200 on `service:port/mcp`; from any other: timeout; kubelet probes and `kubectl port-forward` work only when `probeCidrs` covers the node IPs (or the CNI exempts host-originated traffic) |
| `backups.bucket` (a bare bucket name) | the backup CronJob uploads there; MinIO/S3 does **not** auto-create buckets | the backup run fails until the next tick, every tick | create it once from a running pod (the pod already carries the credentials); see §3.8 |
| S3 prefixes / buckets for batch ingest | `watchedSources.sources[].prefixes` must be existing `s3://` directory URLs | the CronJob logs a per-source failure (the run is fail-soft, one bad source does not kill the others) | `kubectl -n <ns> create job --from=cronjob/<release>-watched-sources <name>` and read the log |
| The LLM-gateway relay namespace (only with the network zone on) | every unlisted namespace is denied | the gateway's MCP calls time out — **list it first** when you build the allowlist | relay tool call returns, not 504 |

**Turning the network zone on.** The template is byte-identical in all three charts (same file, same values surface), so this procedure is the same at every chart size — the only per-chart difference is which callers you must list, since the scale charts add Redis and the embed-batcher in the release namespace (covered by `sameNamespace`). Six steps:

1. `kubectl get ns` to find the namespaces that must reach the service.
2. Append them to `networkPolicy.authorizedClients.namespaces`. **Keep the Prometheus scrape namespace in the list** — an unlisted scrape namespace dies silently, so check the target list after enabling. (The per-service Qdrant/Redis/embed-batcher policies do not take namespace callers: only this release's own pods, plus node-originated probes/`kubectl port-forward` via `probeCidrs` (step 3), reach those ports.)
3. **Configure probe relief — required when the zone is on.** Kubelet probes and `kubectl port-forward` originate at the **node**, so no pod selector can admit them: list your node IPs/CIDRs in `networkPolicy.probeCidrs` (one `/32` per node works; the hardened overlay ships placeholders), and — when using a broad range such as `0.0.0.0/0` — carve the pod CIDR back out with `networkPolicy.probeExceptCidrs` so cross-namespace pod traffic stays governed by the namespace rules. Probe relief applies to **every** selected workload: the API/MCP pod, Qdrant, Redis and the embed-batcher. Entries in either list must be non-blank `<address>/<prefix>` CIDRs with a **numeric prefix ≤ `/128`** (blank, malformed or prefix-less entries fail the render); a `probeCidrs` prefix **shorter than `/8`** (`0.0.0.0/0`, `::/0`, `/1`–`/7`) fails the render **unless** `probeExceptCidrs` carries a non-empty carve-out — so `probeCidrs: [0.0.0.0/0]` is valid only alongside `probeExceptCidrs: [<pod CIDR>]` (broad range allowed when the pod CIDR is carved back out); a broad range with an empty `probeExceptCidrs` fails. The render **fails** when `networkPolicy.enabled: true` and `probeCidrs` is empty; set `networkPolicy.allowNoProbeRelief: true` only to explicitly accept that node-originated probes/port-forward are not admitted (e.g. a CNI that exempts host traffic).
4. Leave `ezua.virtualService.enabled: true` — the browser path through the edge gateway is a feature of this posture, not a break-glass.
5. Apply through the values editor.
6. Verify from both sides: an allowed namespace gets HTTP 200 from `service:port/mcp`, any other times out, browsers still reach the UI through the gateway, and every pod's kubelet probes / `kubectl port-forward` work (step 3; on strict CNIs an empty `probeCidrs` leaves pods NotReady).

The full hardened profile is `helm/values-examples/values-hardened-g2.yaml` (an **overlay** to merge into a profile file, not a standalone values document). Note the edge-pod label trap it documents: edge pods carry `app: istio-ingressgateway` — `ezaf-gateway` is the Gateway CR name, not a pod label. Do not "fix" that back.

### 2.3 External dependencies

Prove reachability **from inside the cluster**, not from your laptop — the pod's network position, DNS and egress policy are what matter.

| Dependency | Required? | Prove it from the cluster | Failure mode if wrong |
|---|---|---|---|
| Embedder endpoint (`models.embedder.url` or `MODEL_EMBEDDER_URL`) | **required** | `kubectl -n <ns> exec deploy/<deployment.name> -- python -c "import os,httpx;print(httpx.get(os.environ['MODEL_EMBEDDER_URL'].rstrip('/')+'/v1/models', timeout=10).status_code)"` | startup aborts (missing URL) or the `/v1/models` probe 401s and the pod **CrashLoopBackOffs** |
| Reranker / VLM / ASR | optional | same probe against their URLs | a warning at startup, the feature degrades (no rerank / no caption / no transcript) — never a crash |
| Qdrant | bundled | `/readyz` on the app; `kubectl -n <ns> get sts` | the pod starts but every dataset call fails |
| S3 / MinIO | only for URL ingest, watched sources, backups | `kubectl -n <ns> exec deploy/<deployment.name> -- python -c "import boto3,os;print(boto3.client('s3',endpoint_url=os.environ['S3_ENDPOINT_URL']).list_buckets())"` | ingest/backup fails per object; the error names the endpoint |
| Keycloak / UA realm (only with D21/D22) | optional | `kubectl -n <ns> exec deploy/<deployment.name> -- python -c "import os,httpx;print(httpx.get(os.environ['OIDC_JWKS_URL'],timeout=5).status_code)"` | JWT verification fails 401; the app logs a loud startup warning when the issuer is unset |
| An HTTP(S) proxy, if model traffic must traverse one | site-specific | the same probes **with** the proxy envs set via `extraEnv` | the probes hang; note that the SSRF DNS-rebinding pin is skipped when a proxy performs egress DNS |

### 2.4 The model-keys Secret is not the platform Secret

Two different objects, easily confused:

- `<deployment.name>-model-keys` — created **by the chart**, holds the REST keys plus the seeded model/S3/Redis keys. Retrieve the API key from it; never delete it.
- `security.existingSecret` / `modelSecrets.existingSecret` — created **by you**, referenced by name. If one is named but absent, the pods fail loudly (`CreateContainerConfigError`), which is the intended behaviour: a silent fallback to an insecure default would be worse.

## 3. Values

All configuration lives in the chart's values. This section is the shape of the file and the reasoning per group; the complete knob-by-knob reference (defaults, env var names, what changing each one does) is [CONFIGURATION.md](CONFIGURATION.md).

### 3.1 Required values

Four values decide whether the release works at all:

| Value | Why | Failure if wrong |
|---|---|---|
| `models.embedder.url` | the only truly required model — every ingest and every text search goes through it | startup aborts (no URL) or `/v1/models` 401 → CrashLoopBackOff |
| `security.existingSecret` (or inline keys) | see §2.1 | no media secret → containers refuse to start |
| `ezua.virtualService.endpoint` | the route host, and the source of `MEDIA_BASE_URL` | **render fails** while `ezua.enabled`; an empty `MEDIA_BASE_URL` makes MCP media URLs relative paths a chat client cannot render |
| `persistence.data.size` / `persistence.qdrant.size` | sized to the corpus; the Qdrant claim is **immutable** after install | resizing later means deleting the StatefulSet and re-indexing |

### 3.2 Models

Each model role has the same shape — `name`, `url`, `className`, optional `extra` kwargs. An empty `url` disables that role at startup (a warning, not a crash).

```yaml
models:
  embedder:                       # REQUIRED
    name: RamManavalan/Qwen3-VL-Embedding-8B-FP8
    url: "https://<embedder-endpoint>"
    className: MultiModalEmbeddings
    extra:
      embedding_dim: 4096
      chunk_size: 2048            # tokens per chunk (text)
      chunk_overlap: 256
      code_chunk_size: 8192       # structured types: code/json/xml/yaml
      code_chunk_overlap: 512
      tokenizer_name: Qwen/Qwen3-VL-Embedding-8B
      tokenizer_type: HuggingFace
      alias: Qwen/Qwen3-VL-Embedding-8B   # fingerprint alias so datasets indexed under the old id survive an FP8 swap
  reranker:                       # optional
    name: Qwen/Qwen3-VL-Reranker-8B
    url: "https://<reranker-endpoint>"
    className: MultiModalReranker
  vlm:                            # optional — also drives captions and contextual retrieval
    name: Qwen/Qwen3.8-27B-FP8
    url: "https://<vlm-endpoint>"
  asr:                            # optional — audio transcription
    name: CohereLabs/cohere-transcribe-2.0
    url: "https://<asr-endpoint>"
```

The image bundles **no model weights** — every role is a remote OpenAI-compatible endpoint. `rag.remote` switches between in-cluster service DNS (`.svc.cluster.local`) and external URLs. Remote model clients **verify TLS by default** against the system trust store; set `security.oidc.platformCa.*` (or `REMOTE_CA_BUNDLE`) to pin PCAI's private CA bundle — a configured bundle path that does not exist **fails closed** (`RuntimeError` when a remote model is built, unless `REMOTE_TLS_INSECURE` is explicitly set). For self-signed endpoints with no pinnable CA, opt out explicitly with `rag.remoteInsecureTls: true` (`REMOTE_TLS_INSECURE=true`); it is off by default and renders `REMOTE_TLS_INSECURE: "true"` only when true.

Model API keys are **not** here — they go in the Secret (§2.1), either seeded from `modelSecrets.*ApiKey` or supplied wholesale through `modelSecrets.existingSecret`.

### 3.3 Storage

```yaml
persistence:
  data:
    size: 200Gi                    # uploaded files + dataset metadata + access/ and staging/
    storageClass: gl4f-filesystem  # must be RWX-capable
    accessMode: ReadWriteMany      # RWO breaks the multi-container / multi-pod share
  qdrant:
    size: 150Gi
    storageClass: gl4f-filesystem
    accessMode: ReadWriteMany      # volumeClaimTemplate mode (scale charts: ReadWriteOnce per replica)
    mountReadOnly: true            # API/MCP pods mount it read-only for /api/admin/health disk reporting
```

The data PVC is annotated `helm.sh/resource-policy: keep` and survives uninstall. The Qdrant PVCs are created from the StatefulSet's `volumeClaimTemplates`; **all three charts** set `persistentVolumeClaimRetentionPolicy: {whenDeleted: Retain, whenScaled: Retain}`, so the Qdrant PVCs survive both uninstall and scale-down. Deleting them is an explicit action that **wipes the vectors**:

```bash
kubectl -n <ns> get pvc -l app=rag-mcp-server-qdrant        # claims are data-<release>-qdrant-<n>
kubectl -n <ns> delete pvc -l app=rag-mcp-server-qdrant
```

**Both Qdrant claim fields are immutable** — see §6.

### 3.4 Security knobs

All of these render into the ConfigMap as hardening env vars; defaults are in `helm/values.yaml`.

| Key | Default | Effect |
|---|---|---|
| `security.mediaTokenTtl` | `3600` | Lifetime (seconds) of the HMAC token on a returned media URL |
| `security.maxDownloadBytes` | `1073741824` (1 GiB) | Per remote/S3 download cap — the stream is aborted past it (SSRF blast-radius guard) |
| `security.archiveMaxTotalBytes` / `archiveMaxMemberBytes` / `archiveMaxEntries` | 2 GiB / 1 GiB / 10000 | Zip/tar/rar unpacked-size and entry caps, nested archives included (zip-bomb guard) |
| `security.mediaAllowPathPrefixes` | `/data/datasets:/data/staging` | The `file://` prefixes the MCP `inspect_media` / audio-query tools may read; fail-closed when unset |
| `security.blockPrivateHosts` | `true` | Reject http(s) URLs that resolve to private/link-local ranges — for ingest **and** query-time media. Query-time exempts only the deployment's own media surface (`MEDIA_BASE_URL` origin + `/api/datasets/<ds>/files/<file>` path; with it unset, loopback on port 8000 with that path shape) — not arbitrary loopback. Every fetch connects to the IP the policy validated (DNS-rebinding pin) |
| `security.ingestAllowHosts` | `''` | Comma-separated host allowlist for http(s) ingest. **Interacts with `MEDIA_BASE_URL`** — see below |
| `security.pwMaxFailures` / `pwFailWindow` | `10` / `300` | Password-failure throttle per identity (429), REST and MCP unlock alike |
| `security.trustProxyIdentity` | `false` (charts ship it, site examples set `true`) | **D24** — accept the auth proxy's identity headers as a presented credential (one of the D25 mint sources). Set `true` **only** behind an enforcing proxy that overwrites them on every request; a direct caller could otherwise spoof the header, and with D25 on a spoofed identity could mint keys |
| `security.enforcingProxySignal` | `''` | **P0-1 proof material.** When set, proxy-identity requests must also carry `X-Enforcing-Proxy` with exactly this value. Unwired proxy = the feature is lost, never silently trusted |
| `security.metricsAuth` | `false` | Require an API key on `/metrics`. While `false` and the VirtualService renders, it answers an external exact `/metrics` with **404** at the gateway (in-cluster scrapes unaffected); with `true` the ServiceMonitor auto-wires the chart-managed `RAG_API_KEY` (or `security.existingSecret`) as bearer unless `metrics.serviceMonitorBearerSecret` is set |
| `security.requirePinnedKeys` | `false` | **GitOps guard** — fail the render when no source (stored release value, user Secret or values key) provides the generated/sticky credentials: `RAG_API_KEY` + `MEDIA_TOKEN_SECRET` (all charts), `QDRANT_API_KEY`, and — where enabled — `REDIS_PASSWORD` (scale charts) and `EMBED_BATCHER_TOKEN` (large, batcher enabled). Each generated key has an explicit `allowUnauthenticated` opt-out that skips its guard. See §3.10 |
| `rag.ocr` | `false` | OCR fallback for scanned PDFs (a per-dataset flag still wins) |
| `rag.captionWithVlm` / `captionWithAsr` | `true` | Caption/transcribe at ingest; auto-disables when that model role is not configured |
| `rag.dedupThreshold` | `0.995` | Cosine similarity above which an ingest candidate is dropped as a near-duplicate |
| `rag.rrfDefault` | `enabled: false` | Stamps a per-dataset weighted-RRF default into **new** datasets (`RAG_RRF_DEFAULT`, `dense,sparse[,k]`). Rank-space tilt — trust the order, not the magnitude. Existing datasets untouched; an explicit `rrf` object in the create body always wins |
| `rag.contextual` | `false` | Stamps `contextual: true` into **new** datasets (one small LLM call per text chunk). Off by default; a disabled deployment renders no config key |
| `rag.unlockMaxTtl` | `86400` | Cap for explicit unlock TTLs on both surfaces; `0` opts into no-expiry unlocks |
| `rag.remoteInsecureTls` | `false` | **Explicit opt-in to disable TLS verification** for remote model endpoints (self-signed endpoints with no usable CA): `true` renders `REMOTE_TLS_INSECURE: "true"`; default `false` keeps remote TLS verifying against the system trust store or `REMOTE_CA_BUNDLE` (`security.oidc.platformCa.*`). Prefer pinning the platform CA — disabling verification exposes bearer model keys to MITM |
| `rag.prefetchFloor` | `200` | Per-lane Qdrant prefetch floor for hybrid search; clamped at 1000 |

**`security.ingestAllowHosts` and `MEDIA_BASE_URL` interact — list your own host.** Since the 2026-11-10 audit remediation the allowlist is authoritative for *media* URLs too (`inspect_media`, search previews, media refs inside documents), not only for ingest downloads. The chart always renders `MEDIA_BASE_URL` from the VirtualService endpoint, so a deployment that sets the allowlist must ALSO list its own endpoint host — e.g. `ingestAllowHosts: "rag-mcp-server.<your-domain>,.minio.svc.cluster.local"` — or the server refuses to fetch back the very media URLs it issued and `inspect_media` / chat previews stop working. The server logs a one-time `INGEST_ALLOW_HOSTS=… does not list this deployment's own media host …` warning naming both values; that warning is the diagnosis, not a bug.

### 3.5 The identity stack — enable it in this order (D21 → D22 → D23 → D25)

The SSO knobs stack. Enable them in **this** order; each is rendered only when true, so the default render is byte-identical and a half-configured stack is a real (and confusing) state. All the rendered envs are read per request — flipping an already-rendered flag needs no restart, but a **new** env needs one values apply.

1. **Keys + registry first** — the platform Secret (§2.1) and the per-user key registry (`mcp.apiKeyClients` / `mcp.datasetAcls`, §3.6). D20 makes an unkeyed deployment fail-closed, so the key posture must exist before any SSO work is meaningful.
2. **The SSO identity source** — D21 `security.oidc.enabled: true` plus `issuer` (REQUIRED when enabled; the app warns loudly without it), and/or D24 `trustProxyIdentity: true` behind an enforcing edge proxy. Add D22 `security.oidc.sso.*` for the browser cookie flow: it needs D21 enabled, the client secret, and the callback URI registered in the realm client first (`scripts/configure-oidc-rag.sh` does that idempotently and writes the ready-to-paste values block to a 0600 temp file under `${TMPDIR:-/tmp}` — stdout shows a masked-prefix block and the path is printed to stderr; the full client secret is never printed).
   Flipping D24 `true` **without** an enforcing proxy is a forgery exposure: in-cluster callers could spoof the `X-Auth-Request-*` headers and, once D25 is on, mint keys under a forged identity.
3. **D23 `security.ssoGate: true`** — gates the served HTML pages. Meaningful only with an identity source (D21/D22) or API keys configured; an empty deployment gates to nothing.
4. **D25 `security.accessSelfMint: true`** — **chart default OFF** (opt-in since the 2026-10-16 audit remediation), unlike the default-on access store. Its only accepted identity sources are the SSO ones (D21 JWT / D22 cookie / D24 proxy header): without one no session can carry the mint proof, so the knob is inert by construction rather than broken. It also needs the access store on (`security.accessStore: true`) so the minted entry has somewhere to live. An API-key-authenticated caller can never mint, regardless.

**Edge posture per site — and what the AuthorizationPolicy actually protects.** Both shipped site profiles keep the oauth2-proxy `AuthorizationPolicy` **on** (`ezua.authorizationPolicy.enabled: true`): the real G2 values files (`helm-scale-medium/local/values.g2.yaml:355-358`, `helm-scale-large/local/values.g2.yaml:370-373`) enable it with `providerName: oauth2-proxy`, because the ezaf-gateway's central HPE SSO and the app's policy are **complementary, not competing** — edge auth gates ingress, D21 binds app identity.

The scope of that protection is narrower than "the app is behind SSO". The rendered policy selects only the `istio: ingressgateway` pods, so it authenticates traffic that arrives **through the gateway**, and a direct ClusterIP call to the service never traverses it (P3-9, 2026-11-10 audit). For those direct calls the fail-closed boundary is the **D21 forwarded-token assertion**: a bare `X-Auth-Request-*` header gains nothing, because the identity is believed only when the forwarded JWT verifies against the realm JWKS. The thing that closes the ClusterIP path outright is `networkPolicy.enabled: true` (§2.2). `trustProxyIdentity: true` is therefore correct on both site classes when an enforcing proxy fronts the app — and it is the **pairing with the network zone** that makes the posture complete.

One G2 edge caveat, observed live: the shared gateway chains SSO on **all** paths and 302s non-browser fetches — including the app's signed media URLs in a cross-site `<img>` tag. Key-carrying REST/MCP access from **outside** the cluster therefore needs a platform-side skip-auth decision; in-cluster callers (the LLM-gateway relay, MCP clients behind it) reach the service directly and are unaffected. For a browser that cannot reach the app host, `get_dataset_files(return_bytes=True)` returns bounded base64 instead of a URL (see MCP.md § 6).

### 3.6 Multi-user access knobs (D15/D16/D17 — opt-in)

| Key | Default | Effect |
|---|---|---|
| `mcp.apiKeyClients` / `mcp.datasetAcls` | `''` / `''` | **D15** — per-user registry keys and their dataset ACLs (`name:key;name:key` / `name:ds1,ds2;name2:*`). **Since D26** the ACL accepts a per-dataset mode token (`name:ds1:ro,ds2:rw,ds3`; a bare token and the legacy form mean `rw`, so existing values need no migration): an `ro` dataset keeps every read surface and refuses every write surface. Key material — render only when set, and provide it from a Secret pipeline. A registry key with **no** ACL entry sees **no** datasets (fail-closed) |
| `security.accessStore` | `true` (chart) / off (bare env) | **D16** — the `/access` checkbox model: registry keys select their own datasets (protected ones with the password, saved per identity under `/data/access`) and bind their ★ memory dataset. Effective access = operator ACL ∪ selections |
| `security.accessDenySelect` / `security.memoryDefault` | `''` / `''` | **D16** ceiling, and an inert fallback: datasets that can never be self-selected; `memoryDefault` renders `RAG_MEMORY_DEFAULT` when set but NO resolver reads it — the real chain is the ★ binding → `MEMORY_DATASET` env → explicit argument, so set `MEMORY_DATASET` instead. Both rendered only when non-empty |
| `security.datasetsCreateAllowed` | `true` | Whether ordinary identities may create datasets. A per-identity override on `/access` beats it in either direction |
| `security.playbooksEnabled` | `true` | **Shared playbooks** — optional feature, ON by default: playbook writes go to the resolved playbook dataset and `recall_playbooks` merges personal + shared records. Rendered unconditionally as `RAG_PLAYBOOKS_ENABLED` (`"true"`/`"false"`; an explicit `false` keeps playbooks in the personal memory dataset). Read per call; a chart change needs the pod rollout that applies the ConfigMap |
| `security.playbookDefault` | `''` | Deployment-wide default shared playbook dataset (env `RAG_PLAYBOOK_DEFAULT`, rendered only when non-empty). G2 live values set `team-playbooks`; the hosted-trial examples leave it empty (no team store). Callers with no per-identity binding use it when they can read it; a missing/unreadable default fails soft to personal-only. A per-identity `/access` 📘 binding beats it; binding your own memory dataset opts out of sharing |
| `security.oidc.*` | `enabled: false` | **D21** — OIDC JWT as a second credential for the same registry identity: `issuer` (required when enabled), `audience` (`ua`), `identityClaim` (`preferred_username`), `jwksUrl` (empty = `<issuer>/protocol/openid-connect/certs`), `jwksRefreshSeconds`, `observedTtl`, `fetchTimeoutSeconds`, `clockSkewSeconds` |

> **Prerequisite — the identity join is name-based (audit 2026-11-20, P3-7).**
> `identityClaim` resolves the OIDC user to a registry identity **by name**
> (`preferred_username` → the `name` in `RAG_API_KEY_CLIENTS`/`RAG_DATASET_ACLS`). That
> join is only safe if the realm **forbids self-registration and self-service username
> changes** — otherwise a user can claim another identity's name and inherit its ACLs.
> Verify this in the realm's registration and profile policies before enabling D21.
>
> **Audience hardening (recommended).** `security.oidc.audience` / `OIDC_AUDIENCE` defaults to the shared `ua` client; with that default, a token minted for ANY app using the `ua` client is accepted as a RAG login. Set `audience` to this deployment's own client id (and rely on `azp`) for production; leave it at `ua` only when every `ua`-fronted app is equally trusted.
| `security.oidc.sso.*` | `enabled: false` | **D22** — browser SSO with the app as an OIDC **client**: `clientId`, `clientSecret` (key material — prefer `clientExistingSecret` + `clientExistingSecretKey`), `redirectUri` (`https://<endpoint>/oauth/oidc/callback`), `providerUrl` (the **in-cluster** Keycloak URL, plain HTTP — this sidesteps the platform-CA TLS gap; the external issuer is claim-compared only), `scopes`, `cookieName` (`pcai-sso`), `cookieMaxAgeSeconds`, `cookieSecure` |
| `security.ssoGate` | `false` | **D23** — the identity-gated unified frontend (§3.5 step 3) |
| `security.accessSelfMint` | `false` | **D25** — SSO self-mint (§3.5 step 4) |

With the access store on, an ADMIN key also gets the **User keys** panel on `/access` (D17): mint per-user keys, set dataset grants with ro/rw toggles, rotate, revoke — against a file-backed overlay at `{DATA_PATH}/access/clients.json` (merged with the `mcp.apiKeyClients` env, env authoritative on conflicts, grants unioned per name). Everything applies on the next request; no restart.

**Shared playbooks (Feature A).** The team playbook dataset (`security.playbookDefault`, G2: `team-playbooks`) must exist and be readable by the callers who should use it — create it **public** (so every identity can read it without a grant) and seed it from curated team playbooks (a copy; personal stores are untouched). G2's `team-playbooks` is **live** (2026-12-17): **130 curated playbooks** from 348 team-memory playbooks across 5 contributors (218 dropped or merged), imported via `POST /api/admin/datasets/import` in text-replay mode (not the per-document endpoint), public, counters preserved, with `seed` provenance in the dataset meta. By 2026-12-18 the live store held **170 docs** (130 seed + 40 post-seed; 24 of the 40 are one cluster-info/pod-log security-review family from 22 sessions, all 0/0). The draft 2026-12-18 curation plan keeps 136, merges 24 into 2 canonicals and drops 10 (delete 34, add 2 → 138); not applied as of 2026-12-18T19:25Z. Curation/reset/counter-reset procedure: MEMORY.md § 3.8. A default dataset that is missing or not readable/accessible to the caller is fail-soft: playbook writes stay in the caller's personal memory dataset and recall returns personal playbooks only (when both scopes resolved and the shared scope is missing or locked, recall skips it and adds a `warnings` entry). One edge is not fail-soft on writes: an accessible but password-locked default with no password available (no `RAG_PLAYBOOK_PASSWORD`, no saved selection) makes a playbook `add_memory` error at unlock, while recall skips the locked scope with a warning when another scope resolves (it errors only if the locked shared scope is the sole resolved scope) — so keep the team store passwordless or supply its password. Check `GET /api/access/selections` (`playbook_effective`) or `memory_status`. Any reader of the default may score an existing playbook there (the narrow read-to-score allowance); emitting or superseding a playbook — and any write to a custom per-identity playbook dataset — needs rw, as does deleting a shared playbook. Binding a caller's own memory dataset as their playbook dataset is the opt-out. The `/access` page shows the effective dataset and a per-row 📘 binding control (active 📘 / inactive ▷); `set_playbook_dataset` is the MCP equivalent. Full resolution semantics: [MEMORY.md](MEMORY.md) § 3.7.

Full identity semantics — the eight ratified D23 points, the D21 credential rules, the D25 mint guarantees, the D26 mode precedence — are in [FEATURES.md § Security](FEATURES.md#security) and [API.md § 1](API.md).

### 3.7 Standard Kubernetes and Qdrant values

Plain Kubernetes fields, surfaced for completeness. The chart defaults are sensible; PCAI operators rarely touch them.

| Key | Default | Effect |
|---|---|---|
| `deployment.name` / `deployment.appName` | `rag-mcp-server` | Object name prefix and the `app` label on every rendered resource |
| `image.repository` / `image.tag` / `image.digest` | `ghcr.io/ai-solution-eng/multimodal-rag-mcp` / `v7.2.0` / `''` | The app image (both containers + every CronJob). Set `digest` for an immutable `repo:tag@sha256:…` pull |
| `image.pullPolicy` | `IfNotPresent` | Pull policy for the app image |
| `resources.app.*` | 2Gi / 2 cpu requests, 8Gi / 4 cpu limits | **Per container** — the pod runs two, so a pod requests twice this |
| `resources.qdrant.*` | 16Gi / 4 cpu requests, 32Gi / 8 cpu limits | Per Qdrant pod |
| `qdrant.image.tag` | `v1.19.2` | Pinned deliberately; collections must stay compatible |
| `qdrant.apiKey` / `qdrant.allowUnauthenticated` | `''` / `false` | Qdrant server API key (all charts): empty + no stored value → the chart Secret generates a sticky key (`security.requirePinnedKeys: true` fails an offline render with no source); `allowUnauthenticated: true` is the explicit opt-out (Qdrant open — keep `false`). Rendered to Qdrant as `QDRANT__SERVICE__API_KEY` and to every client workload as `QDRANT_API_KEY` |
| `embedBatcher.token` / `embedBatcher.allowUnauthenticated` | `''` / `false` | Shared bearer token for the embed-batcher `/embed` endpoint (**large chart only** — the batcher Deployment exists only there): generated sticky when enabled; `''` in `modelSecrets.existingSecret` mode (or `allowUnauthenticated: true`) leaves it open; `requirePinnedKeys` fails an offline render with no source |
| `shortTermMemory.*` (large chart only) | `enabled: false`, `defaultTtlHours: 6`, `maxTtlHours: 24`, `deleteDatasetsOnExpiry: false` | Short-term-memory datasets + the reaper CronJob: `nameSalt` (prefer `nameSaltExistingSecret` + `nameSaltExistingSecretKey`, a `secretKeyRef`-backed salt; precedence over inline salt, env omitted when neither is set so `envFrom` is not shadowed) is the required HMAC name salt; `deleteDatasetsOnExpiry: true` opts into Phase 2 by passing `--delete-expired-datasets` to the reaper CronJob (expired EMPTY `short_term` datasets are deleted; default Phase 1 deletes points only). The env twin `RAG_STM_DELETE_DATASETS` is **not** rendered by the charts — it exists for manual/standalone reaper runs |
| `mcp.hostname` / `mcp.extraAllowedHosts` | `''` / `[]` | MCP DNS-rebinding Host allowlist (all three charts, rendered whenever `mcp.enabled`): `mcp.hostname` sets `MCP_HOSTNAME` (the public FQDN; when empty it falls back to `ezua.virtualService.endpoint` while `ezua.enabled` + the VirtualService render); `MCP_EXTRA_ALLOWED_HOSTS` is always rendered with the four in-cluster service-DNS spellings of `<deployment.name>-mcp` (`: *` wildcards — Host includes the port) plus any `mcp.extraAllowedHosts` entries. Protection is therefore active in-cluster by default; add the public name here if clients reach MCP under a different host |
| `qdrant.httpPort` / `grpcPort` | `6333` / `6334` | HTTP is what the base chart talks; gRPC is used by the scale charts |
| `qdrant.startupProbeFailureThreshold` | `240` | `threshold × 5 s` = a 20-minute cold-join budget (a raft log replay over NFS can far exceed the older 150 s) |
| `qdrant.telemetryDisabled` | `true` | Stops hourly failed phone-homes to `telemetry.qdrant.io` on egress-restricted clusters |
| `podDisruptionBudget.*` | `enabled: true` | One PDB per HA workload, topology-bounded by the template |
| `mcp.enabled` / `mcp.port` | `true` / `9090` | The MCP sidecar and its port |
| `metrics.serviceMonitor` / `interval` | `false` / `30s` | Render a prometheus-operator ServiceMonitor for `/metrics` |
| `extraEnv` | `{}` | Pass-through for env-only knobs (performance tuning, `MEMORY_DATASET`, `RAG_WEBHOOK_*`, `INGEST_ALLOW_S3_BUCKETS`, proxy vars). Renders into both containers **and** every CronJob |

### 3.8 S3, backups and watched sources

```yaml
s3:
  endpointUrl: http://minio.minio.svc.cluster.local:9000   # non-sensitive, ConfigMap
  accessKeyId: ""        # -> the model-keys Secret
  secretAccessKey: ""    # -> the model-keys Secret; both empty = default boto3 chain

backups:
  enabled: false
  schedule: "0 3 * * *"
  bucket: ""             # BARE bucket name (no s3:// scheme) — must exist first
  retentionDays: 0       # >0 prunes exports older than N days
  protectedPasswords:
    existingSecret: ""   # one key per dataset name, value = its password

watchedSources:
  enabled: false         # default renders NOTHING — deployments without S3 are untouched
  schedule: "*/30 * * * *"
  sources:
    - dataset: reports            # must already exist
      prefixes: [s3://mm-rag-drop/reports/]
```

**Backups.** The CronJob exports every dataset via `GET /api/datasets/{name}/export`, uploads the `.tar.gz` to `backups.bucket` (reusing the `s3.*` credentials) and prunes old exports when `retentionDays` > 0. Exports carry `meta.json` (password hash stripped), `documents.jsonl` (payloads, **no vectors**) and `files/`; restore is `POST /api/admin/datasets/import`, which re-embeds on the way in. A protected dataset without a matching key in `protectedPasswords.existingSecret` is skipped with a `SKIP-PROTECTED` log line naming the key to add. **`backups.bucket` must exist before the first run** — MinIO does not auto-create buckets — and it must be a **dedicated** bucket: pointing it at a watched-sources prefix makes every backup re-ingest as documents. Create it once from a running pod, which already carries the credentials:

```bash
kubectl -n <ns> exec deploy/<deployment.name> -- python -c "import boto3,os; boto3.client('s3', endpoint_url='http://minio.minio.svc.cluster.local:9000', aws_access_key_id=os.environ['S3_ACCESS_KEY_ID'], aws_secret_access_key=os.environ['S3_SECRET_ACCESS_KEY']).create_bucket(Bucket='<backup-bucket>'); print('bucket created')"
```

**Backup de-duplication (content hash, not archive bytes).** Exports are not byte-stable: gzip and tar stamp wall-clock time, and the exporter's JSON key order varies between runs, so two weekly archives of *unchanged* data differ byte-for-byte (~9–46 KB size deltas on Aruba alone). The CronJob therefore hashes the **logical content** (`src/multimodal_rag/backup_manifest.py`, canonical content hash v1): `meta.json` and each `documents.jsonl` record are JSON-canonicalized (key order, whitespace and document line order do not matter), every other regular member is hashed as `(name, size, sha256)`, and the sorted list is hashed into one `content_sha256`; gzip headers and tar mtime/uid/gid are ignored. The digest is retroactive — it works on archives written before the module existed. Before uploading, the job reads the dataset's manifest at `<dataset>/.backup-manifest.json` (one small GET; fallback: HEAD the newest existing `.tar.gz` and read its `content-sha256` S3 Metadata; if neither exists the export becomes the baseline). If the digest equals `manifest.latest.content_sha256`, the export is **not uploaded** — the run logs `[backup] SKIP-IDENTICAL <dataset> ...` and counts it unchanged; if it differs, the `.tar.gz` is uploaded with S3 Metadata `content-sha256` and the manifest is rewritten (`latest` + the object added). Retention (`retentionDays` > 0) prunes only `.tar.gz` objects older than the cutoff and **never** the newest `.tar.gz` per dataset and **never** the manifest, so a long unchanged run cannot age out a dataset's only copy; non-`.tar.gz` objects (the manifests) are skipped. The done line reports `exported / unchanged / skipped (protected) / failed`; any failure still exits 1. The manifest is a small JSON document (`version`, `hash`, `dataset`, `updated`, `latest`, `objects`); a manifest write failure after a successful upload logs `FAILED` and exits 1 (the uploaded object stays and the next tick re-exports, self-healing). The module can also hash a downloaded archive: `PYTHONPATH=src python -m multimodal_rag.backup_manifest ARCHIVE.tar.gz` (add `--members` / `--canonical-text` to inspect the digest input).

**Retroactive clean-up (`scripts/dedupe_backups.py`).** For archives already in the bucket the script lists every `.tar.gz`, streams each one and computes the same canonical hash, then plans **keep-first** deletion of consecutive identical runs (a non-adjacent repeat A, B, A keeps all three; the oldest of a run is kept and later matches are marked *"matches the hash of its prior"*; a dataset's only object is never deleted; manifests are ensured for every cleanly-processed dataset — written when missing or changed — and never deleted; a dataset with a hashing error or a failed duplicate delete gets no manifest write). **Dry-run by default** — it prints a per-dataset table (stderr) and the plan JSON (stdout or `--plan-out FILE`) and changes nothing; `--apply` recomputes the plan from the current bucket (it never applies a saved plan file), refuses before mutating if any dataset would lose all its objects, deletes the duplicates and writes only the manifests that are missing or changed (a dataset whose delete had errors gets no manifest write). Flags: `--bucket` (default `rag-mcp-backups`), `--prefix`, `--endpoint-url`, `--insecure-tls`, `--region`, `--limit N`, `--access-key` / `--secret-key` (or `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY`; never printed). Exit 0 on a clean run, 1 when any object could not be listed or hashed or a delete/manifest write failed. The forward CronJob produces the same keep-first shape (week 1 writes; later identical weeks skip), so after `--apply` `manifest.latest` is the newest kept object — for an unchanged dataset, its only remaining object — and retention cannot prune it. **Applied and verified on the live `rag-mcp-backups` bucket (2026-12-17; 20 datasets, 55 objects / 15,485,179,270 B re-hashed, 0 errors)**: `--apply` deleted the **23 duplicate archives** and wrote the **20 per-dataset manifests** — **32 kept / 23 deleted / 9,614,050,872 bytes (8.95 GiB, 62.1%) reclaimed**. The bucket now holds **52 objects: 32 `.tar.gz` (5,871,128,398 B) + 20 `.backup-manifest.json`**. The plan had reconciled 0-mismatch with the independent analysis on all 55 objects and 20 manifests; `manifest.latest` is the newest kept object (for an unchanged dataset, its only remaining copy; `LLM-papers` / `andrew-personal-dataset` keep two objects with latest `20261206`).

**Watched sources.** Each tick POSTs the prefixes to `POST /api/datasets/{dataset}/batch-urls` with `sync: true` and the deployment key as `X-RAG-Api-Key`, then polls the ingest job to completion (`concurrencyPolicy: Forbid`, so a slow batch cannot overlap the next tick). New and content-changed objects ingest; objects deleted upstream are pruned; **unchanged objects are skipped before any download** via the per-dataset ETag+Size sidecar (`files/.watched_state.json`) — an object still matching its last successful ingest costs zero S3 I/O. Prefixes are validated at values-parse time: every prefix must be an `s3://` **directory** URL (single-object URLs, wildcards, query strings and http(s) URLs fail the render, not the 3 a.m. cron log). A `type:` field is reserved for future source kinds. The server-side `INGEST_ALLOW_S3_BUCKETS` allowlist still applies as the multi-tenant guard (set it through `extraEnv`). One failing source never kills the run.

Every CronJob pod carries a `wait-for-qdrant` init container (`cronQdrantReadyTimeoutSeconds`, default 1800) so no tick drives reads against a half-joined Qdrant cluster, and its pod is kept readable after a failure (`restartPolicy: Never` + `ttlSecondsAfterFinished`).

### 3.9 Deployment profiles: Internal G2 vs hosted trial

Everything above is identical for both site classes — the profile changes five values and one pre-created Secret. `helm/values-examples/` ships a near-complete, secret-free values document for each (omitted keys inherit the chart defaults):

| | Internal G2 (`values.g2.yaml`) | Hosted trial (`values.hosted-trial.yaml`) |
|---|---|---|
| `ezua.virtualService.endpoint` | literal site domain, or the placeholder | the placeholder — PCAI substitutes it before rendering; keep it as-is |
| `ezua.authorizationPolicy.enabled` | `true` — the policy authenticates **gateway** traffic; it selects only the ingressgateway pods, so a direct ClusterIP call bypasses it (P3-9; see §3.5) | `true` (default) — customer SSO via oauth2-proxy at the gateway |
| Model endpoints | real shared serving URLs, with `rag.remote: false` rewriting them to in-cluster DNS | customer MLIS endpoints; `rag.remote: true` only for endpoints outside the cluster |
| Egress | in-cluster only | if model traffic must traverse the customer proxy, set the proxy envs through `extraEnv` |
| Kyverno ClusterPolicy | the cluster runs Kyverno (EzAF) — the pre-install hook creates the vendor-label policy | a locked-down cluster may need ClusterPolicy creation permitted; the example file's header flags it |
| `mcp.apiKey.existingSecret` | `mcp-fleet-apikeys` (pre-created) | the same, or empty — see §2.1 |

The same two postures exist for `helm-scale-medium/` and `helm-scale-large/` (each carries `values.g2.yaml` + `values.hosted-trial.yaml`). The hardened overlay ships only under `helm/values-examples/`, but every key it sets exists identically in the scale charts — `networkPolicy` is the same template in all three — so the same overlay applies unchanged at any chart size. Chart-parity notes: the `mcp.apiKey.existingSecret` → `RAG_API_KEYS` wiring renders in all three charts, `metrics.serviceMonitorBearerSecret` exists in all three, and `security.oidc.platformCa.*` — a ConfigMap-mounted platform root CA rendered as `REMOTE_CA_BUNDLE` + `/etc/platform-ca`, used for external-HTTPS OIDC URLs **and** every remote model endpoint — is wired in **all three** charts (base, medium and large), not only large. Remote model TLS **verifies by default against the system trust store even with it unset**; setting it pins verification to the platform CA bundle, and a configured bundle path that does not exist **fails closed** (raises `RuntimeError` unless `REMOTE_TLS_INSECURE` is explicitly set). `rag.remoteInsecureTls: true` (`REMOTE_TLS_INSECURE=true`) is the explicit opt-out for self-signed endpoints without a pinnable CA (default `false`; renders `REMOTE_TLS_INSECURE: "true"` only when true).

### 3.10 Secret mechanics, and the GitOps trap

- **REST keys are reused, model keys are sticky.** On upgrade the chart looks up its own Secret and reuses the REST keys, so an upgrade never rotates them underneath a running deployment. The model/S3/Redis keys — and the chart-generated internal service-auth keys (`QDRANT_API_KEY`, `EMBED_BATCHER_TOKEN`, scale-chart `REDIS_PASSWORD`) — go the other way: **the stored value wins and values only seed.** A values edit to an already-seeded key is inert — rotate out-of-band (`kubectl edit secret`; the mount refreshes in ~1 s and the containers' `CONFIG_DIR` watcher rebuilds the affected model clients within ~15 s, **no rollout** for model/S3 keys — but the Qdrant StatefulSet and Redis read their env only at process start, so roll them after a `QDRANT_API_KEY` / `REDIS_PASSWORD` change; see §2.1) or delete the Secret and upgrade to reseed.
- **The broadest Secret.** One Secret can carry everything: `MODEL_<ROLE>_API_KEY` (4), optional `MODEL_<ROLE>_URL`, `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY`, `REDIS_PASSWORD` (scale charts), plus the internal service-auth keys `QDRANT_API_KEY` and (large) `EMBED_BATCHER_TOKEN` (generated into the chart-managed Secret unless you supply them) — referenced by `modelSecrets.existingSecret` — and the same object can serve as `security.existingSecret` (add `RAG_API_KEY` + `MEDIA_TOKEN_SECRET`) and `mcp.apiKey.existingSecret` (add `api-keys`). Build it from the tracked full-scope template `helm*/values-examples/secrets.template.yaml` (identical in all three charts; G2 companion `helm-scale-large/values-examples/secrets.g2.yaml`) — it lists every key, including the internal service-auth keys with the placeholders and apply/rollout notes. Note that `kubectl apply` does **not** substitute the domain placeholder, so bake real domains into `MODEL_*_URL` there.
- **The upgrade guard.** An in-cluster `helm upgrade` fails the render when no source (your Secret, the stored chart Secret, the values seeds) provides an embedder URL **and** key — the embedder is the only truly required model, and the failure is surfaced at upgrade time instead of as a CrashLoopBackOff. First installs are not guarded (indistinguishable from an offline render); the pod-level failure is the backstop there. If your embedder genuinely needs no auth, seed a placeholder.
- **The GitOps trap.** The "reuse the previous install's Secret" step uses Helm's `lookup`, which needs a live cluster. A pipeline that renders with `helm template` (Argo CD client-side rendering, Flux, a CI dry-run) gets no stored value, falls through to key generation, and **every apply rotates `RAG_API_KEY` and `MEDIA_TOKEN_SECRET`** — every client 401s and every signed media URL dies. The same applies to the other generated credentials when their opt-outs are off: `QDRANT_API_KEY` (a rotated key desyncs Qdrant from the app clients), `EMBED_BATCHER_TOKEN` (large) and scale-chart `REDIS_PASSWORD`. Pin the REST pair in the GitOps source of truth (`security.apiKey` + `security.mediaTokenSecret`, or better `security.existingSecret`) and the internal keys via `qdrant.apiKey` / `embedBatcher.token` / `redis.password` (or `modelSecrets.existingSecret`), then set `security.requirePinnedKeys: true` so an unpinned render fails loudly. Pinning only one of the REST pair still leaves the other minted fresh per render.
- **Keep site values out of version control.** `helm*/local/` holds real credentials and is gitignored, hardlink-ignored and excluded from packaged charts; see [helm/local/README.md](../helm/local/README.md). The rotation runbook is [helm/ROTATION.md](../helm/ROTATION.md).

## 4. Import and install

1. **Choose the chart size** — base, medium or large ([README § Which chart](../README.md#which-chart)). This is the one decision that cannot be changed by a values edit.
2. **Create the platform Secret** (§2.1) in the target namespace, and any optional Secret you plan to reference.
3. **Import the chart** in PCAI AI Essentials: upload `rag-mcp-server-7.2.0.tar.gz` (or the scale variant), name the release, choose the namespace.
4. **Open the release's *Helm Values* editor** and paste a site profile from `helm/values-examples/` (near-complete values documents, not snippets — any key a profile omits inherits the chart default; the large/medium examples omit e.g. `shortTermMemory.*`, `autoscaling.*`, `networkPolicy.*`, `metrics.prometheusRule`, `podDisruptionBudget.*`, `rag.prefetchFloor`, `security.requirePinnedKeys` and `image.digest`), then edit the lines marked `# SITE:`:
   - `image.tag` only if you run a custom build;
   - `models.*.url` for each role you have (embedder required);
   - `security.existingSecret` → the Secret from step 2;
   - `ezua.virtualService.endpoint` → your host;
   - `persistence.*.size` → sized to the corpus.
5. **Apply.** PCAI substitutes the domain placeholder and installs. Watch the release status in the PCAI UI.
6. **Verify** — §5.

If the apply fails on the `VirtualService` with an invalid host, the placeholder was not substituted (see §1, secondary path). If pods sit in `CreateContainerConfigError`, a Secret named in the values does not exist in that namespace.

## 5. Verify the deployment

| Check | Command (from a cluster pod or a port-forward) | Expected |
|---|---|---|
| Release status | PCAI UI | Ready |
| Liveness | `curl localhost:8000/healthz` | `{"status": "ok"}` |
| Readiness | `curl localhost:8000/readyz` | 200 |
| Dataset API | `curl -H "X-RAG-Api-Key: <key>" localhost:8000/api/datasets` | `{"datasets": []}` on a fresh install |
| Models + Qdrant + PVC | `curl -H "X-RAG-Api-Key: <key>" localhost:8000/api/admin/health` | embedder reachable, Qdrant ok, PVC usage reported |
| Media URLs | search a dataset with media, open the returned URL | renders (a relative path means `MEDIA_BASE_URL` is empty — §3.1) |
| MCP | `curl -X POST localhost:9090/mcp` with a `tools/list` body | 26 tools (401 means the key gate is on — expected) |
| Gateway | open `https://<endpoint>` unauthenticated | redirect to SSO or 401, **not** the app |

```bash
# Port-forward for the checks above (developer convenience; the PCAI workload view shows the same)
kubectl port-forward deployment/rag-mcp-server 8000:8000
kubectl -n <ns> get secret rag-mcp-server-model-keys -o jsonpath='{.data.RAG_API_KEY}' | base64 -d; echo
```

Pods and logs are visible from the PCAI workload view: `kubectl get pods -l app=rag-mcp-server` and `kubectl logs -l app=rag-mcp-server -c rag-api-server` work as they always have for operators with cluster access.

## 6. Upgrade, rollback, uninstall

**Upgrade (PCAI path).** Import the new chart version, keep the existing values, re-apply. Or edit the values and apply again — that is the only upgrade path most changes need.

Two upgrade hazards, both real:

- **Immutable StatefulSet fields.** `persistence.qdrant.size` / `accessMode` (and `mountReadOnly` against an RWO claim) cannot be patched. A values paste that changes them makes the upgrade refuse **and** its rollback refuse on the same forbidden patch. Moving between chart sizes changes the claim template too: the Qdrant StatefulSet and its PVCs must be deleted first, and **Qdrant vectors are lost** — they must be re-indexed. The data PVC is unaffected.
- **The values-paste trap.** Pasting a values block that is missing keys the live release has, or that drops a gated block (`security.oidc`, `platformCa`, `mcp.apiKey.existingSecret`), silently disables that feature — and the pods boot green. Check the rendered Deployment env, not only pod status, and diff your render against the live objects before applying.

**Rollback.** Re-apply the previous chart version with the same values. Because REST keys are reused from the release Secret and model keys are sticky, a rollback does not rotate credentials.

**Uninstall.** Delete the release in PCAI. The data PVC survives (`helm.sh/resource-policy: keep`); the Qdrant PVCs also survive — `persistentVolumeClaimRetentionPolicy: {whenDeleted: Retain, whenScaled: Retain}` is set in all three charts — and must be deleted explicitly to wipe the vectors: `kubectl -n <ns> delete pvc -l app=rag-mcp-server-qdrant` (claims are `data-<release>-qdrant-<n>`).

### 6.1 Plain-Helm equivalents (secondary, for developers)

```bash
helm template <release> <chart-dir> -f <chart-dir>/values-examples/values.hosted-trial.yaml   # render check, no install
helm upgrade --install <release> <chart-dir> -n <ns> -f <chart-dir>/local/values.<site>.yaml   # operator with cluster access
helm uninstall <release> -n <ns>
```

Remember the placeholder rule (§1) and that `helm template` has no cluster lookup, so the GitOps trap (§3.10) applies. Real per-site files live in `helm*/local/` — each chart tree has its **own**, because the defaults differ; a copy pasted across trees renders a different deployment.

## 7. Troubleshooting

| Symptom | Cause | Fix / check |
|---|---|---|
| Pods `Pending` | PVC not binding — no RWX StorageClass, or a claim larger than the quota | `kubectl -n <ns> get pvc` → find the unbound claim; fix `persistence.*.storageClass` |
| Both containers crash-loop immediately | `MEDIA_TOKEN_SECRET` absent (the containers refuse to start without it) | point `security.existingSecret` at a Secret carrying it, or let the chart generate it and do not delete `<deployment.name>-model-keys` |
| `CreateContainerConfigError` | a Secret named in values does not exist (typo, wrong namespace) | `kubectl -n <ns> describe pod` → the missing name is in the event; create it or fix the value |
| Pod boots then CrashLoopBackOffs; logs show a 401 from `/v1/models` | embedder URL wrong or its API key missing | set `models.embedder.url` / `modelSecrets.embedderApiKey`; the upgrade guard (§3.10) catches this at upgrade time |
| Qdrant calls fail with `Tls handshake failed … WRONG_VERSION_NUMBER` (search, `add_memory`, ingest fail; `/healthz` and `/readyz` stay 200) | `QDRANT_API_KEY` is set while the chart's Qdrant serves plaintext HTTP/gRPC: qdrant-client >=1.19 defaults to `https=True` whenever an API key is passed and `https` is omitted (7.3.0 behaviour) | upgrade to ≥7.3.1 — the client pins `https=False` so the API key never implies TLS; if your Qdrant is TLS-fronted, set `QDRANT_HTTPS=true`. Interim: remove `QDRANT_API_KEY` from the Secret and roll qdrant + app pods (Qdrant open again) |
| Qdrant (or the embed-batcher) accepts requests with **no credentials** after switching to `modelSecrets.existingSecret` | user-secret mode: the chart never generates `QDRANT_API_KEY` / `EMBED_BATCHER_TOKEN`; a key missing from your Secret stays empty (chart-managed copy is empty too) | add both keys to the user Secret from the full-scope template (or pin `qdrant.apiKey` / `embedBatcher.token`), `kubectl apply`, then roll qdrant + app + embed-batcher |
| Remote model calls fail with a TLS/certificate error (or `REMOTE_CA_BUNDLE ... does not exist` / `RuntimeError` when a remote model is built) | remote TLS **verifies by default** against the system trust store; the endpoint presents a private/self-signed CA not in it, or the configured `REMOTE_CA_BUNDLE` path is missing (fails closed unless `REMOTE_TLS_INSECURE` is explicitly set) | set `security.oidc.platformCa.*` to the platform CA bundle (or point `REMOTE_CA_BUNDLE` at a valid `.crt`/`.pem`); for self-signed endpoints with no pinnable CA, explicitly opt out with `rag.remoteInsecureTls: true` (`REMOTE_TLS_INSECURE=true`) — prefer pinning the CA |
| Every client 401s after an apply; signed media URLs stopped working | an **offline** render minted new REST keys (GitOps trap) | pin both keys, set `security.requirePinnedKeys: true`, and re-apply from the pinned source |
| Media URLs render as relative paths / `inspect_media` fails | `MEDIA_BASE_URL` empty (VirtualService not rendered), or the deployment's own host is missing from `security.ingestAllowHosts` | check the one-time `INGEST_ALLOW_HOSTS … does not list this deployment's own media host` warning; list your endpoint host |
| MCP calls return 401 but REST works | the MCP key gate is on and the client sends no `X-API-Key` | send the key, or unset `mcp.apiKey.existingSecret` (MCP then runs open, with a startup warning) |
| `404` at the VirtualService endpoint | the `hpe-ezua` labels are missing (Kyverno policy absent or the hook did not run) — PCAI discovery reads Deployments/Services | `kubectl -n <ns> get deploy,svc --show-labels | grep vendor-service`; check the ClusterPolicy exists |
| App card shows **Unknown** in the EzUA catalog | no **pod** carries the `hpe-ezua` labels — the catalog derives status from pods | deploy this chart version (long-running pod templates carry the labels); cron pods are unlabeled **by design** and are not the cause |
| A cron pod is stuck with an orphaned finalizer (old chart) | the pre-fix vendor-label policy matched Pod kind, and the platform scheduler-mutation policy rejects every pod update | deploy this chart version (policy matches Deployment/Service only); for an already-stuck pod strip the finalizer **and** the `hpe-ezua/type` label in one patch |
| Qdrant pod killed during a cold join | raft log replay over NFS exceeded the startup budget | raise `qdrant.startupProbeFailureThreshold` (default 240 × 5 s = 20 min) |
| Qdrant OOMKilled | vector count exceeds the memory limit | raise `resources.qdrant.limits.memory`; on the scale charts check the memory tiers (§CONFIGURATION) |
| Prometheus target down **only** after enabling the network zone | the scrape namespace is not in the allowlist — it fails silently | add the Prometheus namespace to `networkPolicy.authorizedClients.namespaces`, then check the target list |
| Render fails: `networkPolicy.enabled=true but networkPolicy.probeCidrs is empty`; a blank/malformed CIDR entry or one without a numeric `/prefix` (entries must be `<address>/<prefix>`, prefix ≤ `/128`); or a `probeCidrs` prefix shorter than `/8` (e.g. `0.0.0.0/0`, `::/0`, `/1`–`/7`) with an empty `probeExceptCidrs` | the probe-relief guard — without valid node-originated probe allowances, kubelet probes / port-forward are denied on strict CNIs for every selected workload (API/MCP, Qdrant, Redis, embed-batcher); sub-`/8` ranges would expose the probe ports to the world unless carved out | set `networkPolicy.probeCidrs` to node IPs/CIDRs (one `/32` per node) — or a broad range plus a non-empty `networkPolicy.probeExceptCidrs` carving out the pod CIDR; fix blank/prefix-less entries; or set `networkPolicy.allowNoProbeRelief: true` to accept the risk (§2.2 step 3) |
| Gateway 302s a non-browser client | the G2 edge gateway chains SSO on all paths | platform-side skip-auth decision for that path; in-cluster callers are unaffected (§3.5) |
| Watched-sources run logs a source failure | the prefix is not an `s3://` directory URL, or the bucket/credentials are wrong | the render already rejects malformed prefixes; check credentials and the bucket allowlist |
| Shared playbooks not used — playbooks stay personal / `recall_playbooks` shows only personal records | `security.playbookDefault` unset, or the default dataset is missing/unreadable to the caller, or `RAG_PLAYBOOKS_ENABLED` off | confirm the team dataset exists and is public or granted; `GET /api/access/selections` → `playbooks_enabled` / `playbook_effective`; fix `security.playbookDefault` and re-apply (§3.6, MEMORY.md § 3.7) |
| Backup run fails on a missing bucket | `backups.bucket` does not exist (MinIO does not auto-create) | create it once from a pod (§3.8) |

## 8. Architecture and the EZUA/Istio integration

```
┌─────────────────────────────────────────────────────┐
│  Pod                                                 │
│                                                      │
│  ┌──────────────────┐   ┌──────────────────┐        │
│  │  API Server       │   │  MCP Server       │       │
│  │  port 8000        │   │  port 9090        │       │
│  │  (REST + Web UI)  │   │  (MCP tools)      │       │
│  └──────┬───────────┘   └──────┬───────────┘        │
│         │                      │                     │
│         └──────────┬───────────┘                     │
│                    │                                 │
│             ┌──────┴──────┐                          │
│             │   PVC /data  │  ← datasets + files    │
│             └─────────────┘                          │
└──────────────────────┬──────────────────────────────┘
                       │
              ┌────────┴─────────┐
              │  Qdrant (6333)    │  ← StatefulSet
              │  ┌──────────────┐ │
              │  │ PVC /qdrant  │ │  ← vectors + index
              │  └──────────────┘ │
              └───────────────────┘
```

Both containers connect to the same Qdrant and share the same PVC, so a dataset created in the web UI is immediately searchable through MCP and vice versa.

When `ezua.enabled` (default) the chart also renders the three objects below (with `ezua.enabled: false` none of them render; the `/mcp` VirtualService route additionally renders only when `mcp.enabled`):

- **VirtualService** — routes `ezua.virtualService.endpoint` through `ezua.virtualService.istioGateway` (default `istio-system/ezaf-gateway`) with two timeout tiers: batch uploads (`/api/datasets/*/batch-(files|urls)`) and `/mcp` get `longTimeout` (3600 s), everything else `timeout` (300 s). The endpoint is **required** — an unset value fails the render — and it is also what builds `MEDIA_BASE_URL`, which is rendered only while the VirtualService renders.
- **AuthorizationPolicy** (`ezua.authorizationPolicy.enabled`, default true, and **on in both shipped site profiles including G2**) — OAuth2 authentication at the Istio ingress via provider `ezua.authorizationPolicy.providerName` (`oauth2-proxy`) in `ezua.authorizationPolicy.namespace`. Its selector is the `istio: ingressgateway` pods, so it authenticates gateway traffic only: a direct ClusterIP call never traverses it, which is why the D21 token assertion and (for the full posture) `networkPolicy` matter — see §3.5.
- **Kyverno ClusterPolicy** (pre-install hook) — labels **Deployments and Services** in the release namespace with `hpe-ezua/type: vendor-service` and `hpe-ezua/app: rag-mcp-server`, which is how the EZUA ingress discovers the service. It deliberately matches only those two kinds: the platform ships its own admission policy that rewrites the scheduler on every **pod** carrying that label, which made cron pods with orphaned finalizers undeletable. Separately, the long-running pod templates (API, Qdrant, Redis, embed-batcher) render the same vendor labels themselves, because the catalog's status is derived from labeled pods. **Cron-job pods stay unlabeled** — labeled pods are scheduler-stamped at every admission and become undeletable on pod update.

## 9. Connect an MCP client

With `mcp.enabled: true` (default) the MCP server runs as a sidecar exposing `streamable-http` on port 9090 at `/mcp`. Tool list, connection configs (opencode, Claude Desktop, Open WebUI, stdio) and the memory setup are in [MCP.md](MCP.md) and [MEMORY.md](MEMORY.md).

```json
{
  "mcpServers": {
    "multimodal-rag": {
      "url": "https://rag-mcp-server.your-domain.com/mcp",
      "headers": { "X-API-Key": "<key>" }
    }
  }
}
```
