# values-examples — paste-ready values documents (secret-free)

This folder ships **sanitized, near-complete example values documents** for this chart. It is
mirrored by the hardlinker into the public delivery repo (GitHub), so it must stay
**intentionally secret-free**: no tokens, no platform JWTs, no real API keys. Credentials
are always role-named `<PLACEHOLDER>` values (see *Placeholder convention* below).

**Secrets mechanism (2026-09, P0-7):** the chart ships NO key material — `security.apiKey`
and `security.mediaTokenSecret` are sourced from the release Secret (auto-generated per
install, reused on upgrade) or from a Secret you own via `security.existingSecret`.
Rotation is OPTIONAL and operator-initiated; the runbook (every former location, the
replacement recipes, the "old keys stop working" warning) is `helm/ROTATION.md`.

**Do this FIRST (both profiles) — the one required secret decision:** point
`security.existingSecret` at a Secret you own carrying BOTH `RAG_API_KEY` and
`MEDIA_TOKEN_SECRET` (the containers refuse to start without the media secret):

```bash
kubectl -n <ns> create secret generic rag-platform-keys \
  --from-literal=RAG_API_KEY="$(openssl rand -hex 16)" \
  --from-literal=MEDIA_TOKEN_SECRET="$(openssl rand -hex 32)"
```

`values.g2.yaml` wires exactly that (`existingSecret: rag-platform-keys`);
`values.hosted-trial.yaml` shows the inline-filler alternative (or leave both empty and
let the chart auto-generate into `<deployment.name>-model-keys` on first install).
Everything else in the files is optional tuning. Since D20 (2026-09-24) a deployment with
no key configured anywhere is fail-closed (anonymous callers reach only the memory
dataset); any configured key restores normal access. The other Secret touchpoints —
`mcp.apiKey.existingSecret` (MCP-only keys) and `modelSecrets.*ApiKey` (model tokens →
the chart's model-keys Secret) — are marked `# SITE:` in both files.

## Placeholder convention

Every value **you** must replace is wrapped in angle brackets and named for
its role — `<MINIO_PASSWORD>`, `<EMBEDDER_API_KEY>`, `<USERNAME>`. The one
exception is `${DOMAIN_NAME}`: PCAI substitutes it before rendering, so leave
it as-is. Lowercase `<tokens>` inside comments are illustrative patterns, not
values.

## Files

| File | Target |
|---|---|
| `values.g2.yaml` | **SE G2** — HPE internal cluster profile (`<SITE-DOMAIN>` / `${DOMAIN_NAME}`, `project-user-<USER>` serving namespaces, HPE SSO at the gateway). Model URLs are site-local serving endpoints with the user namespace anonymised; every credential is a filler. |
| `values.hosted-trial.yaml` | **Hosted trial** — customer PCAI. Uses the `${DOMAIN_NAME}` placeholder (PCAI substitutes it before rendering), oauth2-proxy AuthorizationPolicy, and fillers for all model keys. |
| `values-hardened-g2.yaml` | **Hardened G2 overlay** — NOT a standalone profile: a fragment to merge into (or paste below) a profile file that turns the MCP network zone ON (`networkPolicy.enabled: true`). Every site-specific value (client namespaces, node /32 probe CIDRs) is a `<PLACEHOLDER>` — fill it in. The template is identical in all three charts, so the overlay applies unchanged to any of them; only the caller namespaces differ. |
| `secrets.template.yaml` | **Full-scope secret manifest** — the four Secrets the chart consumes by name with every key as a `<FILL:...>` placeholder (model keys/URLs, S3, Redis, `QDRANT_API_KEY`, `EMBED_BATCHER_TOKEN`, REST keys, MCP keys, dataset passwords) + commented optional OIDC/STM Secrets; copy OUTSIDE git, fill, `kubectl apply`, point the `*.existingSecret` values at them. See *Secrets (full-scope template)* below. |

Both profile files also carry a commented-out `security.oidc` block (decision D21 — OIDC JWT as a second registry credential) at the same spot as the chart's `security` block: off by default, with the site-specific notes in the comments.

The two profile files are **near-complete paste-ready profiles** — site-focused supersets of
this chart's `values.yaml`, not an exhaustive copy: keys they omit (for example several
`shortTermMemory.*`, `autoscaling.*`, `networkPolicy.*`, `metrics.prometheusRule`,
`podDisruptionBudget.*`, `rag.prefetchFloor`, `security.requirePinnedKeys` and
`image.digest` keys in the scale charts) inherit the chart defaults in `values.yaml`, which
remains the authoritative full key list. Each file's header states which chart variant it
belongs to and when to choose that variant.
`values-hardened-g2.yaml` is the exception: an overlay fragment (see its header).

Both profiles set `security.metricsAuth: true`: `/metrics` requires an API key, the
ServiceMonitor auto-presents the deployment's `RAG_API_KEY` as its bearer, and while
`metricsAuth` is false the rendered VirtualService answers `/metrics` with 404.

## Secrets (full-scope template)

`secrets.template.yaml` (identical in all three charts' `values-examples/`) is the
placeholder-only, full-scope secret manifest: the four Secrets the chart consumes by name
(`rag-model-keys`, `rag-platform-keys`, `mcp-fleet-apikeys`, `rag-dataset-passwords`) with every key —
model API keys + `MODEL_*_URL` overrides, S3, `REDIS_PASSWORD` (scale charts), the internal
service-auth keys `QDRANT_API_KEY` (all charts) and `EMBED_BATCHER_TOKEN` (large), plus commented
optional OIDC-client-secret and STM-name-salt Secrets. Copy it **outside git**, fill the
`<FILL:...>` / `<NAMESPACE>` markers, `kubectl apply -n <ns> -f secrets.<site>.yaml`, then point
`modelSecrets.existingSecret` / `security.existingSecret` / `mcp.apiKey.existingSecret` /
`backups.protectedPasswords.existingSecret` at the Secrets. (`helm-scale-large/values-examples/secrets.g2.yaml` is the G2-site companion with the same full key scope and site-shaped URLs.) Every key carries an inline fill hint (`openssl rand -hex 16` vs `-hex 32` vs copy-from the serving deployment / object store / OIDC client / dataset). The file header carries the
per-key precedence, the **user-secret-mode** rule (the chart never generates
`QDRANT_API_KEY` / `EMBED_BATCHER_TOKEN` when `modelSecrets.existingSecret` is set — fill them
or Qdrant / the embed-batcher run open), and the apply/rollout sequence for rotations.


## Using them on PCAI

1. Import the packaged chart into PCAI once (PCAI users never run `helm install`).
2. Open the release's **Helm Values** editor and paste the whole example file in.
3. Adjust the lines marked `# SITE:` (endpoints, sizes, credentials).
4. Apply. PCAI substitutes `${DOMAIN_NAME}` before rendering.

Operators with cluster access can render-check first, without installing:

```bash
helm template <release> <chart-dir> -f <chart-dir>/values-examples/values.hosted-trial.yaml
```

## Where the real values live

Real per-site values (live credentials, per-customer endpoints) are kept in
`helm*/local/` — for this repo that directory is **gitignored, hardlink-ignored, and
excluded from packaged charts** (`.helmignore`). Never copy real credentials into this
folder or any tracked file; never commit them. See `helm/local/README.md` for the
convention.

This `values-examples/` folder is tracked in git but **also excluded from the packaged chart**
(`.helmignore` `values-examples/`): it is reference material for the repo and the PCAI Helm
Values editor, not part of the chart archive.
