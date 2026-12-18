# DeepSeek Harness (DSH) × Multimodal RAG Memory

How DSH sessions reach the Multimodal RAG long-term store. The store itself — what a memory
is, what the server guarantees, and the preferred writer — is in [MEMORY.md](../../documentation/MEMORY.md).

## 1. Sessions that go through the gateway need nothing here

A DSH session that talks to the PCAI LLM gateway feeds the gateway's canonical conversation
store, and the gateway's session distiller captures, summarises and writes it with the
caller's own RAG key ([MEMORY.md](../../documentation/MEMORY.md) § 2). Nothing is installed in DSH.

The one client-side piece is the `mm-rag` MCP server in the agent's tool set, for on-demand
recall (`search_memory`, `recall_playbooks`) — an MCP client row, not a memory writer.

## 2. When the traffic does not go through the gateway

Two optional harness-side writers. Use one when the session never reaches the gateway, or for
a harness-side record in addition to the distiller. Both write to the same ★ dataset.

### 2.1 The session-memory-distiller profile plugin

`@deepseek-ai/dsh-session-memory-distiller` distils the session in the harness and writes it.

- Needs `provider` and `model` for the summariser, plus the transport `url`.
- Needs either a ★ binding on the caller's identity, or `RAG_MEMORY_DATASET` and
  `RAG_MEMORY_PASSWORD` in the DSH process env.
- Without `provider` + `model`, every write falls back to the raw transcript
  (`kind: session_history`) instead of a distilled summary.

### 2.2 The host plugin template in this directory

[`plugins/session-memory-logger.ts`](plugins/session-memory-logger.ts) mirrors the opencode
logger. It listens to `session/event`, waits for ~5 s of quiet, flushes on `session/disposed`,
reconstructs the ordered model surface with `sessionQuery.readSurface`, and writes it as one
`kind: session_history` memory. It must be a **host** plugin: it needs the Node `process`
(env) and `fetch` (network), which the dynamic-package sandbox blocks.

Runtime requirements:

- the `sessionQuery` service (the debounce uses plain Node timers);
- `RAG_MEMORY_DATASET` + `RAG_MEMORY_PASSWORD` in the DSH process env — without them the
  plugin logs `disabled` and writes nothing;
- `NODE_EXTRA_CA_CERTS` pointing at the private CA when the RAG server uses one (Node `fetch`
  does not read the system trust store).

Install, from the DSH checkout (`~/.dsh` is outside this repo):

1. Copy the package in as a host package, register it in `tsconfig.host.json`, add it as a CLI
   dependency, and symlink it into `~/.dsh/profiles/node_modules/` — a missing symlink shows
   up as *Cannot find package … imported from `~/.dsh/profiles/web/`*.
2. Add the host-composition row to `~/.dsh/profiles/web/cordis.patch.yml` (host plane, not a
   preset row — it listens to host `session/event` and writes cross-session memory):

       - id: session-memory-logger
         name: '@deepseek-ai/dsh-session-memory-logger'
         config:
           url: https://rag-mcp-server.<domain>/mcp

3. `pnpm install && pnpm build`, then restart DSH.

## 3. What the server does with it

Each write is an ordinary `add_memory` call, so the store's guarantees apply: a new
`session_history` for the same `session_id` replaces the previous chunks in place (supersede
per `session_id` + `kind`), a near-duplicate at cosine ≥ 0.995 is skipped, and the record is
stamped `source: dsh:memory`, distinguishing it from `gateway:distiller`, `opencode:memory`
or `openwebui:memory`.

The recall/write policy an agent should follow is in [AGENTS.md](../../documentation/AGENTS.md); the
opencode equivalent of this page is [`../opencode-memory/`](../opencode-memory/).
