# harness_mods — client-side glue for the AI agent harnesses

Optional, host-side modifications for the agent runtimes (DeepSeek Harness / DSH and opencode) so a
session can write to this server's long-term memory. Nothing here is imported by the RAG server, built
into the image, or needed to deploy it — these are templates you copy onto the machine that runs the
harness.

| Path | What it is |
|---|---|
| [`opencode-memory/`](opencode-memory/) | opencode plugin + tool templates (`plugins/*.ts`, `tools/session-id.ts`) |
| [`opencode.jsonc`](opencode.jsonc) | opencode MCP config template (memory + knowledge connections) |
| [`dsh-memory/`](dsh-memory/) | DSH host-plugin template (`plugins/session-memory-logger.ts`) |

Start at [MEMORY.md § 4](../documentation/MEMORY.md) for the install steps and at
[AGENTS.md](../documentation/AGENTS.md) for the recall/write policy an agent should follow.

A DSH session that talks to the PCAI LLM gateway needs **none** of this: the gateway's session distiller
writes memory with the caller's own key. These writers exist for sessions that never reach the gateway.
