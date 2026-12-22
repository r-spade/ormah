# MCP and Adapters

Verified against the current repository state on 2026-04-07.

Ormah exposes the same core memory engine through several adapter layers:

- MCP for supported MCP clients such as Claude Code and Codex
- a Pi extension with native memory tools and lifecycle hooks over HTTP
- a synchronous CLI HTTP adapter
- an OpenAI-style schema exporter for tool-calling agents

The core engine is not Claude-specific. What differs between clients is mostly setup and transport glue.

For installation and current per-client automation, see the
[client matrix](<11 - Setup and Installation.md#hooks>). Pi's extension setup is
documented in [its own guide](../integrations/pi-plugin/SETUP.md). These entry
points were checked against `b56eda99` on 2026-10-01.

## Adapter Architecture

```mermaid
flowchart LR
    subgraph Agents
        CLAUDE[Claude Code]
        CODEX[Codex]
        HUMAN[Human / terminal]
        OAIAGENT[Other tool-calling agent]
    end

    subgraph Adapters
        MCP[MCP adapter]
        CLIA[CLI adapter]
        OAIA[OpenAI adapter]
        SCHEMAS[tool_schemas.py]
        SPACE[space_detect.py]
    end

    subgraph Server
        API[FastAPI]
    end

    CLAUDE --> MCP
    CODEX --> MCP
    HUMAN --> CLIA
    OAIAGENT -. tool schema .-> OAIA

    MCP --> API
    CLIA --> API

    MCP --> SCHEMAS
    OAIA --> SCHEMAS
    MCP --> SPACE
    CLIA --> SPACE
```

## MCP Adapter

**Code**: `src/ormah/adapters/mcp_adapter.py`

The MCP adapter is a stdio server that proxies tool calls to the local HTTP API.

### What it exposes

MCP currently lists only the **6 core agent tools** from `TOOLS`:

- `remember`
- `recall`
- `recall_node`
- `mark_outdated`
- `submit_feedback`
- `run_maintenance`

This is an important distinction:

- `TOOLS` = 6 core agent tools
- `ADMIN_TOOLS` = 7 human/admin tools
- `ALL_TOOLS` = combined list used by the OpenAI adapter

So the docs should not say that the MCP `list_tools` call exposes all 13 tools. It does not.

### How MCP maintenance works

`run_maintenance` is special:

1. Phase 1: MCP posts `{}` to `/agent/maintenance` to reserve one assignment.
2. Only the winner receives `job_id`; the adapter polls that receipt until batches
   are ready, then returns readable batches, `job_id`, and UTC `expires_at`.
3. Phase 2: the agent submits `{"job_id": "<receipt>", "results": {...}}`.
4. MCP posts that receipt and payload, polls the same assignment, and reports
   `applied` only on matching completion. Empty `results: {}` is a submission.

A no-argument call during an active reservation returns terminal `busy` immediately,
without the active receipt or batches. A `job_id`-only call polls that assignment.
Expired, replaced, failed, or lost assignments stop polling; discard stale analysis
and stop that run. Duplicate submissions are rejected, including during application.
A result already being applied can be checked with its receipt; do not resubmit it.

**Protocol update:** results now require the explicit Phase 1 `job_id`. MCP and Pi
no longer infer it from session state, because agents may share a session. Update
installed maintenance agent templates with the normal setup/update flow. There is
no compatibility fallback for results lacking a receipt. The normal human flow is
still two calls. Analysis expires after 30 minutes by default; see
[configuration](12%20-%20Configuration%20Reference.md#agent-backed-maintenance).

## Tool Schemas

**Code**: `src/ormah/adapters/tool_schemas.py`

`tool_schemas.py` is the canonical definition source.

### Agent tools

These are the tools exposed through MCP.

### Admin tools

These are available for admin/API/OpenAI-style usage, but not listed by the MCP server today.

### Combined export

The OpenAI adapter exports `ALL_TOOLS`, so OpenAI-style integrations can use the full set rather than just the 6 MCP tools.

## CLI Adapter

**Code**: `src/ormah/adapters/cli_adapter.py`

The CLI adapter is a synchronous HTTP client around the same API.

Common commands:

- `ormah recall`
- `ormah remember`
- `ormah node`
- `ormah outdated`
- `ormah ingest`
- `ormah ingest-session`
- `ormah stats`
- `ormah whisper inject`
- `ormah whisper store`
- `ormah whisper setup`

## Whisper Hook Commands

### `ormah whisper inject`

This command:

1. reads hook JSON from stdin
2. extracts `prompt`, `cwd`, and `session_id`
3. detects `space` from the hook-provided cwd
4. calls `POST /agent/whisper`
5. returns `additionalContext` JSON back to the calling hook client
6. increments a per-session counter in `~/.cache/ormah/whisper-cursors.json`
7. may append a nudge
8. may spawn `ormah whisper store` periodically in the background

It is intentionally fail-fast and silent on server / timeout failures so it never blocks the user prompt path.

Today, both Claude Code and Codex install this same CLI hook command during setup.

### `ormah whisper store`

This command:

1. reads hook JSON from stdin
2. resolves the transcript path from the provided path or `session_id`
3. loads a byte-offset cursor from `~/.cache/ormah/whisper-cursors.json`
4. parses only new transcript content since the last offset
5. skips extraction if there are too few user turns or no new text
6. posts the parsed conversation to `/ingest/conversation` with `extra_tags=whisper-out`
7. updates the cursor only after a successful extraction

The transcript resolver currently checks both:

- `~/.claude/projects`
- `~/.codex/sessions`

## Whisper Setup Helper

`ormah whisper setup` writes Claude Code hook configuration.

- local target: `.claude/settings.local.json`
- global target: `~/.claude/settings.json` when `--global` is used

It keeps every hook Ormah did not write, and leaves a settings file it cannot parse unchanged (exit code 1). When a user-scoped Ormah plugin is enabled, it changes nothing and says so (exit code 0). Pass `--force` to write the hooks anyway, for example in a project that turns the plugin off. A re-run replaces Ormah's own entries. It changes nothing but hooks: the MCP server, agent and slash command belong to `ormah setup`.

This helper is Claude-specific. Codex hook setup is handled through `ormah setup`, which writes `~/.codex/hooks.json`.

## OpenAI Adapter

**Code**: `src/ormah/adapters/openai_adapter.py`

The OpenAI adapter does not talk to the server directly. It exports tool schemas in OpenAI function-calling format.

That means:

- transport is up to the caller
- schema set is `ALL_TOOLS`
- it is a schema conversion layer, not a runtime proxy like MCP

### What it is for

This adapter exists for developers building their own OpenAI-style tool-calling agent around Ormah.

Typical use:

1. call `get_openai_tools()`
2. pass those tool definitions into the OpenAI SDK / Responses API / tool-calling model
3. when the model chooses a tool, your application executes the corresponding Ormah API call

So this adapter helps with **tool declaration**, not **tool execution**.

### Who uses it

- a custom app using the OpenAI SDK
- a tool-calling agent stack that wants OpenAI-format tool schemas instead of MCP

### Who does not use it directly

- Claude Code via MCP
- the Ormah CLI
- the MCP server itself

In the current repo, this adapter is mostly an integration helper. It exists and is accurate, but it is not a major internal runtime path like the MCP adapter.

## Space Detection

**Code**: `src/ormah/adapters/space_detect.py`

Space resolution is shared by MCP and CLI paths:

1. explicit value when provided
2. `ORMAH_SPACE` env override
3. git top-level directory name
4. cwd basename fallback

## Walkthrough: MCP client calls `remember`

1. Claude Code or Codex decides to call `remember`
2. MCP receives the stdio tool call
3. MCP adds default space context when needed
4. MCP posts to `/agent/remember`
5. FastAPI route delegates to `MemoryEngine.remember()`
6. MCP converts the HTTP response back into `TextContent`

## Code Anchors

- `src/ormah/adapters/mcp_adapter.py`
- `src/ormah/adapters/cli_adapter.py`
- `src/ormah/adapters/openai_adapter.py`
- `src/ormah/adapters/tool_schemas.py`
- `src/ormah/adapters/space_detect.py`
