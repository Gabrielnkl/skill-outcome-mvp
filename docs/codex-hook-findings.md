# Codex hook / transcript probe findings

Tested against `codex-cli 0.179.0` on 2026-12-30 using a throwaway local
marketplace plugin (`skill-outcome-probe`) installed with:

```bash
codex plugin marketplace add <dir>
codex plugin add skill-outcome-probe@skill-outcome-probe
codex exec --skip-git-repo-check --dangerously-bypass-hook-trust ...
```

The probe plugin was removed from `~/.codex` after testing.

## Plugin manifest and hooks

- `.codex-plugin/plugin.json` accepted `"hooks": "./hooks.json"`.
  - Inlining the event map directly in `plugin.json` (`"hooks": {"Stop": [...]}`)
    is **ignored**: `ignoring hooks: expected a string, string array, object, or
    object array; found object`.
  - `hooks.json` shape:
    ```json
    {
      "hooks": {
        "Stop": [{ "hooks": [{ "type": "command", "command": "python3 ${PLUGIN_ROOT}/scripts/probe.py" }] }]
      }
    }
    ```
- Hook command env contains all of: `PLUGIN_ROOT`, `PLUGIN_DATA`,
  `CLAUDE_PLUGIN_ROOT`, `CLAUDE_PLUGIN_DATA`.
  - `PLUGIN_ROOT` is the materialized copy under
    `~/.codex/plugins/cache/<plugin>/<plugin>/<version>/`.
  - `PLUGIN_DATA` is `~/.codex/plugins/data/<plugin>-<marketplace>/`.
- `${PLUGIN_ROOT}` expands inside the command string.
- Non-interactive `codex exec` without `--dangerously-bypass-hook-trust` ran
  silently **without firing hooks** (no error, just no hook execution). Trust
  must be approved (TUI `/hooks`) or bypassed for non-interactive tests.
- Command hooks are synchronous; debug logs show `hook: Stop` /
  `hook: Stop Completed` around turn completion.
- Events observed: `SessionStart`, `UserPromptSubmit`, `PostToolUse`, `Stop`,
  `SessionEnd`, `Interrupt`.
  - `SubagentStop` did not fire in these single-agent runs.
  - On SIGINT during a turn: `Interrupt` fired with `turn_id`; **`Stop` did not
    fire**; `SessionEnd` fired with `reason: "other"`.

## Hook payloads

- `SessionStart`: `session_id`, `transcript_path`, `cwd`, `model`,
  `permission_mode`, `source: "startup"`.
- `UserPromptSubmit`: adds `turn_id`, `prompt`.
- `Stop`: `session_id`, `turn_id`, `transcript_path`, `cwd`, `model`,
  `permission_mode`, `stop_hook_active`, `last_assistant_message`.
  - No `prompt` field; it is in the transcript.
- `PostToolUse`: `turn_id`, `tool_name`, `tool_input`, `tool_response`,
  `tool_use_id`.
  - `tool_response` is plain text output, **no exit code**.
  - Fired for the code-mode Bash call (`tool_name: "Bash"`), did not fire for
    the `apply_patch` call executed inside code mode.
  - Not sufficient for tool-error / failed-mutation detection on its own.
- `Interrupt`: `turn_id` (plus session/transcript/cwd/model).
- `SessionEnd`: includes `reason`; no `turn_id`.

`PostToolUse.cwd` was the working directory of the command (e.g. the skill
directory when the agent passed `workdir`), not the workspace root.

## Transcript (`transcript_path`)

JSONL rollout, one JSON object per line. Header `type: "session_meta"` has
`id`, `cwd`, `cli_version`, model/provider, runtime workspace roots, and
`base_instructions`. Relevant item shapes:

### Skill invocation is explicit

When `$probe-skill` was named in the prompt, Codex injected a `response_item`
message with `role: "user"` whose content is the full skill text:

```
<skill>
<name>probe-skill</name>
<path>/.../.codex/skills/probe-skill/SKILL.md</path>
---
<frontmatter + body>
</skill>
```

No `SKILL.md` file read appeared as a tool call — the content was injected
directly for a `$name` mention. Without `$`, the model reads `SKILL.md` via a
shell command instead (see follow-up results), so detection needs both the
injected `<skill>` blocks and `SKILL.md` read commands.

### Structured tool results

`event_msg` with `type: "item_completed"` carries structured items, e.g.:

```json
{
  "type": "item_completed",
  "turn_id": "...",
  "item": {
    "type": "CommandExecution",
    "id": "exec-...",
    "command": ["/usr/bin/bash", "-lc", "false"],
    "cwd": "file:///...",
    "status": "failed",
    "aggregated_output": "",
    "exit_code": 1
  }
}
```

Observed item types in these runs: `UserMessage`, `AgentMessage`,
`CommandExecution`. Success/failure and `exit_code` are structured here, unlike
`PostToolUse`.

`response_item` entries also include raw `custom_tool_call` (code-mode JS
wrapper) and `custom_tool_call_output`. Failed `apply_patch` inside code mode
did **not** produce a structured `FileChange` item; its failure appeared only
as text in `custom_tool_call_output`:

```
Script failed
...
Script error:
apply_patch verification failed: Failed to read file to update
.../does-not-exist.txt: No such file or directory (os error 2)
```

### Other useful lines

- User prompt: `event_msg` `item_completed` `UserMessage` and `response_item`
  `message` role `user`.
- Final assistant text: `event_msg` `item_completed` `AgentMessage` with
  `phase: "final_answer"`, plus `task_complete.last_agent_message`.
- Turn boundary: `event_msg` `task_started` / `task_complete` carry `turn_id`
  and `root_turn_id`.
- `world_state` contains the skills catalog and environment info, not usage.

## Design implications

1. **Minimal hook set works.** A `Stop` command hook plus transcript parsing
   gives everything `finalize_turn` needs: used skills, prompt, final answer,
   tool errors, and failed mutations. No `PostToolUse` hook required for v1.
   `Interrupt` is registered only to clear a stale spool; interrupted turns are
   skipped (`Stop` does not run on interrupt).
2. **Skill attribution: combine two signals.** Parse
   `<skill><name>…</name><path>…</path>` from `response_item` messages (for
   `$name` mentions), and detect successful shell reads of a `SKILL.md`
   belonging to a discovered skill root / plugin cache (for plain-text
   invocations). Plugin skills are named `plugin:skill`; path points into
   `~/.codex/plugins/cache/...`.
3. **Tool errors come from transcript, not PostToolUse.** Use structured
   `event_msg.item_completed` `CommandExecution` (`status`, `exit_code`,
   `aggregated_output`). Failed `apply_patch` needs a text fallback over
   `custom_tool_call_output` (or code-mode tool input parsing) until/unless a
   structured `FileChange` failure item is observed.
4. **Store the sidecar in the project, spool in `PLUGIN_DATA`.**
   Hook payloads expose project `cwd` and `PLUGIN_DATA` is per-plugin under
   `~/.codex/plugins/data/…`.
5. **Non-interactive trust behavior matters for docs/CI.** Real installs need
   hook approval once (`/hooks` in TUI). CI/smoke tests can use
   `--dangerously-bypass-hook-trust`, but the README must explain the normal
   trust flow. Because untrusted hooks fail silently in `codex exec`, the
   plugin should document how to verify it is active (`skill-outcome list` or
   a doctor command).
6. **Hook command should stay fast and synchronous-safe.** Stop runs inline.
   Spawn a detached worker / async handoff for verifiers and judge; return 0
   immediately.

## Follow-up probe results

### Transcript flush timing at `Stop`

A second probe copied `transcript_path` from inside the `Stop` hook and
compared it with the final file after exit:

- `Stop` snapshot: 40 lines, ending with the turn's final `AgentMessage`,
  matching `response_item` assistant message, `token_usage_record`, and
  `token_count`.
- Final transcript after exit: 41 lines; the only line appended after `Stop`
  was `event_msg/task_complete`.

So the transcript is flushed through the final answer when `Stop` runs. Parse
items scoped to the hook's `turn_id`/`root_turn_id`; use
`last_assistant_message` as a fallback.

### Plugin-provided skills

- Catalog entry is prefixed: `skill-outcome-probe:probe-plugin-skill`
  (also visible as a developer-message line
  `skill-outcome-probe:probe-plugin-skill: (file: r8/.../SKILL.md)`).
- Path: `~/.codex/plugins/cache/<plugin>/<plugin>/<version>/skills/<skill>/SKILL.md`.
- With an explicit `$skill-outcome-probe:probe-plugin-skill` mention, Codex
  injects the same `<skill>` message shape:
  `<name>skill-outcome-probe:probe-plugin-skill</name>` and the cache path.
- Without `$`, Codex does **not** inject plugin skill content; the model reads
  it via a shell command (`cat .../skills/probe-plugin-skill/SKILL.md`,
  visible as a `CommandExecution`). Detection must therefore cover both:
  `<skill>` blocks and tool calls that read a `SKILL.md` under a skill root or
  plugin cache. Note this run also showed the model trying a wrong path first
  (a partial cache path) before finding the real one — only a successful read
  of an existing `SKILL.md` should count.

### `apply_patch` success

- `PostToolUse` fires for successful `apply_patch` calls, with
  `tool_name: "apply_patch"`, `tool_input: {"command": "*** Begin Patch ..."}`
  and `tool_response` text (`Exit code: 0 ... Success. Updated the following
  files: ...`).
- Transcript has a structured `event_msg.item_completed` item:
  ```json
  {
    "type": "FileChange",
    "id": "exec-...",
    "changes": {"/abs/path/foo.txt": {"type": "add", "content": "one\ntwo\n"}},
    "status": "completed",
    "stdout": "Success. Updated the following files:\nA foo.txt\n",
    "stderr": ""
  }
  ```
  Observed change types: `add`, `delete` (`update` expected for in-place
  edits).

### `apply_patch` failure

- No `FileChange` item and (in the earlier run) no `PostToolUse` event.
- The failure is only in the code-mode response pair:
  - `response_item/custom_tool_call` with `name: "exec"` whose `input`
    contains `tools.apply_patch("*** Begin Patch\n...*** End Patch")`.
  - `response_item/custom_tool_call_output` containing
    `Script failed ... Script error:\napply_patch verification failed: ...`.
- Extraction needs to pair `call_id`s, detect `tools.apply_patch` in the
  call input, and parse the target path from the patch header / error text.

### MCP tool calls

- Both success and failure produce structured transcript
  `event_msg.item_completed` items:
  ```json
  {
    "type": "McpToolCall",
    "server": "probe",
    "tool": "probe_echo",
    "arguments": {"message": "hello"},
    "status": "completed",          // or "failed"
    "result": {"content": [{"type": "text", "text": "echo: hello"}], "isError": false}
  }
  ```
  A failed call had `status: "failed"` and
  `result: {"content": [{"type": "text", "text": "intentional probe failure"}], "isError": true}`.
- `PostToolUse` fired only for the successful call (`tool_name` was
  `mcp__probe__probe_echo`, `tool_response` a dict with `content`/`isError`).
  The failed MCP call produced **no** `PostToolUse` event.
- Transcript is the source of truth for MCP errors.

## Resolved open items

- [x] Transcript flush at `Stop` — flushed through final answer; only
  `task_complete` lands after `Stop`.
- [x] Successful `apply_patch` shape — `FileChange` item + `PostToolUse`.
- [x] Failed `apply_patch` shape — code-mode `custom_tool_call_output` text
  fallback.
- [x] MCP tool call shape — `McpToolCall` item with structured `status` and
  `result.isError`.
- [x] Plugin skill naming/path — `plugin:skill` name, path under
  `~/.codex/plugins/cache/<plugin>/<plugin>/<version>/skills/`.
- [x] Interrupted-turn policy: skip (no outcome sample). The plugin's
  `Interrupt` hook only clears any pending spool; `Stop` never fires.

## Saved raw fixtures (this machine, /tmp)

- `/tmp/opencode/codex-probe-fixtures/skill-turn.jsonl`
- `/tmp/opencode/codex-probe-fixtures/failed-tools-turn.jsonl`
- `/tmp/opencode/codex-probe-fixtures/plugin-skill-plain-turn.jsonl`
- `/tmp/opencode/codex-probe-fixtures/plugin-skill-dollar-turn.jsonl`
- `/tmp/opencode/codex-probe-fixtures/apply-patch-turn.jsonl`
- `/tmp/opencode/codex-probe-fixtures/mcp-tool-turn.jsonl`
- `/tmp/opencode/codex-probe-fixtures/mcp-events.jsonl`
- `/tmp/opencode/codex-probe-fixtures/stop-snapshot-turn.jsonl`

These contain local paths and account/session metadata; sanitize before
committing as test fixtures.
