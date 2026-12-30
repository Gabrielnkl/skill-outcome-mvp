# skill-outcome-mvp

A standalone, dependency-free MVP of **end-of-turn outcome telemetry for agent skills**, extracted from [NousResearch/hermes-agent#68248](https://github.com/NousResearch/hermes-agent/pull/68248).

Hermes already knows when the machinery breaks and when the loop ends with text. This answers a third question: **did the work actually hold up?** The answer is attributed only to the skills that ran this turn, flows into a per-skill sidecar, and drives a `needs_review` curator flag.

This repo is a clean-room, self-contained Python implementation of the PR's core ideas. It is **not** wired into hermes-agent; the auxiliary judge is a pluggable callable so you can back it with any model or a mock.

## What's implemented

| Layer | Module | What it does |
|---|---|---|
| **Sidecar telemetry** | `skill_outcome/sidecar.py` | Bounded 20-sample outcome window (`True` pass, `False` fail, `None` neutral), aligned reasons, `failure_rate()`, `needs_review` flag (on at ≥50% failures with ≥4 samples, off on recovery, cleared on archive), per-turn ID deduplication for usage and outcomes (bounded to the most recent 256 turn IDs per skill), file-locked and atomically replaced JSON shared safely across processes. |
| **Per-turn attribution** | `skill_outcome/turn_context.py` | Immutable `ContextVar` accumulator armed at turn start, written through the single `bump_use()` chokepoint, disarmed at turn end. Child contexts/subagents cannot pollute the parent turn. |
| **Opt-in verifiers** | `skill_outcome/verify.py` | `SKILL.md` declares `metadata.hermes.verify` (`run`, `applicability_check`, `timeout_seconds`). Runs strict-JSON verifier subprocesses with a shared turn budget, bounded output capture (64 KiB per stream by default with a truncation note in the reason), and process-group kill on timeout. Non-zero applicability probe → `SKIP` (recorded as nothing). |
| **Trust boundary** | `skill_outcome/verify.py`, `skill_outcome/trust.py` | Declaring a verifier is not consent. Provenance comes from trusted discovery context (user-managed trust file and known local roots), never from `SKILL.md` metadata. Enabling is gated by `is_verify_optin_eligible()` (agent-created/curator-managed always; bundled only with `prune_builtins`; hub/external/protected/unmanaged never). Consent is bound to the resolved skill path and eligibility is checked again before execution. Disabling is always allowed. |
| **Outcome judge + citation gate** | `skill_outcome/outcome.py` | Balanced JSON extraction, numbered per-turn evidence catalog (verifier verdicts, tool errors, failed file mutations), mechanical validation of every blame citation, down-only attribution, eval failure never breaks the turn. |
| **Curator reporting** | `skill_outcome/curator.py` | `needs_review` list, priority candidates (needs_review first, then failure rate), `no_signal=` and `recent_unknown=` diagnostics. |
| **Codex adapter** | `skill_outcome/codex_adapter.py` | Extracts per-turn skills (`<skill>` blocks + successful reads of an existing `SKILL.md`), successful command/MCP/file-change summaries, tool/MCP errors, failed mutations (including code-mode `apply_patch`), prompt and final answer from Codex rollout JSONL. |
| **Codex plugin** | `plugins/skill-outcome/` | `Stop` + `Interrupt` hooks. `Stop` spools the payload and exits immediately; a detached worker runs verifiers/judge and writes `<cwd>/.skill-outcome/sidecar.json`. `Interrupt` discards the pending spool (interrupted turns are skipped). |
| **CLI** | `skill_outcome/cli.py` | `list` (with Verify column), `verify <name> [--disable]`, `curator status`, `record`. Discovers `skills/`, `.codex/skills/`, `.agents/skills/`, global roots, and plugin cache skills. |

## Codex plugin

The repo root is also a local Codex marketplace (`.agents/plugins/marketplace.json`)
and `plugins/skill-outcome/` is the plugin (manifest, `hooks.json`, hook entrypoint,
and a vendored copy of `skill_outcome` for Codex's plugin cache).

```bash
cd /path/to/skill-outcome-mvp
codex plugin marketplace add "$PWD"
codex plugin add skill-outcome@skill-outcome
```

Codex requires hook trust once. In the TUI open `/hooks` and approve the plugin's
hooks. Non-interactive smoke tests can pass `--dangerously-bypass-hook-trust` to
`codex exec`; without approval or bypass, hooks silently do not fire. To confirm
the plugin is active, run one turn and check that `.skill-outcome/sidecar.json` in
the workspace gained a `use_count` (or run `skill-outcome --root <workspace> list`).

### What the plugin does

- **`Stop` hook:** writes the payload to `${PLUGIN_DATA}/pending/`, spawns a
  detached worker, and returns 0 immediately so the turn never waits on
  verifiers or a judge.
- **Worker:** claims the turn idempotently under `${PLUGIN_DATA}/processed/`,
  parses the transcript via `codex_adapter.extract_turn()`, records use for each
  used skill, then calls `finalize_turn()` with tool errors and failed
  mutations. Mechanical verifiers run first; the optional judge is **off by
  default**.
- **Recoverable claims:** a claim is `{status: "in_progress", owner, started_at,
  claimed_at, heartbeat_at, ...}` guarded by a per-turn lock file. A live worker
  holds an OS liveness lock for the duration of processing and refreshes
  `heartbeat_at` periodically, so a long-running live worker is never reclaimed
  merely because processing outlived `claim_stale_seconds`. Telemetry writes
  (usage and outcomes) re-check ownership under the claim lock before each
  side effect and persist the turn ID in the sidecar, so replaying a turn after
  a crash skips already-applied usage and outcome writes instead of inflating
  counts or adding duplicate samples. A worker only finalizes (atomic replace)
  or removes the claim if it still owns it. Duplicate `Stop` events see the live
  or completed claim and return `duplicate` without recording again; if a
  worker crashes mid-turn, the OS releases its liveness lock and a later worker
  reclaims the claim once its heartbeat is older than `claim_stale_seconds`
  (default 300s, configurable in `.skill-outcome/config.json` or
  `SKILL_OUTCOME_CLAIM_STALE_SECONDS`). Legacy `in_progress` markers without
  timestamps are treated as stale.
- **Verifier working directory and output:** in the Codex hook, verifiers and
  applicability checks run with the **workspace cwd** and with `SKILL_DIR`
  pointing at the skill directory, so a skill shipped outside the workspace can
  use `run: python3 "$SKILL_DIR/verify.py"`. Verifier opt-in still comes from
  the project sidecar (`skill-outcome verify <name>`). Verifier stdout/stderr
  capture is bounded (64 KiB per stream by default); excessive output is
  discarded and the reason includes a clear
  `[stdout/stderr truncated at N bytes]` note. On timeout the verifier's whole
  process group is killed so backgrounded children cannot outlive it.
- **`Interrupt` hook:** removes any pending spool for the turn. Interrupted turns
  do not fire `Stop` and are intentionally not recorded (no outcome sample).
- **Recursion guard:** judge subprocesses run with `SKILL_OUTCOME_INTERNAL=1`;
  hooks invoked inside those sessions exit immediately without spooling.

### Project configuration

Optional `.skill-outcome/config.json` in the workspace (missing/corrupt means
defaults):

```json
{
  "confidence_threshold": 0.7,
  "run": "auto",
  "verify_budget_seconds": 60,
  "claim_stale_seconds": 300,
  "judge": {
    "enabled": false,
    "command": [
      "codex", "exec", "--skip-git-repo-check", "--ephemeral",
      "--sandbox", "read-only", "--color", "never", "-"
    ],
    "timeout_seconds": 120
  }
}
```

`judge.enabled` defaults to `false`; setting `SKILL_OUTCOME_JUDGE=1` in the hook
environment enables it without editing the file. The judge command receives the
judge prompt on stdin and must print the judge JSON on stdout. It runs in a clean
temporary directory with `SKILL_OUTCOME_INTERNAL=1` set; the default command uses
`codex exec` in read-only sandbox mode. Judge stdout and stderr are each capped
at 64 KiB like verifier subprocesses; truncation is annotated on the verdict
reason (or parse error), and timeouts kill the judge process group.

Plugin runtime files live under `${PLUGIN_DATA}` (normally
`~/.codex/plugins/data/skill-outcome-skill-outcome/`): `pending/`, `processed/`
(owner-tagged claims/completions plus per-turn `.lock` and `.alive` files),
`turns.jsonl`,
`errors.jsonl`, and temporary judge runs. The project owns
`<cwd>/.skill-outcome/sidecar.json`, which is file-locked, atomically replaced,
and stores bounded per-skill turn IDs so concurrent hook workers, crash replay,
and the CLI can share it idempotently. Claim completion writes are atomic and
owner-checked; a crashed worker's claim is reclaimed only after the configured
stale threshold.

Each completed turn log retains the judge verdict fields and the numbered
evidence catalog (up to 100 entries, with each evidence text capped at 500
characters) so a `failure_points` citation can be inspected after the turn.

### Editing the plugin bundle

Codex materializes plugins into its cache, so `plugins/skill-outcome/skill_outcome/`
is a copy of `src/skill_outcome/`. After changing the core package, run:

```bash
python3 scripts/sync_plugin.py
```

The test suite fails if the copy is stale.

Raw hook/transcript probe findings are in
[`docs/codex-hook-findings.md`](docs/codex-hook-findings.md); sanitized fixtures
live in `tests/fixtures/codex/`.

## Attribution rules

- Mechanical verifier **PASS** → records `True` (even on clean no-eval turns).
- Mechanical verifier **FAIL** → records `False` and is foreclosed: no judge can overturn it, judge `failure_points` are ignored, and other unverified skills are not given neutral samples from that failed turn.
- Judge success (`task_succeeded: true`) for an unverified skill:
  - `confidence >= confidence_threshold` → records **NEUTRAL** (`None`), a real window sample that can slide failures out but never claims a pass.
  - `confidence < confidence_threshold` → records **nothing** (no neutral manufactured from a low-confidence success).
- Judge failure (`task_succeeded: false`) records **FAIL** for an unverified skill only through a valid failure citation, and only when `confidence >= confidence_threshold` (except a citation to the exact skill's verifier **FAIL**, which is hard `False` regardless of confidence). Missing, rejected, or low-confidence citations record **nothing** for that skill; the judge's reason is preserved in notes.
- Judge `failure_points` are citations: `{"skill": "<name>", "evidence": [<catalog ids>]}`.
  - Citation to the exact skill's verifier **FAIL** → hard `False` regardless of confidence.
  - Citations must include at least one real evidence ID. Legacy bare-name and empty-evidence citations are rejected.
  - Citation to tool-error / failed file-mutation evidence → confidence-gated (`>= threshold` records `False`; below records nothing).
  - Successful command/file-change summaries are included as context but cannot support blame. Fabricated IDs, successful evidence, cited verifier **PASS** results, and another skill's **FAIL** are rejected; record nothing for that skill and retain the rejection reason in notes.
- Malformed or non-JSON judge output (including JSON lost to stdout truncation) → judge evaluation fails, records nothing for unverified skills, and does not break the turn; mechanical verifier outcomes are still recorded.
- Judge only runs when a verifier failed, an unverified skill ran, or `OutcomeConfig(run="always")`.
- A missing/unreadable rollout transcript is logged as `missing_transcript`, separate from a readable turn with no detected skills.
- A skill is recorded at most once per turn; valid eval blame can override a narrow verifier PASS.

## Quickstart

Requires Python 3.10+ and nothing else (stdlib only).

```bash
# Run the tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run the end-to-end demo
PYTHONPATH=src python3 examples/demo.py

# Optional: install the CLI
pip install -e .
skill-outcome --help
```

### CLI walkthrough

Create a workspace with a `skills/<name>/SKILL.md`:

```bash
mkdir -p demo-workspace/skills/pdf-report
cp examples/skills/pdf-report/* demo-workspace/skills/pdf-report/
cd demo-workspace

skill-outcome list
# SKILL       STATE   USES  VERIFY     FAIL_RATE  REVIEW
# pdf-report  active  0     available  -          no

skill-outcome verify pdf-report          # explicit user consent
skill-outcome record pdf-report --outcome fail --reason "missing DONE marker"
# ... after 4 failures:
skill-outcome curator status
# curator: 1 tracked skill(s), needs_review=1
# needs review (1): pdf-report
#   - pdf-report: state=active failure_rate=100% samples=4 no_signal=false recent_unknown=0 ...
```

### Using the API in a turn

```python
from skill_outcome import (
    OutcomeConfig,
    SkillSidecarStore,
    arm_turn_skill_accumulator,
    bump_use,
    disarm_turn_skill_accumulator,
    discover_skills,
    finalize_turn,
    turn_used_skills,
)

store = SkillSidecarStore(".skill-outcome/sidecar.json")
skills = discover_skills("skills")

token = arm_turn_skill_accumulator()
try:
    bump_use(store, "pdf-report")      # wherever a skill actually executes
    used = turn_used_skills()
    result = finalize_turn(
        store,
        skills,
        used,
        tool_errors=[],                # ToolError(tool, message)
        failed_mutations=[],           # FileMutation(path, error)
        evaluator=my_aux_judge,        # prompt -> JSON str / dict / JudgeVerdict
        config=OutcomeConfig(confidence_threshold=0.7, run="auto"),
        task_summary="user's request and final answer summary",
    )
finally:
    disarm_turn_skill_accumulator(token)
```

`evaluator` receives a prompt containing the used skills and numbered evidence catalog, and should return the judge JSON described in `build_judge_prompt()`.

## Trusted provenance

Verifier eligibility is **not** granted by `metadata.hermes.provenance` in
`SKILL.md`. That field is parsed as descriptive metadata only
(`Skill.declared_provenance`) and is never consulted for eligibility. A skill
cannot make itself eligible by editing its own `SKILL.md`.

Provenance is resolved from trusted discovery context instead:

1. **User-managed trust file** at `~/.config/skill-outcome/trust.json`
   (override with `SKILL_OUTCOME_TRUST_FILE`). Entries win over root defaults:

   ```json
   {
     "skills": {
       "my-skill": "agent_created",
       "vendor-skill": "bundled"
     },
     "roots": [
       {"path": "/opt/company-skills", "provenance": "curator_managed"}
     ]
   }
   ```

   Manage per-skill entries with:

   ```bash
   skill-outcome trust set my-skill --provenance agent_created
   skill-outcome trust list
   skill-outcome trust remove my-skill
   ```

2. **Known user roots:** `~/.codex/skills` and `~/.agents/skills` resolve to
   `curator_managed`; `~/.codex/plugins/cache` resolves to `external`.
3. **Known workspace roots:** `<workspace>/skills` resolves to
   `agent_created`; project-local `.codex/skills` and `.agents/skills` resolve
   to `unmanaged`.
4. **Everything else** resolves to `unmanaged`.

The eligibility policy is unchanged: `agent_created` and `curator_managed` are
always eligible; `bundled` is eligible only with `--prune-builtins`;
`hub_installed`, `external`, `protected`, and `unmanaged` are never eligible.
Disabling a verifier is always allowed. `skill-outcome verify --provenance` is
rejected as an eligibility override; use the trusted config flow above.

Current limits: provenance is local path/name based and not cryptographically
verified; the trust file and the project sidecar (`.skill-outcome/sidecar.json`)
are user-owned files, and eligibility is enforced at opt-in time.

## Declaring a verifier

```markdown
---
name: pdf-report
description: Generate a PDF report and verify it.
metadata:
  hermes:
    verify:
      run: python3 verify.py
      applicability_check: test -f output.txt
      timeout_seconds: 10
---
```

The verifier must print strict JSON on stdout:

```json
{"success": true, "reason": "output.txt contains DONE marker"}
```

## Repository layout

```
src/skill_outcome/
  sidecar.py       outcome window + needs_review + JSON persistence
  verify.py        eligibility, opt-in, subprocess verifiers, turn budget
  turn_context.py  ContextVar turn accumulator + bump_use chokepoint
  outcome.py       judge parsing, evidence catalog, citation gate, finalize_turn
  curator.py       needs_review report + priority candidates
  skills.py        SKILL.md discovery
  trust.py         trusted provenance resolution (roots + user trust file)
  frontmatter.py   dependency-free YAML-subset frontmatter parser
  codex_adapter.py Codex transcript JSONL -> turn evidence
  codex_hook.py    Codex Stop hook + detached worker + optional codex judge
  cli.py           CLI surface
plugins/skill-outcome/  Codex plugin (manifest, hooks, vendored package)
.agents/plugins/marketplace.json  local Codex marketplace descriptor
scripts/sync_plugin.py  sync src/skill_outcome into the plugin bundle
docs/              probe findings
examples/          sample skills + end-to-end demo
tests/             stdlib unittest suite (+ sanitized Codex fixtures)
```

## MVP scope vs. the original PR

Included: the full attribution model, citation rejection, opt-in trust boundary, verifier execution/budget, bounded sidecar and `needs_review` curator reporting, and CLI surface.

Deliberately left out: hermes-agent runtime hooks (`run_agent.py`, `turn_finalizer.py`, trajectory persistence), aux-model provider/config plumbing, web/desktop UI arrays, and the real auxiliary LLM call. The `evaluator` callback is the seam for the last one.

## License

MIT
