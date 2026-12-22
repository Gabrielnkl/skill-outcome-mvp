# skill-outcome-mvp

A standalone, dependency-free MVP of **end-of-turn outcome telemetry for agent skills**, extracted from [NousResearch/hermes-agent#68248](https://github.com/NousResearch/hermes-agent/pull/68248).

Hermes already knows when the machinery breaks and when the loop ends with text. This answers a third question: **did the work actually hold up?** The answer is attributed only to the skills that ran this turn, flows into a per-skill sidecar, and drives a `needs_review` curator flag.

This repo is a clean-room, self-contained Python implementation of the PR's core ideas. It is **not** wired into hermes-agent; the auxiliary judge is a pluggable callable so you can back it with any model or a mock.

## What's implemented

| Layer | Module | What it does |
|---|---|---|
| **Sidecar telemetry** | `skill_outcome/sidecar.py` | Bounded 20-sample outcome window (`True` pass, `False` fail, `None` neutral), aligned reasons, `failure_rate()`, `needs_review` flag (on at ≥50% failures with ≥4 samples, off on recovery, cleared on archive), atomic JSON persistence. |
| **Per-turn attribution** | `skill_outcome/turn_context.py` | Immutable `ContextVar` accumulator armed at turn start, written through the single `bump_use()` chokepoint, disarmed at turn end. Child contexts/subagents cannot pollute the parent turn. |
| **Opt-in verifiers** | `skill_outcome/verify.py` | `SKILL.md` declares `metadata.hermes.verify` (`run`, `applicability_check`, `timeout_seconds`). Runs strict-JSON verifier subprocesses with a shared turn budget. Non-zero applicability probe → `SKIP` (recorded as nothing). |
| **Trust boundary** | `skill_outcome/verify.py` | Declaring a verifier is not consent. Enabling is gated by `is_verify_optin_eligible()` (agent-created/curator-managed always; bundled only with `prune_builtins`; hub/external/protected/unmanaged never). Disabling is always allowed. |
| **Outcome judge + citation gate** | `skill_outcome/outcome.py` | Balanced JSON extraction, numbered per-turn evidence catalog (verifier verdicts, tool errors, failed file mutations), mechanical validation of every blame citation, down-only attribution, eval failure never breaks the turn. |
| **Curator reporting** | `skill_outcome/curator.py` | `needs_review` list, priority candidates (needs_review first, then failure rate), `no_signal=` and `recent_unknown=` diagnostics. |
| **CLI** | `skill_outcome/cli.py` | `list` (with Verify column), `verify <name> [--disable]`, `curator status`, `record`. |

## Attribution rules

- Mechanical verifier **PASS** → records `True` (even on clean no-eval turns).
- Mechanical verifier **FAIL** → records `False` and is foreclosed: no judge can overturn it, and judge `failure_points` are ignored when a mechanical FAIL is present.
- Unverified skill on a confident judge success → records **NEUTRAL** (`None`), a real window sample that can slide failures out but never claims a pass.
- Judge `failure_points` are citations: `{"skill": "<name>", "evidence": [<catalog ids>]}`.
  - Citation to the exact skill's verifier **FAIL** → hard `False` regardless of confidence.
  - Citation to tool-error / file-mutation evidence, or a legacy bare name → confidence-gated.
  - Fabricated IDs, cited **PASS** results, and another skill's **FAIL** → rejected → **NEUTRAL** with the judge's reason preserved.
- Judge only runs when a verifier failed, an unverified skill ran, or `OutcomeConfig(run="always")`.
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

## Declaring a verifier

```markdown
---
name: pdf-report
description: Generate a PDF report and verify it.
metadata:
  hermes:
    provenance: agent_created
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
  frontmatter.py   dependency-free YAML-subset frontmatter parser
  cli.py           CLI surface
examples/          sample skills + end-to-end demo
tests/             65 stdlib unittest tests
```

## MVP scope vs. the original PR

Included: the full attribution model, citation rejection, opt-in trust boundary, verifier execution/budget, bounded sidecar and `needs_review` curator reporting, and CLI surface.

Deliberately left out: hermes-agent runtime hooks (`run_agent.py`, `turn_finalizer.py`, trajectory persistence), aux-model provider/config plumbing, web/desktop UI arrays, and the real auxiliary LLM call. The `evaluator` callback is the seam for the last one.

## License

MIT
