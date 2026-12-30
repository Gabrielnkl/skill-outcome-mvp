"""Opt-in mechanical per-skill verifiers.

Declaring a verifier in SKILL.md is not consent: only the user opts in, and only
eligible provenance classes may be opted in. Disabling is always allowed.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .models import Provenance, Skill, VerifyResult, VerifyStatus
from .sidecar import SkillSidecarStore

DEFAULT_VERIFY_BUDGET_SECONDS = 60.0

ALWAYS_ELIGIBLE = {Provenance.AGENT_CREATED, Provenance.CURATOR_MANAGED}
NEVER_ELIGIBLE = {
    Provenance.HUB_INSTALLED,
    Provenance.EXTERNAL,
    Provenance.PROTECTED,
    Provenance.UNMANAGED,
}


def is_verify_optin_eligible(skill: Skill, *, prune_builtins: bool = False) -> bool:
    """Eligibility matrix from the PR: agent/curator always; bundled only when
    curator.prune_builtins is enabled; hub/external/protected/unmanaged never."""
    if skill.provenance in ALWAYS_ELIGIBLE:
        return True
    if skill.provenance == Provenance.BUNDLED:
        return bool(prune_builtins)
    return False


class VerifyOptInError(PermissionError):
    """Raised when trying to enable verification for an ineligible skill."""


def set_verify_optin(
    store: SkillSidecarStore,
    skill: Skill,
    enabled: bool,
    *,
    prune_builtins: bool = False,
) -> None:
    """Enable requires eligibility; disabling is always allowed (revocable consent)."""
    if enabled and not is_verify_optin_eligible(skill, prune_builtins=prune_builtins):
        raise VerifyOptInError(
            f"skill {skill.name!r} ({skill.provenance.value}) is not eligible for verifier opt-in"
        )
    store.set_verify_optin(skill.name, enabled)


@dataclass
class TurnVerifyBudget:
    total_seconds: float = DEFAULT_VERIFY_BUDGET_SECONDS
    spent_seconds: float = field(default=0.0)

    @property
    def remaining(self) -> float:
        return max(0.0, self.total_seconds - self.spent_seconds)

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0.0

    def consume(self, seconds: float) -> None:
        self.spent_seconds += max(0.0, seconds)


def _subprocess_env(skill: Skill) -> dict[str, str]:
    env = dict(os.environ)
    env["SKILL_NAME"] = skill.name
    env["SKILL_DIR"] = str(Path(skill.path).resolve()) if skill.path else os.getcwd()
    return env


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Kill the verifier and every child it spawned.

    The subprocess is started in its own session/process group, so a shell
    command that backgrounds children cannot outlive the timeout and mutate the
    workspace after we have already returned FAIL.
    """
    if hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _run_shell(command: str, *, cwd: str | None, env: dict[str, str], timeout: float):
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=cwd or None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        try:
            proc.communicate(timeout=1.0)
        except (subprocess.TimeoutExpired, OSError):
            pass
        raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)


def _parse_strict_verdict(stdout: str) -> tuple[bool, str] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("success"), bool):
        return None
    reason = data.get("reason")
    return data["success"], str(reason) if reason is not None else ""


def run_verifier(
    skill: Skill,
    budget: TurnVerifyBudget,
    *,
    cwd: str | None = None,
) -> VerifyResult:
    """Run one skill's verifier within the shared turn budget.

    - No declared verifier -> SKIP.
    - Non-zero / timed-out applicability probe -> SKIP (recorded as nothing).
    - Verifier pass/fail -> PASS/FAIL; malformed output or timeout -> FAIL.
    """
    config = skill.verify
    if config is None:
        return VerifyResult(skill.name, VerifyStatus.SKIP, "no verifier declared")

    if budget.exhausted:
        return VerifyResult(skill.name, VerifyStatus.SKIP, "turn verify budget exhausted")

    work_dir = cwd or (skill.path if skill.path and Path(skill.path).is_dir() else None)
    env = _subprocess_env(skill)
    started = time.monotonic()

    if config.applicability_check:
        probe_timeout = min(config.timeout_seconds, budget.remaining)
        if probe_timeout <= 0:
            return VerifyResult(skill.name, VerifyStatus.SKIP, "turn verify budget exhausted")
        phase_started = time.monotonic()
        try:
            probe = _run_shell(
                config.applicability_check, cwd=work_dir, env=env, timeout=probe_timeout
            )
        except subprocess.TimeoutExpired:
            budget.consume(time.monotonic() - phase_started)
            return VerifyResult(
                skill.name,
                VerifyStatus.SKIP,
                f"applicability check timed out after {probe_timeout:.2f}s",
                int((time.monotonic() - started) * 1000),
            )
        except OSError as exc:
            budget.consume(time.monotonic() - phase_started)
            return VerifyResult(
                skill.name,
                VerifyStatus.SKIP,
                f"applicability check failed to start: {exc}",
                int((time.monotonic() - started) * 1000),
            )
        budget.consume(time.monotonic() - phase_started)
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout or "").strip()
            reason = f"applicability check exited {probe.returncode}"
            if detail:
                reason += f": {detail[:200]}"
            return VerifyResult(
                skill.name, VerifyStatus.SKIP, reason, int((time.monotonic() - started) * 1000)
            )

    remaining = budget.remaining
    if remaining <= 0:
        return VerifyResult(
            skill.name,
            VerifyStatus.SKIP,
            "turn verify budget exhausted",
            int((time.monotonic() - started) * 1000),
        )
    timeout = min(config.timeout_seconds, remaining)
    phase_started = time.monotonic()
    try:
        proc = _run_shell(config.run, cwd=work_dir, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        budget.consume(time.monotonic() - phase_started)
        return VerifyResult(
            skill.name,
            VerifyStatus.FAIL,
            f"verifier timed out after {timeout:.2f}s",
            int((time.monotonic() - started) * 1000),
        )
    except OSError as exc:
        budget.consume(time.monotonic() - phase_started)
        return VerifyResult(
            skill.name,
            VerifyStatus.FAIL,
            f"verifier failed to start: {exc}",
            int((time.monotonic() - started) * 1000),
        )

    budget.consume(time.monotonic() - phase_started)
    elapsed = time.monotonic() - started
    parsed = _parse_strict_verdict(proc.stdout)
    if parsed is None:
        detail = (proc.stderr or proc.stdout or "").strip().replace("\n", " ")
        reason = f"invalid verifier output (exit {proc.returncode})"
        if detail:
            reason += f": {detail[:200]}"
        return VerifyResult(skill.name, VerifyStatus.FAIL, reason, int(elapsed * 1000))

    success, reason = parsed
    if proc.returncode != 0 and success:
        success = False
        reason = f"verifier exited {proc.returncode} despite reporting success" + (
            f": {reason}" if reason else ""
        )
    return VerifyResult(
        skill.name,
        VerifyStatus.PASS if success else VerifyStatus.FAIL,
        reason,
        int(elapsed * 1000),
    )


def run_turn_verifiers(
    store: SkillSidecarStore,
    skills: dict[str, Skill],
    used_skills: tuple[str, ...] | list[str],
    *,
    budget: TurnVerifyBudget | None = None,
    cwd: str | None = None,
) -> tuple[list[VerifyResult], TurnVerifyBudget]:
    """Run opted-in verifiers for the skills this turn actually touched."""
    active_budget = budget or TurnVerifyBudget()
    results: list[VerifyResult] = []
    for name in used_skills:
        skill = skills.get(name)
        if skill is None:
            results.append(VerifyResult(name, VerifyStatus.SKIP, "unknown skill"))
            continue
        if not store.is_verify_opted_in(name):
            results.append(VerifyResult(name, VerifyStatus.SKIP, "verifier not opted in"))
            continue
        if skill.verify is None:
            results.append(VerifyResult(name, VerifyStatus.SKIP, "no verifier declared"))
            continue
        results.append(run_verifier(skill, active_budget, cwd=cwd))
    return results, active_budget
