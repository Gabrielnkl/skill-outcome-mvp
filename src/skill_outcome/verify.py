"""Opt-in mechanical per-skill verifiers.

Declaring a verifier in SKILL.md is not consent: only the user opts in, and only
eligible provenance classes may be opted in. Disabling is always allowed.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .models import Provenance, Skill, VerifyResult, VerifyStatus
from .sidecar import SkillSidecarStore

DEFAULT_VERIFY_BUDGET_SECONDS = 60.0
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024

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
    store.set_verify_optin(
        skill.name,
        enabled,
        identity=verify_optin_identity(skill) if enabled else None,
    )


def verify_optin_identity(skill: Skill) -> str:
    """Return the canonical path identity bound to explicit verifier consent."""
    return str(Path(skill.path).expanduser().resolve()) if skill.path else ""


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


@dataclass(frozen=True)
class _ShellResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    stdout_truncated: bool
    stderr_truncated: bool
    max_output_bytes: int

    @property
    def truncation_note(self) -> str:
        parts: list[str] = []
        if self.stdout_truncated:
            parts.append(f"stdout truncated at {self.max_output_bytes} bytes")
        if self.stderr_truncated:
            parts.append(f"stderr truncated at {self.max_output_bytes} bytes")
        return f"[{'; '.join(parts)}]" if parts else ""


def _pump_stream(stream, limit: int, sink: dict) -> None:
    """Read a pipe to EOF while retaining at most ``limit`` bytes."""
    chunks: list[bytes] = []
    remaining = limit
    truncated = False
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            if remaining > 0:
                take = chunk[:remaining]
                if take:
                    chunks.append(take)
                    remaining -= len(take)
                if len(take) < len(chunk):
                    truncated = True
            else:
                truncated = True
    except (OSError, ValueError):
        pass
    finally:
        sink["data"] = b"".join(chunks)
        sink["truncated"] = truncated


def _feed_stdin(stream, data: bytes) -> None:
    try:
        stream.write(data)
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _run_process(
    argv: str | list[str],
    *,
    shell: bool,
    cwd: str | None,
    env: dict[str, str] | None,
    timeout: float,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    stdin_data: str | bytes | None = None,
) -> _ShellResult:
    limit = max(1, int(max_output_bytes))
    if stdin_data is None:
        stdin_payload: bytes | None = None
    elif isinstance(stdin_data, bytes):
        stdin_payload = stdin_data
    else:
        stdin_payload = stdin_data.encode("utf-8")
    proc = subprocess.Popen(
        argv,
        shell=shell,
        cwd=cwd or None,
        env=env,
        stdin=subprocess.PIPE if stdin_payload is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    stdout_sink: dict = {"data": b"", "truncated": False}
    stderr_sink: dict = {"data": b"", "truncated": False}
    readers = [
        threading.Thread(
            target=_pump_stream, args=(proc.stdout, limit, stdout_sink), daemon=True
        ),
        threading.Thread(
            target=_pump_stream, args=(proc.stderr, limit, stderr_sink), daemon=True
        ),
    ]
    for reader in readers:
        reader.start()

    writer: threading.Thread | None = None
    if stdin_payload is not None and proc.stdin is not None:
        writer = threading.Thread(
            target=_feed_stdin, args=(proc.stdin, stdin_payload), daemon=True
        )
        writer.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc)
        try:
            proc.wait(timeout=1.0)
        except (subprocess.TimeoutExpired, OSError):
            pass
    finally:
        if writer is not None:
            writer.join(timeout=1.0)
        for reader in readers:
            reader.join(timeout=1.0)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass

    stdout = stdout_sink.get("data", b"").decode("utf-8", errors="replace")
    stderr = stderr_sink.get("data", b"").decode("utf-8", errors="replace")
    return _ShellResult(
        returncode=None if timed_out else proc.returncode,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        stdout_truncated=bool(stdout_sink.get("truncated")),
        stderr_truncated=bool(stderr_sink.get("truncated")),
        max_output_bytes=limit,
    )


def run_bounded_subprocess(
    argv: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    timeout: float,
    stdin_data: str | bytes | None = None,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> _ShellResult:
    """Run an argv subprocess with bounded stdout/stderr and group cleanup."""
    return _run_process(
        list(argv),
        shell=False,
        cwd=cwd,
        env=env,
        timeout=timeout,
        max_output_bytes=max_output_bytes,
        stdin_data=stdin_data,
    )


def _run_shell(
    command: str,
    *,
    cwd: str | None,
    env: dict[str, str],
    timeout: float,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> _ShellResult:
    return _run_process(
        command,
        shell=True,
        cwd=cwd,
        env=env,
        timeout=timeout,
        max_output_bytes=max_output_bytes,
    )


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
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> VerifyResult:
    """Run one skill's verifier within the shared turn budget.

    - No declared verifier -> SKIP.
    - Non-zero / timed-out applicability probe -> SKIP (recorded as nothing).
    - Verifier pass/fail -> PASS/FAIL; malformed output or timeout -> FAIL.
    - Captured stdout/stderr is bounded to ``max_output_bytes`` per stream;
      truncation is noted in the recorded reason.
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
                config.applicability_check,
                cwd=work_dir,
                env=env,
                timeout=probe_timeout,
                max_output_bytes=max_output_bytes,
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
        if probe.timed_out:
            reason = f"applicability check timed out after {probe_timeout:.2f}s"
            if probe.truncation_note:
                reason += f" {probe.truncation_note}"
            return VerifyResult(
                skill.name,
                VerifyStatus.SKIP,
                reason,
                int((time.monotonic() - started) * 1000),
            )
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout or "").strip()
            reason = f"applicability check exited {probe.returncode}"
            if detail:
                reason += f": {detail[:200]}"
            if probe.truncation_note:
                reason += f" {probe.truncation_note}"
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
        proc = _run_shell(
            config.run,
            cwd=work_dir,
            env=env,
            timeout=timeout,
            max_output_bytes=max_output_bytes,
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
    if proc.timed_out:
        reason = f"verifier timed out after {timeout:.2f}s"
        if proc.truncation_note:
            reason += f" {proc.truncation_note}"
        return VerifyResult(
            skill.name,
            VerifyStatus.FAIL,
            reason,
            int(elapsed * 1000),
        )

    parsed = _parse_strict_verdict(proc.stdout)
    if parsed is None:
        detail = (proc.stderr or proc.stdout or "").strip().replace("\n", " ")
        reason = f"invalid verifier output (exit {proc.returncode})"
        if detail:
            reason += f": {detail[:200]}"
        if proc.truncation_note:
            reason += f" {proc.truncation_note}"
        return VerifyResult(skill.name, VerifyStatus.FAIL, reason, int(elapsed * 1000))

    success, reason = parsed
    if proc.returncode != 0 and success:
        success = False
        reason = f"verifier exited {proc.returncode} despite reporting success" + (
            f": {reason}" if reason else ""
        )
    if proc.truncation_note:
        reason = f"{reason} {proc.truncation_note}".strip()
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
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> tuple[list[VerifyResult], TurnVerifyBudget]:
    """Run opted-in verifiers for the skills this turn actually touched."""
    active_budget = budget or TurnVerifyBudget()
    results: list[VerifyResult] = []
    for name in used_skills:
        skill = skills.get(name)
        if skill is None:
            results.append(VerifyResult(name, VerifyStatus.SKIP, "unknown skill"))
            continue
        prune_builtins = skill.provenance == Provenance.BUNDLED
        if not is_verify_optin_eligible(skill, prune_builtins=prune_builtins):
            results.append(
                VerifyResult(name, VerifyStatus.SKIP, "skill provenance is not eligible")
            )
            continue
        if not store.is_verify_opted_in(
            name, identity=verify_optin_identity(skill)
        ):
            results.append(
                VerifyResult(name, VerifyStatus.SKIP, "verifier not opted in for this skill path")
            )
            continue
        if skill.verify is None:
            results.append(VerifyResult(name, VerifyStatus.SKIP, "no verifier declared"))
            continue
        results.append(
            run_verifier(
                skill,
                active_budget,
                cwd=cwd,
                max_output_bytes=max_output_bytes,
            )
        )
    return results, active_budget
