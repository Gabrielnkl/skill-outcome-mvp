"""Codex plugin hook entrypoint and detached turn worker.

``Stop`` hooks run synchronously in Codex, so the hook only spools the payload
and spawns a detached worker, returning immediately. The worker extracts turn
evidence from the transcript, records skill usage, runs opted-in mechanical
verifiers first, and optionally invokes a ``codex exec`` judge (off by default).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator

try:  # POSIX advisory locking; absent on Windows.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from .codex_adapter import CodexTurn, extract_turn, load_skills_for_turn
from .models import JudgeVerdict, SkillOutcome, TurnOutcomeResult
from .outcome import JudgeParseError, OutcomeConfig, finalize_turn, parse_judge_verdict
from .sidecar import SkillSidecarStore
from .verify import (
    DEFAULT_MAX_OUTPUT_BYTES,
    TurnVerifyBudget,
    run_bounded_subprocess,
)

INTERNAL_ENV = "SKILL_OUTCOME_INTERNAL"
WORKER_ENV = "SKILL_OUTCOME_WORKER"
CLAIM_STALE_ENV = "SKILL_OUTCOME_CLAIM_STALE_SECONDS"
DEFAULT_CLAIM_STALE_SECONDS = 300.0

DEFAULT_JUDGE_COMMAND: tuple[str, ...] = (
    "codex",
    "exec",
    "--skip-git-repo-check",
    "--ephemeral",
    "--sandbox",
    "read-only",
    "--color",
    "never",
    "-",
)


def default_plugin_data() -> Path:
    value = os.environ.get("PLUGIN_DATA")
    if value:
        return Path(value)
    return Path.home() / ".codex" / "skill-outcome-data"


@dataclass(frozen=True)
class WorkspaceConfig:
    confidence_threshold: float = 0.7
    run: str = "auto"
    verify_budget_seconds: float = 60.0
    claim_stale_seconds: float = DEFAULT_CLAIM_STALE_SECONDS
    judge_enabled: bool = False
    judge_command: tuple[str, ...] = DEFAULT_JUDGE_COMMAND
    judge_timeout_seconds: float = 120.0


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def load_workspace_config(cwd: str | Path, *, env: dict[str, str] | None = None) -> WorkspaceConfig:
    """Read ``<cwd>/.skill-outcome/config.json`` (all fields optional)."""
    environ = os.environ if env is None else env
    path = Path(cwd) / ".skill-outcome" / "config.json"
    data = _read_json_object(path)

    def _float(value: Any, default: float, minimum: float = 0.0) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return max(minimum, parsed)

    judge = data.get("judge") if isinstance(data.get("judge"), dict) else {}
    command_raw = judge.get("command")
    command = DEFAULT_JUDGE_COMMAND
    if isinstance(command_raw, list) and command_raw and all(
        isinstance(part, str) for part in command_raw
    ):
        command = tuple(command_raw)
    run = data.get("run", "auto")
    if run not in ("auto", "always"):
        run = "auto"
    judge_enabled = bool(judge.get("enabled", False))
    env_override = environ.get("SKILL_OUTCOME_JUDGE")
    if env_override is not None:
        judge_enabled = env_override.strip().lower() in ("1", "true", "yes", "on")
    claim_stale = _float(
        data.get("claim_stale_seconds"), DEFAULT_CLAIM_STALE_SECONDS
    )
    stale_override = environ.get(CLAIM_STALE_ENV)
    if stale_override is not None:
        try:
            claim_stale = max(0.0, float(stale_override))
        except ValueError:
            pass
    return WorkspaceConfig(
        confidence_threshold=_float(data.get("confidence_threshold"), 0.7),
        run=str(run),
        verify_budget_seconds=_float(data.get("verify_budget_seconds"), 60.0),
        claim_stale_seconds=claim_stale,
        judge_enabled=judge_enabled,
        judge_command=command,
        judge_timeout_seconds=_float(judge.get("timeout_seconds"), 120.0, minimum=0.1),
    )


def make_codex_judge(
    plugin_data: Path,
    config: WorkspaceConfig,
) -> Callable[[str], JudgeVerdict]:
    """Build an evaluator that asks ``codex exec`` (run in a clean temp dir).

    stdout/stderr are bounded like verifier subprocesses. Truncation is noted in
    the verdict reason (or error note), and timeouts kill the whole process group.
    """

    def evaluate(prompt: str) -> JudgeVerdict:
        judge_root = Path(plugin_data) / "judge"
        judge_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="run-", dir=judge_root) as tmp:
            env = os.environ.copy()
            env[INTERNAL_ENV] = "1"
            env.pop(WORKER_ENV, None)
            result = run_bounded_subprocess(
                list(config.judge_command),
                cwd=tmp,
                env=env,
                timeout=config.judge_timeout_seconds,
                stdin_data=prompt,
                max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
            )
            note = result.truncation_note
            if result.timed_out:
                message = f"judge timed out after {config.judge_timeout_seconds:.1f}s"
                if note:
                    message += f" {note}"
                raise RuntimeError(message)
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip().replace(
                    "\n", " "
                )
                message = f"judge exited {result.returncode}" + (
                    f": {detail[:300]}" if detail else ""
                )
                if note:
                    message += f" {note}"
                raise RuntimeError(message)
            try:
                verdict = parse_judge_verdict(result.stdout)
            except JudgeParseError as exc:
                if note:
                    raise JudgeParseError(f"{exc} {note}") from exc
                raise
            if note:
                verdict = replace(verdict, reason=f"{verdict.reason} {note}".strip())
            return verdict

    return evaluate


def _format_task_summary(turn: CodexTurn, limit: int = 4000) -> str:
    prompt = turn.prompt.strip()
    answer = turn.final_answer.strip()
    if len(prompt) > limit:
        prompt = prompt[:limit] + "…"
    if len(answer) > limit:
        answer = answer[:limit] + "…"
    parts: list[str] = []
    if prompt:
        parts.append(f"User prompt:\n{prompt}")
    if answer:
        parts.append(f"Final answer:\n{answer}")
    return "\n\n".join(parts)


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value or "").strip("._")
    return cleaned[:120] or "unknown"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _append_log(path: Path, record: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
    except OSError:
        pass


def _append_error(plugin_data: Path, context: str, exc: BaseException) -> None:
    _append_log(
        plugin_data / "errors.jsonl",
        {
            "ts": time.time(),
            "context": context,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        },
    )


def pending_path(payload: dict[str, Any], plugin_data: Path) -> Path:
    session = str(payload.get("session_id") or "session")
    turn = str(payload.get("turn_id") or f"turn-{time.time_ns()}")
    return Path(plugin_data) / "pending" / f"{_safe_name(session)}-{_safe_name(turn)}.json"


def _spawn_worker(spool_path: Path, plugin_data: Path) -> None:
    env = os.environ.copy()
    env[WORKER_ENV] = "1"
    env.pop(INTERNAL_ENV, None)
    argv0 = sys.argv[0] if sys.argv else ""
    script: Path | None = None
    if argv0.endswith(".py") and Path(argv0).is_file():
        candidate = Path(argv0).resolve()
        # ``python -m skill_outcome.codex_hook`` sets argv[0] to this module
        # file, which cannot be executed directly (relative imports fail).
        if candidate != Path(__file__).resolve():
            script = candidate
    if script is not None:
        cmd = [sys.executable, str(script), "--worker", str(spool_path)]
    else:
        cmd = [sys.executable, "-m", "skill_outcome.codex_hook", "--worker", str(spool_path)]
        package_root = str(Path(__file__).resolve().parents[1])
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = package_root + (os.pathsep + existing if existing else "")
    subprocess.Popen(
        cmd,
        cwd=str(Path(plugin_data)),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )


def handle_stop(
    payload: dict[str, Any],
    plugin_data: Path,
    *,
    spawn: bool = True,
) -> Path:
    """Spool the Stop payload and launch the detached worker."""
    plugin_data = Path(plugin_data)
    spool_path = pending_path(payload, plugin_data)
    _write_json_atomic(spool_path, payload)
    if spawn:
        plugin_data.mkdir(parents=True, exist_ok=True)
        _spawn_worker(spool_path, plugin_data)
    return spool_path


def _read_json_file(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _new_owner_id() -> str:
    return f"{os.getpid()}-{uuid.uuid4().hex}"


@contextlib.contextmanager
def _claim_file_lock(marker: Path) -> Iterator[None]:
    lock_path = marker.with_name(marker.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path, "a+", encoding="utf-8")
    try:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def _claim_is_stale(claim: dict[str, Any], *, now: float, stale_after: float) -> bool:
    timestamps: list[float] = []
    for key in ("heartbeat_at", "claimed_at", "started_at"):
        raw = claim.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            timestamps.append(float(raw))
        elif isinstance(raw, str):
            try:
                timestamps.append(float(raw))
            except ValueError:
                continue
    if not timestamps:
        # Legacy/corrupt in-progress claims without a usable timestamp are stale.
        return True
    return (now - max(timestamps)) > stale_after


class _ClaimLostError(RuntimeError):
    """Raised when a worker no longer owns its turn claim before a write."""


def _claim_marker_path(plugin_data: Path, session_id: str, turn_id: str) -> Path:
    name = f"{_safe_name(session_id)}-{_safe_name(turn_id)}"
    return Path(plugin_data) / "processed" / f"{name}.json"


@contextlib.contextmanager
def _claim_liveness(marker: Path) -> Iterator[bool]:
    """Hold an OS lock for the lifetime of a live worker.

    The lock is released automatically if the worker crashes, so a live worker
    cannot be reclaimed even when processing outlives ``claim_stale_seconds``.
    Non-POSIX platforms fall back to heartbeat/ownership checks only.
    """
    marker = Path(marker)
    if fcntl is None:  # pragma: no cover - non-POSIX fallback
        yield True
        return
    alive_path = marker.with_name(marker.name + ".alive")
    alive_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(alive_path, "a+", encoding="utf-8")
    acquired = False
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def _claim_turn(
    plugin_data: Path,
    session_id: str,
    turn_id: str,
    *,
    stale_after: float = DEFAULT_CLAIM_STALE_SECONDS,
    now: float | None = None,
    owner: str | None = None,
) -> tuple[Path, str | None]:
    """Acquire or reclaim a turn claim.

    Returns ``(marker_path, owner_id)`` on success, or ``(marker_path, None)``
    when another live worker owns the turn or the turn already completed.
    """
    marker = _claim_marker_path(plugin_data, session_id, turn_id)
    marker.parent.mkdir(parents=True, exist_ok=True)
    timestamp = time.time() if now is None else float(now)
    owner_id = owner or _new_owner_id()
    with _claim_file_lock(marker):
        existing = _read_json_file(marker)
        if existing is not None:
            if existing.get("status") != "in_progress":
                return marker, None
            if not _claim_is_stale(existing, now=timestamp, stale_after=stale_after):
                return marker, None
        claim = {
            "status": "in_progress",
            "owner": owner_id,
            "claimed_at": timestamp,
            "started_at": timestamp,
            "heartbeat_at": timestamp,
            "session_id": session_id,
            "turn_id": turn_id,
        }
        _write_json_atomic(marker, claim)
    return marker, owner_id


def _claim_is_owned(marker: Path, owner: str) -> bool:
    marker = Path(marker)
    with _claim_file_lock(marker):
        existing = _read_json_file(marker)
        return (
            isinstance(existing, dict)
            and existing.get("status") == "in_progress"
            and existing.get("owner") == owner
        )


def _refresh_claim(marker: Path, owner: str) -> bool:
    """Refresh the heartbeat while ``owner`` still holds an in-progress claim."""
    marker = Path(marker)
    with _claim_file_lock(marker):
        existing = _read_json_file(marker)
        if not isinstance(existing, dict):
            return False
        if existing.get("status") != "in_progress" or existing.get("owner") != owner:
            return False
        updated = dict(existing)
        updated["heartbeat_at"] = time.time()
        _write_json_atomic(marker, updated)
        return True


class _ClaimHeartbeat:
    """Background heartbeat keeping a live worker's claim fresh."""

    def __init__(self, marker: Path, owner: str, stale_after: float) -> None:
        self.marker = Path(marker)
        self.owner = owner
        self._stop = threading.Event()
        interval = max(0.01, min(max(stale_after / 3.0, 0.01), 5.0))
        self._thread = threading.Thread(
            target=self._run, args=(interval,), daemon=True
        )

    def _run(self, interval: float) -> None:
        while not self._stop.wait(interval):
            try:
                if not _refresh_claim(self.marker, self.owner):
                    return
            except Exception:
                return

    def start(self) -> "_ClaimHeartbeat":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


class _OwnedSidecarStore:
    """Proxy that verifies claim ownership immediately before each side effect.

    It also stamps each write with the turn ID so crash recovery can replay the
    turn without duplicating usage counts or outcome samples.
    """

    def __init__(
        self,
        store: SkillSidecarStore,
        marker: Path,
        owner: str,
        *,
        turn_id: str | None = None,
    ) -> None:
        self._store = store
        self._marker = Path(marker)
        self._owner = owner
        self._turn_id = turn_id

    def _run_owned(self, action: Callable[[], Any]) -> Any:
        with _claim_file_lock(self._marker):
            existing = _read_json_file(self._marker)
            if not (
                isinstance(existing, dict)
                and existing.get("status") == "in_progress"
                and existing.get("owner") == self._owner
            ):
                raise _ClaimLostError("turn claim lost before side effect")
            return action()

    def _with_turn_id(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if self._turn_id is not None:
            kwargs.setdefault("turn_id", self._turn_id)
        return kwargs

    def record_use(self, skill: str, *args: Any, **kwargs: Any) -> bool:
        return self._run_owned(
            lambda: self._store.record_use(
                skill, *args, **self._with_turn_id(kwargs)
            )
        )

    def record_outcome(self, skill: str, *args: Any, **kwargs: Any) -> Any:
        return self._run_owned(
            lambda: self._store.record_outcome(
                skill, *args, **self._with_turn_id(kwargs)
            )
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


def _finalize_claim(
    marker: Path,
    owner: str,
    report: dict[str, Any],
) -> bool:
    """Write a completion report only if ``owner`` still holds the claim."""
    marker = Path(marker)
    with _claim_file_lock(marker):
        existing = _read_json_file(marker)
        if not isinstance(existing, dict):
            return False
        if existing.get("status") != "in_progress":
            return False
        if existing.get("owner") != owner:
            return False
        completed = dict(report)
        completed["completed_at"] = time.time()
        _write_json_atomic(marker, completed)
        return True


def _release_claim(marker: Path, owner: str) -> bool:
    """Remove an in-progress claim only if ``owner`` still holds it."""
    marker = Path(marker)
    with _claim_file_lock(marker):
        existing = _read_json_file(marker)
        if existing is None:
            return False
        if existing.get("status") != "in_progress" or existing.get("owner") != owner:
            return False
        try:
            marker.unlink()
        except OSError:
            return False
        return True


def _outcome_to_dict(outcome: SkillOutcome) -> dict[str, Any]:
    state = "neutral" if outcome.outcome is None else ("pass" if outcome.outcome else "fail")
    return {
        "skill": outcome.skill,
        "outcome": state,
        "source": outcome.source,
        "reason": outcome.reason,
    }


def _result_to_dict(
    turn: CodexTurn,
    result: TurnOutcomeResult,
    *,
    cwd: str,
) -> dict[str, Any]:
    verdict = result.judge_verdict
    return {
        "status": "ok",
        "turn_id": turn.turn_id,
        "session_id": turn.session_id,
        "cwd": cwd,
        "used_skills": list(turn.used_skill_names),
        "tool_error_count": len(turn.tool_errors),
        "failed_mutation_count": len(turn.failed_mutations),
        "evidence": [
            {
                "id": item.id,
                "kind": item.kind.value,
                "subject": item.subject,
                "text": item.text[:500],
                "success": item.success,
            }
            for item in result.evidence[:100]
        ],
        "outcomes": [_outcome_to_dict(item) for item in result.outcomes],
        "verifier_results": [
            {"skill": vr.skill, "status": vr.status.value, "reason": vr.reason}
            for vr in result.verifier_results
        ],
        "judge": verdict is not None,
        "judge_verdict": (
            {
                "task_succeeded": verdict.task_succeeded,
                "confidence": verdict.confidence,
                "failure_points": [
                    {
                        "skill": citation.skill,
                        "evidence": list(citation.evidence),
                        "legacy": citation.legacy,
                    }
                    for citation in verdict.failure_points
                ],
                "reason": verdict.reason[:2000],
            }
            if verdict is not None
            else None
        ),
        "notes": list(result.notes),
    }


def process_payload(
    payload: dict[str, Any],
    *,
    plugin_data: Path | None = None,
    cwd: str | None = None,
    evaluator: Callable[[str], Any] | None = None,
    judge_override: bool | None = None,
    claim_stale_seconds: float | None = None,
) -> dict[str, Any]:
    """Process one Stop payload synchronously (worker body; also test seam)."""
    data_dir = Path(plugin_data) if plugin_data is not None else default_plugin_data()
    session_id = str(payload.get("session_id") or "")
    turn_id = str(payload.get("turn_id") or "")
    transcript_path = str(payload.get("transcript_path") or "")
    workspace = cwd or str(payload.get("cwd") or os.getcwd())
    last_message = str(payload.get("last_assistant_message") or "")
    config = load_workspace_config(workspace)
    stale_after = (
        config.claim_stale_seconds
        if claim_stale_seconds is None
        else max(0.0, float(claim_stale_seconds))
    )

    marker_path = _claim_marker_path(data_dir, session_id, turn_id)
    with _claim_liveness(marker_path) as alive:
        if not alive:
            return {"status": "duplicate", "turn_id": turn_id, "session_id": session_id}
        marker, owner = _claim_turn(
            data_dir,
            session_id,
            turn_id,
            stale_after=stale_after,
        )
        if owner is None:
            return {"status": "duplicate", "turn_id": turn_id, "session_id": session_id}

        heartbeat = _ClaimHeartbeat(marker, owner, stale_after).start()
        report: dict[str, Any] = {
            "status": "ok",
            "turn_id": turn_id,
            "session_id": session_id,
            "cwd": workspace,
        }
        try:
            turn = extract_turn(
                transcript_path,
                turn_id=turn_id or None,
                session_id=session_id,
                cwd=workspace,
                last_assistant_message=last_message,
            )
            report.update(
                {
                    "used_skills": list(turn.used_skill_names),
                    "tool_error_count": len(turn.tool_errors),
                    "failed_mutation_count": len(turn.failed_mutations),
                }
            )
            if turn.transcript_error:
                report["status"] = "missing_transcript"
                report["transcript_error"] = turn.transcript_error
                if not _finalize_claim(marker, owner, report):
                    return {
                        "status": "claim_lost",
                        "turn_id": turn_id,
                        "session_id": session_id,
                    }
                _append_log(data_dir / "turns.jsonl", {**report, "ts": time.time()})
                return report
            if not turn.used_skill_names:
                report["status"] = "no_skills"
                if not _finalize_claim(marker, owner, report):
                    return {
                        "status": "claim_lost",
                        "turn_id": turn_id,
                        "session_id": session_id,
                    }
                _append_log(data_dir / "turns.jsonl", {**report, "ts": time.time()})
                return report

            store = SkillSidecarStore(
                Path(workspace) / ".skill-outcome" / "sidecar.json"
            )
            owned_store = _OwnedSidecarStore(
                store,
                marker,
                owner,
                turn_id=turn.turn_id or turn_id,
            )
            for name in turn.used_skill_names:
                owned_store.record_use(name)
            skills = load_skills_for_turn(turn, workspace)
            use_judge = (
                config.judge_enabled if judge_override is None else judge_override
            )
            active_evaluator = evaluator
            if active_evaluator is None and use_judge:
                active_evaluator = make_codex_judge(data_dir, config)

            result = finalize_turn(
                owned_store,
                skills,
                turn.used_skill_names,
                tool_errors=list(turn.tool_errors),
                failed_mutations=list(turn.failed_mutations),
                successful_actions=list(turn.successful_actions),
                evaluator=active_evaluator,
                config=OutcomeConfig(
                    confidence_threshold=config.confidence_threshold,
                    run=config.run,
                    verify_budget_seconds=config.verify_budget_seconds,
                ),
                task_summary=_format_task_summary(turn),
                budget=TurnVerifyBudget(config.verify_budget_seconds),
                cwd=workspace,
            )
            report = _result_to_dict(turn, result, cwd=workspace)
            if not _finalize_claim(marker, owner, report):
                return {
                    "status": "claim_lost",
                    "turn_id": turn_id,
                    "session_id": session_id,
                }
            _append_log(data_dir / "turns.jsonl", {**report, "ts": time.time()})
            return report
        except _ClaimLostError:
            return {
                "status": "claim_lost",
                "turn_id": turn_id,
                "session_id": session_id,
            }
        except Exception as exc:
            _append_error(data_dir, "process_payload", exc)
            report["status"] = "error"
            report["error"] = f"{type(exc).__name__}: {exc}"
            try:
                if not _finalize_claim(marker, owner, report):
                    report["status"] = "claim_lost"
            except OSError:
                pass
            return report
        finally:
            heartbeat.stop()


def _run_worker(spool_path: Path) -> int:
    try:
        payload = json.loads(spool_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _append_error(default_plugin_data(), "worker_read", exc)
        return 0
    if not isinstance(payload, dict):
        return 0
    try:
        process_payload(payload)
    finally:
        try:
            spool_path.unlink()
        except OSError:
            pass
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="skill-outcome-hook")
    parser.add_argument("--worker", metavar="PAYLOAD_FILE")
    args = parser.parse_args(argv)
    if args.worker:
        return _run_worker(Path(args.worker))

    if os.environ.get(INTERNAL_ENV) == "1":
        return 0

    try:
        raw = sys.stdin.read()
    except OSError:
        raw = ""
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {}
    if not isinstance(payload, dict):
        return 0

    plugin_data = default_plugin_data()
    event = payload.get("hook_event_name")
    if event == "Stop":
        try:
            handle_stop(payload, plugin_data, spawn=True)
        except Exception as exc:
            _append_error(plugin_data, "stop_hook", exc)
        return 0
    if event == "Interrupt":
        try:
            pending_path(payload, plugin_data).unlink()
        except OSError:
            pass
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
