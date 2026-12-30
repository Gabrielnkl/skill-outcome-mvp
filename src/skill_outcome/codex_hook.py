"""Codex plugin hook entrypoint and detached turn worker.

``Stop`` hooks run synchronously in Codex, so the hook only spools the payload
and spawns a detached worker, returning immediately. The worker extracts turn
evidence from the transcript, records skill usage, runs opted-in mechanical
verifiers first, and optionally invokes a ``codex exec`` judge (off by default).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .codex_adapter import CodexTurn, extract_turn, load_skills_for_turn
from .models import SkillOutcome, TurnOutcomeResult
from .outcome import OutcomeConfig, finalize_turn
from .sidecar import SkillSidecarStore
from .verify import TurnVerifyBudget, _kill_process_group

INTERNAL_ENV = "SKILL_OUTCOME_INTERNAL"
WORKER_ENV = "SKILL_OUTCOME_WORKER"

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
    return WorkspaceConfig(
        confidence_threshold=_float(data.get("confidence_threshold"), 0.7),
        run=str(run),
        verify_budget_seconds=_float(data.get("verify_budget_seconds"), 60.0),
        judge_enabled=judge_enabled,
        judge_command=command,
        judge_timeout_seconds=_float(judge.get("timeout_seconds"), 120.0, minimum=0.1),
    )


def make_codex_judge(
    plugin_data: Path,
    config: WorkspaceConfig,
) -> Callable[[str], str]:
    """Build an evaluator that asks ``codex exec`` (run in a clean temp dir)."""

    def evaluate(prompt: str) -> str:
        judge_root = Path(plugin_data) / "judge"
        judge_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="run-", dir=judge_root) as tmp:
            env = os.environ.copy()
            env[INTERNAL_ENV] = "1"
            env.pop(WORKER_ENV, None)
            proc = subprocess.Popen(
                list(config.judge_command),
                cwd=tmp,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(
                    prompt, timeout=config.judge_timeout_seconds
                )
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                try:
                    proc.communicate(timeout=1.0)
                except (subprocess.TimeoutExpired, OSError):
                    pass
                raise RuntimeError(
                    f"judge timed out after {config.judge_timeout_seconds:.1f}s"
                )
            if proc.returncode != 0:
                detail = (stderr or stdout or "").strip().replace("\n", " ")
                raise RuntimeError(
                    f"judge exited {proc.returncode}" + (f": {detail[:300]}" if detail else "")
                )
            return stdout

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


def _claim_turn(plugin_data: Path, session_id: str, turn_id: str) -> tuple[Path, bool]:
    name = f"{_safe_name(session_id)}-{_safe_name(turn_id)}"
    marker = Path(plugin_data) / "processed" / f"{name}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return marker, False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"status": "in_progress", "session_id": session_id, "turn_id": turn_id}, handle)
    return marker, True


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
    return {
        "status": "ok",
        "turn_id": turn.turn_id,
        "session_id": turn.session_id,
        "cwd": cwd,
        "used_skills": list(turn.used_skill_names),
        "tool_error_count": len(turn.tool_errors),
        "failed_mutation_count": len(turn.failed_mutations),
        "outcomes": [_outcome_to_dict(item) for item in result.outcomes],
        "verifier_results": [
            {"skill": vr.skill, "status": vr.status.value, "reason": vr.reason}
            for vr in result.verifier_results
        ],
        "judge": result.judge_verdict is not None,
        "notes": list(result.notes),
    }


def process_payload(
    payload: dict[str, Any],
    *,
    plugin_data: Path | None = None,
    cwd: str | None = None,
    evaluator: Callable[[str], Any] | None = None,
    judge_override: bool | None = None,
) -> dict[str, Any]:
    """Process one Stop payload synchronously (worker body; also test seam)."""
    data_dir = Path(plugin_data) if plugin_data is not None else default_plugin_data()
    session_id = str(payload.get("session_id") or "")
    turn_id = str(payload.get("turn_id") or "")
    transcript_path = str(payload.get("transcript_path") or "")
    workspace = cwd or str(payload.get("cwd") or os.getcwd())
    last_message = str(payload.get("last_assistant_message") or "")

    marker, claimed = _claim_turn(data_dir, session_id, turn_id)
    if not claimed:
        return {"status": "duplicate", "turn_id": turn_id, "session_id": session_id}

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
        if not turn.used_skill_names:
            report["status"] = "no_skills"
            _write_json_atomic(marker, report)
            _append_log(data_dir / "turns.jsonl", {**report, "ts": time.time()})
            return report

        store = SkillSidecarStore(Path(workspace) / ".skill-outcome" / "sidecar.json")
        for name in turn.used_skill_names:
            store.record_use(name)
        skills = load_skills_for_turn(turn, workspace)
        config = load_workspace_config(workspace)
        use_judge = config.judge_enabled if judge_override is None else judge_override
        active_evaluator = evaluator
        if active_evaluator is None and use_judge:
            active_evaluator = make_codex_judge(data_dir, config)

        result = finalize_turn(
            store,
            skills,
            turn.used_skill_names,
            tool_errors=list(turn.tool_errors),
            failed_mutations=list(turn.failed_mutations),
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
        _write_json_atomic(marker, report)
        _append_log(data_dir / "turns.jsonl", {**report, "ts": time.time()})
        return report
    except Exception as exc:
        _append_error(data_dir, "process_payload", exc)
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        try:
            _write_json_atomic(marker, report)
        except OSError:
            pass
        return report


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
