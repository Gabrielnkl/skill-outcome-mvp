from __future__ import annotations

import io
import json
import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.codex_hook import (
    WorkspaceConfig,
    _claim_is_stale,
    _claim_turn,
    _finalize_claim,
    _refresh_claim,
    _release_claim,
    handle_stop,
    load_workspace_config,
    main,
    make_codex_judge,
    pending_path,
    process_payload,
)
from skill_outcome.outcome import JudgeParseError
from skill_outcome.sidecar import SkillSidecarStore


def _concurrent_worker(payload: dict, plugin_data: str, queue) -> None:
    try:
        report = process_payload(
            payload,
            plugin_data=Path(plugin_data),
            claim_stale_seconds=30.0,
        )
        queue.put(report["status"])
    except Exception as exc:  # pragma: no cover - surfaced through queue
        queue.put(f"error: {type(exc).__name__}: {exc}")


def _long_running_worker(payload: dict, plugin_data: str, queue) -> None:
    try:
        report = process_payload(
            payload,
            plugin_data=Path(plugin_data),
            claim_stale_seconds=0.2,
        )
        queue.put(report["status"])
    except Exception as exc:  # pragma: no cover - surfaced through queue
        queue.put(f"error: {type(exc).__name__}: {exc}")


def _crash_before_finalize(payload: dict, plugin_data: str) -> None:
    import skill_outcome.codex_hook as hook

    def die(marker, owner, report):
        os._exit(42)

    hook._finalize_claim = die
    hook.process_payload(
        payload,
        plugin_data=Path(plugin_data),
        claim_stale_seconds=30.0,
    )

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "codex"


def write_transcript(
    path: Path,
    turn_id: str,
    *,
    skill_name: str | None = None,
    skill_path: str | None = None,
    prompt: str = "do the task",
    final_answer: str = "done",
    failed_command: str | None = None,
    successful_command: str | None = None,
) -> None:
    lines: list[dict] = [
        {
            "type": "session_meta",
            "payload": {"session_id": "sess-1", "cwd": str(path.parent)},
        },
        {"type": "event_msg", "payload": {"type": "task_started", "turn_id": turn_id}},
        {
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "turn_id": turn_id,
                "item": {
                    "type": "UserMessage",
                    "content": [{"type": "text", "text": prompt}],
                },
            },
        },
    ]
    if skill_name and skill_path:
        lines.append(
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                f"<skill>\n<name>{skill_name}</name>\n"
                                f"<path>{skill_path}</path>\n---\nname: {skill_name}\n</skill>"
                            ),
                        }
                    ],
                    "internal_chat_message_metadata_passthrough": {
                        "turn_id": turn_id,
                        "content_item_kinds": ["skills.selected_skill_instructions"],
                    },
                },
            }
        )
    if failed_command:
        lines.append(
            {
                "type": "event_msg",
                "payload": {
                    "type": "item_completed",
                    "turn_id": turn_id,
                    "item": {
                        "type": "CommandExecution",
                        "command": ["/usr/bin/bash", "-lc", failed_command],
                        "cwd": "file://" + str(path.parent),
                        "status": "failed",
                        "exit_code": 7,
                        "aggregated_output": "boom output",
                    },
                },
            }
        )
    if successful_command:
        lines.append(
            {
                "type": "event_msg",
                "payload": {
                    "type": "item_completed",
                    "turn_id": turn_id,
                    "item": {
                        "type": "CommandExecution",
                        "command": ["/usr/bin/bash", "-lc", successful_command],
                        "cwd": "file://" + str(path.parent),
                        "status": "completed",
                        "exit_code": 0,
                        "aggregated_output": "",
                    },
                },
            }
        )
    lines.append(
        {
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "turn_id": turn_id,
                "item": {
                    "type": "AgentMessage",
                    "phase": "final_answer",
                    "content": [{"type": "Text", "text": final_answer}],
                },
            },
        }
    )
    path.write_text(
        "\n".join(json.dumps(item) for item in lines) + "\n", encoding="utf-8"
    )


def write_skill(root: Path, name: str = "demo", verify_run: str | None = None) -> Path:
    skill_dir = root / ".codex" / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    verify_block = ""
    if verify_run:
        verify_block = (
            "    verify:\n"
            f"      run: {json.dumps(verify_run)}\n"
            "      timeout_seconds: 5\n"
        )
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        f"name: {name}\n"
        "description: test skill\n"
        "metadata:\n"
        "  hermes:\n"
        "    provenance: agent_created\n"
        + verify_block
        + "---\n",
        encoding="utf-8",
    )
    return skill_dir


class MechanicalVerifierHookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "workspace"
        self.root.mkdir()
        self.plugin_data = Path(self.tmp.name) / "plugin-data"
        self.skill_dir = write_skill(
            self.root,
            verify_run='python3 "$SKILL_DIR/verify.py"',
        )
        (self.skill_dir / "verify.py").write_text(
            "import json, os, pathlib, sys\n"
            "path = pathlib.Path('out.txt')\n"
            "ok = path.is_file() and 'DONE' in path.read_text()\n"
            "assert os.environ.get('SKILL_DIR')\n"
            "print(json.dumps({'success': ok, 'reason': 'marker check'}))\n",
            encoding="utf-8",
        )
        self.store = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        self.store.set_verify_optin(
            "demo", True, identity=str(self.skill_dir.resolve())
        )
        self.skill_md = self.skill_dir / "SKILL.md"

    def payload(self, turn_id: str, transcript: Path) -> dict:
        return {
            "session_id": "sess-1",
            "turn_id": turn_id,
            "transcript_path": str(transcript),
            "cwd": str(self.root),
            "hook_event_name": "Stop",
            "last_assistant_message": "done",
        }

    def test_mechanical_fail_pass_and_duplicate_suppression(self) -> None:
        (self.root / "out.txt").write_text("no marker\n", encoding="utf-8")
        t1 = self.root / "t1.jsonl"
        write_transcript(
            t1,
            "turn-1",
            skill_name="demo",
            skill_path=str(self.skill_md),
        )
        payload1 = self.payload("turn-1", t1)
        report = process_payload(payload1, plugin_data=self.plugin_data)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["used_skills"], ["demo"])
        self.assertEqual(report["outcomes"][0]["outcome"], "fail")
        self.assertEqual(report["outcomes"][0]["source"], "mechanical")
        rec = self.store.get("demo")
        self.assertEqual(rec.use_count, 1)
        self.assertEqual(rec.recent_outcomes, [False])
        self.assertEqual(rec.recent_outcome_reasons, ["marker check"])

        duplicate = process_payload(payload1, plugin_data=self.plugin_data)
        self.assertEqual(duplicate["status"], "duplicate")
        self.assertEqual(self.store.get("demo").use_count, 1)
        self.assertEqual(self.store.get("demo").recent_outcomes, [False])

        (self.root / "out.txt").write_text("DONE\n", encoding="utf-8")
        t2 = self.root / "t2.jsonl"
        write_transcript(
            t2,
            "turn-2",
            skill_name="demo",
            skill_path=str(self.skill_md),
        )
        report2 = process_payload(self.payload("turn-2", t2), plugin_data=self.plugin_data)
        self.assertEqual(report2["outcomes"][0]["outcome"], "pass")
        reloaded = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        self.assertEqual(reloaded.get("demo").use_count, 2)
        self.assertEqual(reloaded.get("demo").recent_outcomes, [False, True])

    def test_no_skills_is_a_noop(self) -> None:
        transcript = self.root / "noskill.jsonl"
        write_transcript(transcript, "turn-none")
        report = process_payload(
            self.payload("turn-none", transcript), plugin_data=self.plugin_data
        )
        self.assertEqual(report["status"], "no_skills")
        rec = self.store.get("demo")
        self.assertEqual(rec.use_count, 0)
        self.assertEqual(rec.recent_outcomes, [])

    def test_unverified_skill_without_judge_records_usage_only(self) -> None:
        workspace = Path(self.tmp.name) / "workspace2"
        workspace.mkdir()
        skill_dir = write_skill(workspace, "plain")
        transcript = workspace / "t.jsonl"
        write_transcript(
            transcript,
            "turn-1",
            skill_name="plain",
            skill_path=str(skill_dir / "SKILL.md"),
        )
        payload = {
            "session_id": "s",
            "turn_id": "turn-1",
            "transcript_path": str(transcript),
            "cwd": str(workspace),
            "hook_event_name": "Stop",
        }
        report = process_payload(payload, plugin_data=self.plugin_data)
        self.assertEqual(report["used_skills"], ["plain"])
        self.assertEqual(report["outcomes"], [])
        store = SkillSidecarStore(workspace / ".skill-outcome" / "sidecar.json")
        self.assertEqual(store.get("plain").use_count, 1)
        self.assertEqual(store.get("plain").recent_outcomes, [])

    def test_judge_receives_tool_error_evidence_and_gates_blame(self) -> None:
        workspace = Path(self.tmp.name) / "workspace3"
        workspace.mkdir()
        skill_dir = write_skill(workspace, "plain")
        transcript = workspace / "t.jsonl"
        write_transcript(
            transcript,
            "turn-1",
            skill_name="plain",
            skill_path=str(skill_dir / "SKILL.md"),
            failed_command="rm -rf /forbidden",
            successful_command="printf DONE > output.txt",
        )
        prompts: list[str] = []

        def evaluator(prompt: str):
            prompts.append(prompt)
            return {
                "task_succeeded": False,
                "confidence": 0.9,
                "failure_points": [{"skill": "plain", "evidence": [1]}],
                "reason": "command failed",
            }

        payload = {
            "session_id": "s",
            "turn_id": "turn-1",
            "transcript_path": str(transcript),
            "cwd": str(workspace),
            "hook_event_name": "Stop",
        }
        report = process_payload(payload, plugin_data=self.plugin_data, evaluator=evaluator)
        self.assertEqual(len(prompts), 1)
        self.assertIn("shell", prompts[0])
        self.assertIn("exit_code=7", prompts[0])
        self.assertIn("boom output", prompts[0])
        self.assertIn("successful_action", prompts[0])
        self.assertIn("printf DONE > output.txt", prompts[0])
        self.assertEqual(report["outcomes"][0]["outcome"], "fail")
        self.assertEqual(report["outcomes"][0]["source"], "judge")
        self.assertTrue(report["judge"])
        self.assertEqual(
            report["judge_verdict"],
            {
                "task_succeeded": False,
                "confidence": 0.9,
                "failure_points": [
                    {"skill": "plain", "evidence": [1], "legacy": False}
                ],
                "reason": "command failed",
            },
        )
        self.assertEqual(report["evidence"][0]["kind"], "tool_error")
        self.assertEqual(report["evidence"][1]["kind"], "successful_action")
        self.assertIn("printf DONE > output.txt", report["evidence"][1]["text"])
        store = SkillSidecarStore(workspace / ".skill-outcome" / "sidecar.json")
        self.assertEqual(store.get("plain").recent_outcomes, [False])

    def test_configured_codex_judge_command_and_recursion_guard_env(self) -> None:
        workspace = Path(self.tmp.name) / "workspace4"
        workspace.mkdir()
        skill_dir = write_skill(workspace, "plain")
        judge_script = (
            "import json, os, sys\n"
            "prompt = sys.stdin.read()\n"
            "assert 'Used skills: plain' in prompt, prompt\n"
            "assert os.environ.get('SKILL_OUTCOME_INTERNAL') == '1'\n"
            "print(json.dumps({'task_succeeded': True, 'confidence': 0.9, "
            "'failure_points': [], 'reason': 'judge ok'}))\n"
        )
        config_dir = workspace / ".skill-outcome"
        config_dir.mkdir(parents=True)
        (config_dir / "config.json").write_text(
            json.dumps(
                {
                    "judge": {
                        "enabled": True,
                        "command": [sys.executable, "-c", judge_script],
                        "timeout_seconds": 10,
                    }
                }
            ),
            encoding="utf-8",
        )
        transcript = workspace / "t.jsonl"
        write_transcript(
            transcript,
            "turn-1",
            skill_name="plain",
            skill_path=str(skill_dir / "SKILL.md"),
        )
        payload = {
            "session_id": "s",
            "turn_id": "turn-1",
            "transcript_path": str(transcript),
            "cwd": str(workspace),
            "hook_event_name": "Stop",
        }
        report = process_payload(payload, plugin_data=self.plugin_data)
        self.assertEqual(report["outcomes"][0]["outcome"], "neutral")
        self.assertEqual(report["outcomes"][0]["reason"], "judge ok")
        self.assertTrue(report["judge"])


class JudgeSubprocessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.plugin_data = Path(self.tmp.name) / "plugin-data"

    def judge(self, code: str, *, timeout: float = 10.0):
        config = WorkspaceConfig(
            judge_enabled=True,
            judge_command=(sys.executable, "-c", code),
            judge_timeout_seconds=timeout,
        )
        return make_codex_judge(self.plugin_data, config)

    def test_valid_verdict_is_parsed_from_stdin(self) -> None:
        code = (
            "import json, sys\n"
            "prompt = sys.stdin.read()\n"
            "assert 'judge prompt' in prompt, prompt\n"
            "print(json.dumps({'task_succeeded': False, 'confidence': 0.9, "
            "'failure_points': [{'skill': 'plain', 'evidence': [1]}], "
            "'reason': 'command failed'}))\n"
        )
        verdict = self.judge(code)("judge prompt")
        self.assertFalse(verdict.task_succeeded)
        self.assertEqual(verdict.confidence, 0.9)
        self.assertEqual(verdict.failure_points[0].skill, "plain")
        self.assertEqual(verdict.failure_points[0].evidence, (1,))
        self.assertEqual(verdict.reason, "command failed")

    def test_low_confidence_success_records_nothing_end_to_end(self) -> None:
        workspace = Path(self.tmp.name) / "workspace"
        workspace.mkdir()
        skill_dir = write_skill(workspace, "plain")
        config_dir = workspace / ".skill-outcome"
        config_dir.mkdir()
        judge_code = (
            "import json\n"
            "print(json.dumps({'task_succeeded': True, 'confidence': 0.4, "
            "'failure_points': [], 'reason': 'not sure'}))\n"
        )
        (config_dir / "config.json").write_text(
            json.dumps(
                {
                    "confidence_threshold": 0.7,
                    "judge": {
                        "enabled": True,
                        "command": [sys.executable, "-c", judge_code],
                        "timeout_seconds": 10,
                    },
                }
            ),
            encoding="utf-8",
        )
        transcript = workspace / "t.jsonl"
        write_transcript(
            transcript,
            "turn-1",
            skill_name="plain",
            skill_path=str(skill_dir / "SKILL.md"),
        )
        report = process_payload(
            {
                "session_id": "s",
                "turn_id": "turn-1",
                "transcript_path": str(transcript),
                "cwd": str(workspace),
                "hook_event_name": "Stop",
            },
            plugin_data=self.plugin_data,
        )
        self.assertEqual(report["outcomes"], [])
        self.assertTrue(report["judge"])
        self.assertTrue(
            any("confidence" in note and "not recorded" in note for note in report["notes"])
        )
        store = SkillSidecarStore(workspace / ".skill-outcome" / "sidecar.json")
        self.assertEqual(store.get("plain").use_count, 1)
        self.assertEqual(store.get("plain").recent_outcomes, [])

    def test_oversized_stdout_keeps_json_and_marks_truncation(self) -> None:
        code = (
            "import json, sys\n"
            "print(json.dumps({'task_succeeded': True, 'confidence': 0.9, "
            "'failure_points': [], 'reason': 'judge ok'}))\n"
            "sys.stdout.write('x' * 200000)\n"
        )
        verdict = self.judge(code)("prompt")
        self.assertTrue(verdict.task_succeeded)
        self.assertEqual(verdict.reason, "judge ok [stdout truncated at 65536 bytes]")
        self.assertLess(len(verdict.reason), 200)

    def test_oversized_stderr_marks_truncation_and_keeps_verdict(self) -> None:
        code = (
            "import json, sys\n"
            "sys.stderr.write('e' * 200000)\n"
            "print(json.dumps({'task_succeeded': True, 'confidence': 0.9, "
            "'failure_points': [], 'reason': 'judge ok'}))\n"
        )
        verdict = self.judge(code)("prompt")
        self.assertTrue(verdict.task_succeeded)
        self.assertEqual(verdict.reason, "judge ok [stderr truncated at 65536 bytes]")

    def test_oversized_stdout_that_cuts_json_is_malformed(self) -> None:
        code = (
            "import sys\n"
            "sys.stdout.write('x' * 200000)\n"
            "print('{\"task_succeeded\": true, \"confidence\": 0.9}')\n"
        )
        with self.assertRaises(JudgeParseError) as ctx:
            self.judge(code)("prompt")
        self.assertIn("no JSON object", str(ctx.exception))
        self.assertIn("stdout truncated at 65536 bytes", str(ctx.exception))

    def test_malformed_output_raises_and_records_nothing(self) -> None:
        with self.assertRaises(JudgeParseError):
            self.judge("print('not json')")("prompt")

        workspace = Path(self.tmp.name) / "malformed"
        workspace.mkdir()
        skill_dir = write_skill(workspace, "plain")
        config_dir = workspace / ".skill-outcome"
        config_dir.mkdir()
        (config_dir / "config.json").write_text(
            json.dumps(
                {
                    "judge": {
                        "enabled": True,
                        "command": [sys.executable, "-c", "print('not json')"],
                        "timeout_seconds": 10,
                    }
                }
            ),
            encoding="utf-8",
        )
        transcript = workspace / "t.jsonl"
        write_transcript(
            transcript,
            "turn-1",
            skill_name="plain",
            skill_path=str(skill_dir / "SKILL.md"),
        )
        report = process_payload(
            {
                "session_id": "s",
                "turn_id": "turn-1",
                "transcript_path": str(transcript),
                "cwd": str(workspace),
                "hook_event_name": "Stop",
            },
            plugin_data=self.plugin_data,
        )
        self.assertEqual(report["outcomes"], [])
        self.assertTrue(any("outcome evaluation failed" in n for n in report["notes"]))
        store = SkillSidecarStore(workspace / ".skill-outcome" / "sidecar.json")
        self.assertEqual(store.get("plain").use_count, 1)
        self.assertEqual(store.get("plain").recent_outcomes, [])

    def test_timeout_kills_judge_process_group_children(self) -> None:
        marker = Path(self.tmp.name) / "late-marker"
        child = (
            f"import time; time.sleep(0.8); "
            f"open({str(marker)!r}, 'w').write('late')"
        )
        parent = (
            "import subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
            "time.sleep(5)\n"
        )
        with self.assertRaises(RuntimeError) as ctx:
            self.judge(parent, timeout=0.3)("prompt")
        self.assertIn("judge timed out after 0.3s", str(ctx.exception))
        time.sleep(1.0)
        self.assertFalse(marker.exists(), "background child survived judge timeout")


class WorkspaceConfigTests(unittest.TestCase):
    def test_defaults_judge_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_workspace_config(tmp, env={})
            self.assertFalse(cfg.judge_enabled)
            self.assertEqual(cfg.confidence_threshold, 0.7)
            self.assertEqual(cfg.run, "auto")

    def test_corrupt_config_and_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp) / ".skill-outcome"
            config_dir.mkdir()
            (config_dir / "config.json").write_text("{broken", encoding="utf-8")
            cfg = load_workspace_config(tmp, env={"SKILL_OUTCOME_JUDGE": "1"})
            self.assertTrue(cfg.judge_enabled)
            self.assertEqual(cfg.judge_command[0], "codex")

    def test_reads_valid_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp) / ".skill-outcome"
            config_dir.mkdir()
            (config_dir / "config.json").write_text(
                json.dumps(
                    {
                        "confidence_threshold": 0.85,
                        "run": "always",
                        "verify_budget_seconds": 12,
                        "claim_stale_seconds": 42,
                        "judge": {
                            "enabled": False,
                            "command": ["my-judge", "--json"],
                            "timeout_seconds": 5,
                        },
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_workspace_config(tmp, env={})
            self.assertEqual(cfg.confidence_threshold, 0.85)
            self.assertEqual(cfg.run, "always")
            self.assertEqual(cfg.verify_budget_seconds, 12.0)
            self.assertEqual(cfg.claim_stale_seconds, 42.0)
            self.assertEqual(cfg.judge_command, ("my-judge", "--json"))
            self.assertEqual(cfg.judge_timeout_seconds, 5.0)

            cfg = load_workspace_config(
                tmp, env={"SKILL_OUTCOME_CLAIM_STALE_SECONDS": "7.5"}
            )
            self.assertEqual(cfg.claim_stale_seconds, 7.5)


class ClaimRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "workspace"
        self.root.mkdir()
        self.plugin_data = Path(self.tmp.name) / "plugin-data"
        skill_dir = write_skill(
            self.root,
            "demo",
            verify_run='python3 "$SKILL_DIR/verify.py"',
        )
        (skill_dir / "verify.py").write_text(
            "import json, pathlib\n"
            "print(json.dumps({'success': True, 'reason': 'ok'}))\n",
            encoding="utf-8",
        )
        self.skill_md = skill_dir / "SKILL.md"
        self.transcript = self.root / "t.jsonl"
        write_transcript(
            self.transcript,
            "turn-crash",
            skill_name="demo",
            skill_path=str(self.skill_md),
        )
        self.payload = {
            "session_id": "sess-1",
            "turn_id": "turn-crash",
            "transcript_path": str(self.transcript),
            "cwd": str(self.root),
            "hook_event_name": "Stop",
        }
        store = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        store.set_verify_optin("demo", True, identity=str(skill_dir.resolve()))

    def test_claim_is_owner_and_start_time_and_only_owner_finalizes(self) -> None:
        marker, owner = _claim_turn(
            self.plugin_data,
            "sess-1",
            "turn-crash",
            stale_after=10.0,
            now=1000.0,
            owner="owner-a",
        )
        self.assertEqual(owner, "owner-a")
        claim = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(claim["status"], "in_progress")
        self.assertEqual(claim["owner"], "owner-a")
        self.assertEqual(claim["started_at"], 1000.0)
        self.assertEqual(claim["claimed_at"], 1000.0)

        self.assertFalse(_finalize_claim(marker, "owner-b", {"status": "ok"}))
        self.assertFalse(_release_claim(marker, "owner-b"))
        still = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(still["status"], "in_progress")
        self.assertEqual(still["owner"], "owner-a")

        self.assertTrue(_finalize_claim(marker, "owner-a", {"status": "ok"}))
        done = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(done["status"], "ok")
        self.assertIn("completed_at", done)
        self.assertFalse(_release_claim(marker, "owner-a"))
        self.assertFalse(_finalize_claim(marker, "owner-a", {"status": "error"}))
        # Completed turns stay idempotent.
        _, owner_again = _claim_turn(
            self.plugin_data, "sess-1", "turn-crash", stale_after=0.0, now=2000.0
        )
        self.assertIsNone(owner_again)

    def test_claim_reclaim_threshold(self) -> None:
        marker, owner = _claim_turn(
            self.plugin_data,
            "sess-1",
            "turn-crash",
            stale_after=10.0,
            now=1000.0,
            owner="old-owner",
        )
        self.assertEqual(owner, "old-owner")
        # Fresh claim is not reclaimable before the threshold.
        _, owner = _claim_turn(
            self.plugin_data,
            "sess-1",
            "turn-crash",
            stale_after=10.0,
            now=1005.0,
        )
        self.assertIsNone(owner)
        # Older than the threshold is reclaimed by a new owner.
        _, owner = _claim_turn(
            self.plugin_data,
            "sess-1",
            "turn-crash",
            stale_after=10.0,
            now=1011.0,
        )
        self.assertIsNotNone(owner)
        self.assertNotEqual(owner, "old-owner")
        claim = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(claim["owner"], owner)
        self.assertEqual(claim["started_at"], 1011.0)

    def test_legacy_in_progress_claim_without_timestamp_is_reclaimed(self) -> None:
        marker, _ = _claim_turn(
            self.plugin_data,
            "sess-1",
            "turn-crash",
            stale_after=10.0,
            now=1000.0,
            owner="legacy",
        )
        marker.write_text(
            json.dumps(
                {
                    "status": "in_progress",
                    "session_id": "sess-1",
                    "turn_id": "turn-crash",
                }
            ),
            encoding="utf-8",
        )
        _, owner = _claim_turn(
            self.plugin_data,
            "sess-1",
            "turn-crash",
            stale_after=10.0,
            now=1001.0,
        )
        self.assertIsNotNone(owner)
        self.assertNotEqual(owner, "legacy")

    def test_crashed_worker_claim_is_reclaimed_and_processed(self) -> None:
        # Simulate a worker that claimed the turn and then died mid-flight.
        _claim_turn(
            self.plugin_data,
            "sess-1",
            "turn-crash",
            stale_after=10.0,
            now=1000.0,
            owner="dead-worker",
        )
        report = process_payload(
            self.payload,
            plugin_data=self.plugin_data,
            claim_stale_seconds=5.0,
        )
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["used_skills"], ["demo"])
        self.assertEqual(report["outcomes"][0]["outcome"], "pass")
        store = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        self.assertEqual(store.get("demo").use_count, 1)
        marker = self.plugin_data / "processed" / "sess-1-turn-crash.json"
        done = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(done["status"], "ok")
        self.assertNotEqual(done.get("owner"), "dead-worker")
        # A duplicate Stop after completion remains idempotent.
        again = process_payload(self.payload, plugin_data=self.plugin_data)
        self.assertEqual(again["status"], "duplicate")
        self.assertEqual(store.get("demo").use_count, 1)

    def test_recovered_turn_does_not_replay_sidecar_writes(self) -> None:
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("fork start method unavailable")
        ctx = multiprocessing.get_context("fork")
        worker = ctx.Process(
            target=_crash_before_finalize,
            args=(self.payload, str(self.plugin_data)),
        )
        worker.start()
        worker.join(timeout=15)
        self.assertEqual(worker.exitcode, 42)

        marker = self.plugin_data / "processed" / "sess-1-turn-crash.json"
        crashed_claim = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(crashed_claim["status"], "in_progress")
        store = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        # The crashed worker already wrote usage and outcome before dying.
        self.assertEqual(store.get("demo").use_count, 1)
        self.assertEqual(store.get("demo").recent_outcomes, [True])
        self.assertEqual(store.get("demo").applied_use_turns, ["turn-crash"])
        self.assertEqual(store.get("demo").applied_outcome_turns, ["turn-crash"])

        time.sleep(0.01)
        report = process_payload(
            self.payload,
            plugin_data=self.plugin_data,
            claim_stale_seconds=0.0,
        )
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["outcomes"][0]["outcome"], "pass")
        reloaded = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        rec = reloaded.get("demo")
        self.assertEqual(rec.use_count, 1)
        self.assertEqual(rec.recent_outcomes, [True])
        done = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(done["status"], "ok")

        # Duplicate Stop after completion still does nothing.
        again = process_payload(self.payload, plugin_data=self.plugin_data)
        self.assertEqual(again["status"], "duplicate")
        self.assertEqual(reloaded.get("demo").use_count, 1)
        self.assertEqual(reloaded.get("demo").recent_outcomes, [True])

    def test_live_worker_claim_blocks_duplicate_worker(self) -> None:
        _, owner = _claim_turn(
            self.plugin_data,
            "sess-1",
            "turn-crash",
            stale_after=60.0,
            owner="live-worker",
        )
        self.assertEqual(owner, "live-worker")
        report = process_payload(
            self.payload,
            plugin_data=self.plugin_data,
            claim_stale_seconds=60.0,
        )
        self.assertEqual(report["status"], "duplicate")
        store = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        self.assertEqual(store.get("demo").use_count, 0)
        marker = self.plugin_data / "processed" / "sess-1-turn-crash.json"
        claim = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(claim["status"], "in_progress")
        self.assertEqual(claim["owner"], "live-worker")

    def test_concurrent_workers_process_one_turn_once(self) -> None:
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("fork start method unavailable")
        slow_skill = write_skill(
            self.root,
            "slow",
            verify_run=(
                "python3 -c \"import json, time; time.sleep(1.0); "
                "print(json.dumps({'success': True, 'reason': 'ok'}))\""
            ),
        )
        transcript = self.root / "slow.jsonl"
        write_transcript(
            transcript,
            "turn-slow",
            skill_name="slow",
            skill_path=str(slow_skill / "SKILL.md"),
        )
        payload = {
            "session_id": "sess-1",
            "turn_id": "turn-slow",
            "transcript_path": str(transcript),
            "cwd": str(self.root),
            "hook_event_name": "Stop",
        }
        store = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        store.set_verify_optin("slow", True, identity=str(slow_skill.resolve()))

        ctx = multiprocessing.get_context("fork")
        queue = ctx.Queue()
        workers = [
            ctx.Process(
                target=_concurrent_worker,
                args=(payload, str(self.plugin_data), queue),
            )
            for _ in range(3)
        ]
        for proc in workers:
            proc.start()
        statuses = [queue.get(timeout=15) for _ in workers]
        for proc in workers:
            proc.join(timeout=15)
            self.assertEqual(proc.exitcode, 0)
        self.assertEqual(sorted(statuses), ["duplicate", "duplicate", "ok"])
        reloaded = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        self.assertEqual(reloaded.get("slow").use_count, 1)
        self.assertEqual(reloaded.get("slow").recent_outcomes, [True])

    def test_live_long_running_worker_is_not_reclaimed_past_stale_threshold(self) -> None:
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("fork start method unavailable")
        slow_skill = write_skill(
            self.root,
            "very-slow",
            verify_run=(
                "python3 -c \"import json, time; time.sleep(1.2); "
                "print(json.dumps({'success': True, 'reason': 'ok'}))\""
            ),
        )
        transcript = self.root / "very-slow.jsonl"
        write_transcript(
            transcript,
            "turn-very-slow",
            skill_name="very-slow",
            skill_path=str(slow_skill / "SKILL.md"),
        )
        payload = {
            "session_id": "sess-1",
            "turn_id": "turn-very-slow",
            "transcript_path": str(transcript),
            "cwd": str(self.root),
            "hook_event_name": "Stop",
        }
        store = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        store.set_verify_optin(
            "very-slow", True, identity=str(slow_skill.resolve())
        )

        ctx = multiprocessing.get_context("fork")
        queue = ctx.Queue()
        worker = ctx.Process(
            target=_long_running_worker,
            args=(payload, str(self.plugin_data), queue),
        )
        worker.start()
        marker = self.plugin_data / "processed" / "sess-1-turn-very-slow.json"
        deadline = time.time() + 5.0
        while time.time() < deadline:
            claim = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else None
            if claim and claim.get("status") == "in_progress":
                break
            time.sleep(0.02)
        else:
            self.fail("worker never wrote its claim")
        # Wait well past the configured stale threshold while the worker is alive.
        time.sleep(0.5)
        claim = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(claim["status"], "in_progress")
        self.assertGreater(claim["heartbeat_at"], claim["claimed_at"])
        self.assertFalse(
            _claim_is_stale(claim, now=time.time(), stale_after=0.2)
        )

        second = process_payload(
            payload,
            plugin_data=self.plugin_data,
            claim_stale_seconds=0.2,
        )
        self.assertEqual(second["status"], "duplicate")
        self.assertEqual(queue.get(timeout=15), "ok")
        worker.join(timeout=15)
        self.assertEqual(worker.exitcode, 0)
        reloaded = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        self.assertEqual(reloaded.get("very-slow").use_count, 1)
        self.assertEqual(reloaded.get("very-slow").recent_outcomes, [True])
        done = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(done["status"], "ok")

    def test_refresh_claim_updates_heartbeat_for_owner_only(self) -> None:
        marker, owner = _claim_turn(
            self.plugin_data,
            "sess-1",
            "turn-crash",
            stale_after=10.0,
            now=1000.0,
            owner="owner-a",
        )
        self.assertTrue(_refresh_claim(marker, "owner-a"))
        refreshed = json.loads(marker.read_text(encoding="utf-8"))
        self.assertGreater(refreshed["heartbeat_at"], 1000.0)
        self.assertEqual(refreshed["owner"], "owner-a")
        self.assertFalse(_refresh_claim(marker, "owner-b"))
        current = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(current["heartbeat_at"], refreshed["heartbeat_at"])


class HookEntrypointTests(unittest.TestCase):
    def test_handle_stop_spools_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_data = Path(tmp)
            payload = {
                "session_id": "sess",
                "turn_id": "turn",
                "hook_event_name": "Stop",
                "cwd": "/work/demo",
            }
            spool = handle_stop(payload, plugin_data, spawn=False)
            self.assertEqual(spool, pending_path(payload, plugin_data))
            self.assertTrue(spool.is_file())
            self.assertEqual(json.loads(spool.read_text(encoding="utf-8")), payload)

    def test_internal_recursion_guard_skips_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_data = Path(tmp)
            payload = {
                "session_id": "sess",
                "turn_id": "turn",
                "hook_event_name": "Stop",
                "cwd": "/work/demo",
            }
            env = {
                "PLUGIN_DATA": str(plugin_data),
                "SKILL_OUTCOME_INTERNAL": "1",
            }
            with mock.patch.dict(os.environ, env, clear=False), mock.patch(
                "sys.stdin", io.StringIO(json.dumps(payload))
            ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = main([])
            self.assertEqual(rc, 0)
            self.assertFalse((plugin_data / "pending").exists())

    def test_interrupt_removes_pending_spool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_data = Path(tmp)
            payload = {
                "session_id": "sess",
                "turn_id": "turn",
                "hook_event_name": "Stop",
                "cwd": "/work/demo",
            }
            spool = handle_stop(payload, plugin_data, spawn=False)
            interrupt = {
                "session_id": "sess",
                "turn_id": "turn",
                "hook_event_name": "Interrupt",
            }
            env = {"PLUGIN_DATA": str(plugin_data)}
            with mock.patch.dict(os.environ, env, clear=False), mock.patch(
                "sys.stdin", io.StringIO(json.dumps(interrupt))
            ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = main([])
            self.assertEqual(rc, 0)
            self.assertFalse(spool.exists())

    def test_process_payload_with_shipped_fixture(self) -> None:
        # The shipped skill-turn fixture points at a path outside the temp
        # workspace; the outcome is still attributed by its skill name.
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "ws"
            workspace.mkdir()
            payload = {
                "session_id": "sess",
                "turn_id": "11111111-1111-4111-8111-000000000001",
                "transcript_path": str(FIXTURES / "skill-turn.jsonl"),
                "cwd": str(workspace),
                "hook_event_name": "Stop",
            }
            report = process_payload(
                payload,
                plugin_data=Path(tmp) / "pd",
                cwd=str(workspace),
            )
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["used_skills"], ["probe-skill"])
            store = SkillSidecarStore(workspace / ".skill-outcome" / "sidecar.json")
            self.assertEqual(store.get("probe-skill").use_count, 1)

    def test_unreadable_transcript_has_distinct_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "ws"
            workspace.mkdir()
            report = process_payload(
                {
                    "session_id": "sess",
                    "turn_id": "missing-transcript",
                    "transcript_path": str(workspace / "missing.jsonl"),
                    "cwd": str(workspace),
                },
                plugin_data=Path(tmp) / "pd",
            )
            self.assertEqual(report["status"], "missing_transcript")
            self.assertIn("could not read transcript", report["transcript_error"])
            self.assertEqual(report["used_skills"], [])


if __name__ == "__main__":
    unittest.main()
