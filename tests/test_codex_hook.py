from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.codex_hook import (
    handle_stop,
    load_workspace_config,
    main,
    pending_path,
    process_payload,
)
from skill_outcome.sidecar import SkillSidecarStore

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
                    "internal_chat_message_metadata_passthrough": {"turn_id": turn_id},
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
        self.store.set_verify_optin("demo", True)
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
        self.assertEqual(report["outcomes"][0]["outcome"], "fail")
        self.assertEqual(report["outcomes"][0]["source"], "judge")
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
            self.assertEqual(cfg.judge_command, ("my-judge", "--json"))
            self.assertEqual(cfg.judge_timeout_seconds, 5.0)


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


if __name__ == "__main__":
    unittest.main()
