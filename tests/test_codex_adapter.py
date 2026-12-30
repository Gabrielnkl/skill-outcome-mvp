from __future__ import annotations

import json
import sys
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.codex_adapter import (
    CodexTurn,
    UsedSkill,
    discover_workspace_skills,
    extract_turn,
    load_skills_for_turn,
)
from skill_outcome.models import Provenance

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "codex"
TURN_ID = "11111111-1111-4111-8111-000000000001"


class FixtureExtractionTests(unittest.TestCase):
    def extract(self, name: str):
        return extract_turn(str(FIXTURES / name), cwd="/work/demo")

    def test_injected_skill_and_command_success(self) -> None:
        turn = self.extract("skill-turn.jsonl")
        self.assertEqual(turn.turn_id, TURN_ID)
        self.assertEqual(len(turn.used_skills), 1)
        skill = turn.used_skills[0]
        self.assertEqual(skill.name, "probe-skill")
        self.assertEqual(skill.source, "injected")
        self.assertEqual(skill.path, "/work/demo/.codex/skills/probe-skill/SKILL.md")
        self.assertIn("probe-skill", turn.prompt)
        self.assertIn("Ran the verify script", turn.final_answer)
        self.assertEqual(turn.tool_errors, ())
        self.assertEqual(turn.failed_mutations, ())

    def test_failed_command_and_failed_apply_patch(self) -> None:
        turn = self.extract("failed-tools-turn.jsonl")
        self.assertEqual(len(turn.tool_errors), 1)
        error = turn.tool_errors[0]
        self.assertEqual(error.tool, "shell")
        self.assertIn("exit_code=1", error.message)
        self.assertIn("false", error.message)
        self.assertEqual(len(turn.failed_mutations), 1)
        mutation = turn.failed_mutations[0]
        self.assertEqual(mutation.path, "/work/demo/does-not-exist.txt")
        self.assertIn("apply_patch verification failed", mutation.error)
        self.assertIn("No such file", mutation.error)

    def test_successful_apply_patch_is_not_a_failure(self) -> None:
        turn = self.extract("apply-patch-turn.jsonl")
        self.assertEqual(turn.failed_mutations, ())
        self.assertEqual(turn.tool_errors, ())
        self.assertTrue(turn.successful_actions)
        self.assertTrue(
            any("foo.txt" in action.summary for action in turn.successful_actions)
        )

    def test_rg_skill_md_glob_does_not_count_workspace_directory_as_skill(self) -> None:
        with tempfile.TemporaryDirectory(prefix="skill-outcome-smoke-") as tmp:
            root = Path(tmp)
            path = root / "turn.jsonl"
            turn_id = "turn-rg-glob"
            entries = [
                {"type": "session_meta", "payload": {"cwd": str(root)}},
                {"type": "event_msg", "payload": {"type": "task_started", "turn_id": turn_id}},
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "item_completed",
                        "turn_id": turn_id,
                        "item": {
                            "type": "CommandExecution",
                            "command": ["/usr/bin/bash", "-lc", "rg --files -g 'SKILL.md'"],
                            "cwd": str(root),
                            "status": "completed",
                            "exit_code": 0,
                            "aggregated_output": str(root / "skills" / "demo" / "SKILL.md"),
                        },
                    },
                },
            ]
            path.write_text(
                "\n".join(json.dumps(item) for item in entries) + "\n",
                encoding="utf-8",
            )
            turn = extract_turn(str(path), turn_id=turn_id, cwd=str(root))
            self.assertEqual(turn.used_skill_names, ())

    def test_missing_transcript_is_reported(self) -> None:
        turn = extract_turn("/path/that/does/not/exist/rollout.jsonl")
        self.assertIsNotNone(turn.transcript_error)
        self.assertIn("could not read transcript", turn.transcript_error)

    def test_mcp_failure_is_structured(self) -> None:
        turn = self.extract("mcp-tool-turn.jsonl")
        self.assertEqual(len(turn.tool_errors), 1)
        error = turn.tool_errors[0]
        self.assertEqual(error.tool, "mcp__probe__probe_echo")
        self.assertEqual(error.message, "intentional probe failure")
        self.assertEqual(len(turn.successful_actions), 1)
        action = turn.successful_actions[0]
        self.assertEqual(action.tool, "mcp__probe__probe_echo")
        self.assertIn("echo: hello", action.summary)

    def test_plain_skill_read_detected_but_failed_wrong_path_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill_dir = (
                root
                / ".codex"
                / "plugins"
                / "cache"
                / "skill-outcome-probe"
                / "skill-outcome-probe"
                / "0.0.3"
                / "skills"
                / "probe-plugin-skill"
            )
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                "---\nname: probe-plugin-skill\ndescription: probe\n---\n",
                encoding="utf-8",
            )
            fixture = (FIXTURES / "plugin-skill-read-turn.jsonl").read_text(
                encoding="utf-8"
            )
            fixture = fixture.replace(
                "/home/tester/.codex/plugins/cache/skill-outcome-probe/skill-outcome-probe/0.0.3/skills/probe-plugin-skill/SKILL.md",
                str(skill_dir / "SKILL.md"),
            )
            transcript_path = root / "plugin-read.jsonl"
            transcript_path.write_text(fixture, encoding="utf-8")
            turn = extract_turn(str(transcript_path), cwd=str(root))
        self.assertEqual(len(turn.used_skills), 1)
        skill = turn.used_skills[0]
        self.assertEqual(skill.name, "skill-outcome-probe:probe-plugin-skill")
        self.assertEqual(skill.source, "read")
        self.assertTrue(skill.path.endswith("/skills/probe-plugin-skill/SKILL.md"))
        self.assertEqual(len(turn.tool_errors), 1)
        self.assertIn("exit_code=1", turn.tool_errors[0].message)
        self.assertIn("No such file", turn.tool_errors[0].message)

    def test_injected_plugin_skill_uses_namespaced_name(self) -> None:
        turn = self.extract("plugin-skill-injected-turn.jsonl")
        self.assertEqual(
            [(item.name, item.source) for item in turn.used_skills],
            [("skill-outcome-probe:probe-plugin-skill", "injected")],
        )

    def test_explicit_turn_filtering_in_multi_turn_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout.jsonl"
            lines = [
                {"type": "session_meta", "payload": {"session_id": "s", "cwd": "/work/demo"}},
                {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "turn-a"}},
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "item_completed",
                        "turn_id": "turn-a",
                        "item": {
                            "type": "UserMessage",
                            "content": [{"type": "text", "text": "prompt A"}],
                        },
                    },
                },
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "item_completed",
                        "turn_id": "turn-a",
                        "item": {
                            "type": "CommandExecution",
                            "command": ["/usr/bin/bash", "-lc", "false"],
                            "status": "failed",
                            "exit_code": 1,
                            "aggregated_output": "",
                        },
                    },
                },
                {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "turn-b"}},
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "item_completed",
                        "turn_id": "turn-b",
                        "item": {
                            "type": "UserMessage",
                            "content": [{"type": "text", "text": "prompt B"}],
                        },
                    },
                },
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "item_completed",
                        "turn_id": "turn-b",
                        "item": {
                            "type": "AgentMessage",
                            "phase": "final_answer",
                            "content": [{"type": "Text", "text": "answer B"}],
                        },
                    },
                },
            ]
            path.write_text(
                "\n".join(json.dumps(item) for item in lines) + "\n", encoding="utf-8"
            )
            first = extract_turn(str(path), turn_id="turn-a")
            self.assertEqual(first.prompt, "prompt A")
            self.assertEqual(len(first.tool_errors), 1)
            self.assertEqual(first.final_answer, "")
            second = extract_turn(str(path), turn_id="turn-b")
            self.assertEqual(second.prompt, "prompt B")
            self.assertEqual(second.final_answer, "answer B")
            self.assertEqual(second.tool_errors, ())
            default = extract_turn(str(path))
            self.assertEqual(default.turn_id, "turn-b")
            self.assertEqual(default.prompt, "prompt B")

    def test_last_assistant_message_is_a_fallback(self) -> None:
        turn = extract_turn(
            str(FIXTURES / "failed-tools-turn.jsonl"),
            turn_id=TURN_ID,
            last_assistant_message="fallback answer",
        )
        self.assertTrue(turn.final_answer)  # transcript answer wins when present
        # Simulate a transcript with no final answer to check the hook fallback.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.jsonl"
            path.write_text("", encoding="utf-8")
            fallback = extract_turn(
                str(path), turn_id="t", last_assistant_message="only fallback"
            )
            self.assertEqual(fallback.final_answer, "only fallback")


class SkillLoadingTests(unittest.TestCase):
    def test_load_skill_metadata_from_transcript_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill_dir = root / ".codex" / "skills" / "demo"
            skill_dir.mkdir(parents=True)
            skill_md = skill_dir / "SKILL.md"
            skill_md.write_text(
                "---\n"
                "name: demo\n"
                "description: demo skill\n"
                "metadata:\n"
                "  hermes:\n"
                "    provenance: agent_created\n"
                "    verify:\n"
                "      run: python3 verify.py\n"
                "---\n",
                encoding="utf-8",
            )
            turn = CodexTurn(
                turn_id="t",
                session_id="s",
                transcript_path="",
                cwd=str(root),
                used_skills=(UsedSkill("demo", str(skill_md), "injected"),),
            )
            skills = load_skills_for_turn(turn, str(root))
            self.assertIn("demo", skills)
            # Skill metadata is descriptive only; .codex/skills is unmanaged.
            self.assertEqual(skills["demo"].provenance, Provenance.UNMANAGED)
            self.assertEqual(skills["demo"].declared_provenance, "agent_created")
            self.assertIsNotNone(skills["demo"].verify)
            self.assertEqual(skills["demo"].verify.run, "python3 verify.py")

    def test_missing_skill_file_falls_back_to_unmanaged(self) -> None:
        turn = CodexTurn(
            turn_id="t",
            session_id="s",
            transcript_path="",
            cwd="/work/demo",
            used_skills=(
                UsedSkill(
                    "ghost", "/nonexistent/skills/ghost/SKILL.md", "injected"
                ),
            ),
        )
        skills = load_skills_for_turn(turn, "/work/demo")
        self.assertEqual(skills["ghost"].provenance, Provenance.UNMANAGED)
        self.assertIsNone(skills["ghost"].verify)

    def test_discover_workspace_skills_covers_codex_and_agents_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative, name in (
                (".codex/skills/alpha", "alpha"),
                (".agents/skills/beta", "beta"),
                ("skills/gamma", "gamma"),
            ):
                directory = root / relative
                directory.mkdir(parents=True)
                (directory / "SKILL.md").write_text(
                    f"---\nname: {name}\ndescription: d\n---\n", encoding="utf-8"
                )
            found = discover_workspace_skills(root)
            self.assertEqual(sorted(found), ["alpha", "beta", "gamma"])
            self.assertEqual(found["alpha"].provenance, Provenance.UNMANAGED)
            self.assertEqual(found["beta"].provenance, Provenance.UNMANAGED)
            self.assertEqual(found["gamma"].provenance, Provenance.AGENT_CREATED)

            home = root / "home"
            global_dir = home / ".codex" / "skills" / "global-skill"
            global_dir.mkdir(parents=True)
            (global_dir / "SKILL.md").write_text(
                "---\nname: global-skill\ndescription: g\n---\n", encoding="utf-8"
            )
            plugin_skill = (
                home
                / ".codex"
                / "plugins"
                / "cache"
                / "my-plugin"
                / "my-plugin"
                / "0.1.0"
                / "skills"
                / "helper"
            )
            plugin_skill.mkdir(parents=True)
            (plugin_skill / "SKILL.md").write_text(
                "---\nname: helper\ndescription: p\n---\n", encoding="utf-8"
            )
            env = {
                "HOME": str(home),
                "SKILL_OUTCOME_TRUST_FILE": str(home / "trust.json"),
            }
            with mock.patch.dict(os.environ, env):
                all_found = discover_workspace_skills(root, include_global=True)
            self.assertIn("global-skill", all_found)
            self.assertIn("my-plugin:helper", all_found)
            self.assertEqual(
                all_found["global-skill"].provenance, Provenance.CURATOR_MANAGED
            )
            self.assertEqual(
                all_found["my-plugin:helper"].provenance, Provenance.EXTERNAL
            )


if __name__ == "__main__":
    unittest.main()
