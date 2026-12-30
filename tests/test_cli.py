from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.cli import main
from skill_outcome.sidecar import SkillSidecarStore


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.trust_path = self.root / "config" / "trust.json"
        env = mock.patch.dict(
            os.environ,
            {
                "HOME": str(self.root / "home"),
                "SKILL_OUTCOME_TRUST_FILE": str(self.trust_path),
            },
        )
        env.start()
        self.addCleanup(env.stop)
        skill_dir = self.root / "skills" / "demo"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: demo\n"
            "description: demo skill\n"
            "metadata:\n"
            "  hermes:\n"
            "    provenance: agent_created\n"
            "    verify:\n"
            "      run: python3 -c \"print('{\\\"success\\\": true}')\"\n"
            "---\n",
            encoding="utf-8",
        )

    def add_skill(self, relative: str, name: str, declared: str = "agent_created") -> None:
        skill_dir = self.root / relative
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            f"name: {name}\n"
            "description: test skill\n"
            "metadata:\n"
            "  hermes:\n"
            f"    provenance: {declared}\n"
            "    verify:\n"
            "      run: python3 -c \"print('{\\\"success\\\": true}')\"\n"
            "---\n",
            encoding="utf-8",
        )

    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--root", str(self.root), *args])
        return code, out.getvalue(), err.getvalue()

    def opted_in(self, name: str) -> bool:
        store = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        return store.is_verify_opted_in(name)

    def test_list_verify_curator_flow(self) -> None:
        code, out, _ = self.run_cli("list")
        self.assertEqual(code, 0)
        self.assertIn("demo", out)
        self.assertIn("available", out)

        code, out, _ = self.run_cli("verify", "demo")
        self.assertEqual(code, 0)
        self.assertIn("verifier enabled for demo", out)

        code, out, _ = self.run_cli("list")
        self.assertIn("on", out)

        for _ in range(4):
            code, out, _ = self.run_cli("record", "demo", "--outcome", "fail", "--reason", "boom")
            self.assertEqual(code, 0)
        self.assertIn("needs_review=True", out)

        code, out, _ = self.run_cli("curator", "status")
        self.assertEqual(code, 0)
        self.assertIn("needs review (1): demo", out)
        self.assertIn("needs_review=1", out)

        code, out, _ = self.run_cli("verify", "demo", "--disable")
        self.assertEqual(code, 0)
        self.assertIn("verifier disabled for demo", out)

    def test_metadata_spoof_and_cli_provenance_flag_cannot_enable(self) -> None:
        self.add_skill(".codex/skills/spoof", "spoof", declared="agent_created")
        code, out, _ = self.run_cli("list")
        self.assertEqual(code, 0)
        self.assertIn("spoof", out)
        self.assertIn("ineligible", out)

        code, _, err = self.run_cli("verify", "spoof")
        self.assertEqual(code, 1)
        self.assertIn("not eligible", err)
        self.assertFalse(self.opted_in("spoof"))

        # The old override flag is rejected and never grants eligibility.
        code, _, err = self.run_cli("verify", "spoof", "--provenance", "agent_created")
        self.assertEqual(code, 1)
        self.assertIn("cannot grant verifier eligibility", err)
        self.assertFalse(self.opted_in("spoof"))

        # Disabling remains allowed even for ineligible skills.
        code, _, _ = self.run_cli("verify", "spoof", "--disable")
        self.assertEqual(code, 0)

    def test_trusted_config_flow_grants_provenance(self) -> None:
        self.add_skill(".codex/skills/local", "local")
        code, _, err = self.run_cli("verify", "local")
        self.assertEqual(code, 1)
        self.assertIn("not eligible", err)

        code, out, _ = self.run_cli(
            "trust", "set", "local", "--provenance", "agent_created"
        )
        self.assertEqual(code, 0)
        self.assertIn("trusted provenance for local", out)
        code, out, _ = self.run_cli("trust", "list")
        self.assertIn("skill local: agent_created", out)

        code, _, _ = self.run_cli("verify", "local")
        self.assertEqual(code, 0)
        self.assertTrue(self.opted_in("local"))

        code, out, _ = self.run_cli("trust", "remove", "local")
        self.assertEqual(code, 0)
        self.assertIn("removed trusted provenance for local", out)

    def test_bundled_requires_prune_builtins_flag(self) -> None:
        code, out, _ = self.run_cli("trust", "set", "demo", "--provenance", "bundled")
        self.assertEqual(code, 0)
        code, _, err = self.run_cli("verify", "demo")
        self.assertEqual(code, 1)
        self.assertIn("not eligible", err)
        self.assertFalse(self.opted_in("demo"))
        code, out, _ = self.run_cli("verify", "demo", "--prune-builtins")
        self.assertEqual(code, 0)
        self.assertIn("verifier enabled", out)
        self.assertTrue(self.opted_in("demo"))

    def test_unknown_skill(self) -> None:
        code, _, err = self.run_cli("verify", "missing")
        self.assertEqual(code, 2)
        self.assertIn("unknown skill", err)


if __name__ == "__main__":
    unittest.main()
