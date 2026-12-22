from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.cli import main


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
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

    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--root", str(self.root), *args])
        return code, out.getvalue(), err.getvalue()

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

    def test_ineligible_enable_is_rejected(self) -> None:
        code, _, err = self.run_cli("verify", "demo", "--provenance", "hub_installed")
        self.assertEqual(code, 1)
        self.assertIn("not eligible", err)
        code, _, _ = self.run_cli("verify", "demo", "--provenance", "hub_installed", "--disable")
        self.assertEqual(code, 0)

    def test_bundled_requires_prune_builtins_flag(self) -> None:
        code, _, err = self.run_cli("verify", "demo", "--provenance", "bundled")
        self.assertEqual(code, 1)
        self.assertIn("not eligible", err)
        code, out, _ = self.run_cli(
            "verify", "demo", "--provenance", "bundled", "--prune-builtins"
        )
        self.assertEqual(code, 0)
        self.assertIn("verifier enabled", out)

    def test_unknown_skill(self) -> None:
        code, _, err = self.run_cli("verify", "missing")
        self.assertEqual(code, 2)
        self.assertIn("unknown skill", err)


if __name__ == "__main__":
    unittest.main()
