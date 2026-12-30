from __future__ import annotations

import shlex
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.frontmatter import FrontmatterError, parse_yaml_subset, split_frontmatter
from skill_outcome.models import Provenance, Skill, VerifyConfig, VerifyStatus
from skill_outcome.sidecar import SkillSidecarStore
from skill_outcome.skills import parse_skill_markdown
from skill_outcome.verify import (
    TurnVerifyBudget,
    VerifyOptInError,
    is_verify_optin_eligible,
    run_turn_verifiers,
    run_verifier,
    set_verify_optin,
)


def py_cmd(code: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


class FrontmatterTests(unittest.TestCase):
    def test_parse_nested_verify_metadata(self) -> None:
        text = """---
name: pdf-report
description: "Generate a PDF report"
metadata:
  hermes:
    provenance: agent_created
    verify:
      run: python3 verify.py
      applicability_check: test -f out.pdf
      timeout_seconds: 12
---
# Body
"""
        skill = parse_skill_markdown(text, path="/tmp/pdf-report")
        self.assertEqual(skill.name, "pdf-report")
        self.assertEqual(skill.description, "Generate a PDF report")
        # Metadata is descriptive only; provenance requires trusted context.
        self.assertEqual(skill.provenance, Provenance.UNMANAGED)
        self.assertEqual(skill.declared_provenance, "agent_created")
        self.assertIsNotNone(skill.verify)
        self.assertEqual(skill.verify.run, "python3 verify.py")
        self.assertEqual(skill.verify.applicability_check, "test -f out.pdf")
        self.assertEqual(skill.verify.timeout_seconds, 12.0)

    def test_unterminated_frontmatter_raises(self) -> None:
        with self.assertRaises(FrontmatterError):
            split_frontmatter("---\nname: x\n")

    def test_inline_list_and_comments(self) -> None:
        data = parse_yaml_subset("tags: [a, b, c] # comment\nflag: true\nempty: null\n")
        self.assertEqual(data["tags"], ["a", "b", "c"])
        self.assertIs(data["flag"], True)
        self.assertIsNone(data["empty"])


class EligibilityTests(unittest.TestCase):
    def test_matrix(self) -> None:
        def skill(prov: Provenance) -> Skill:
            return Skill(name="s", path="", provenance=prov)

        for prov in (Provenance.AGENT_CREATED, Provenance.CURATOR_MANAGED):
            self.assertTrue(is_verify_optin_eligible(skill(prov)))
        for prov in (
            Provenance.HUB_INSTALLED,
            Provenance.EXTERNAL,
            Provenance.PROTECTED,
            Provenance.UNMANAGED,
        ):
            self.assertFalse(is_verify_optin_eligible(skill(prov)))
            self.assertFalse(is_verify_optin_eligible(skill(prov), prune_builtins=True))
        self.assertFalse(is_verify_optin_eligible(skill(Provenance.BUNDLED)))
        self.assertTrue(
            is_verify_optin_eligible(skill(Provenance.BUNDLED), prune_builtins=True)
        )

    def test_enable_gated_disable_always_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillSidecarStore(Path(tmp) / "sidecar.json")
            hub = Skill(name="hub", path="", provenance=Provenance.HUB_INSTALLED)
            with self.assertRaises(VerifyOptInError):
                set_verify_optin(store, hub, True)
            self.assertFalse(store.is_verify_opted_in("hub"))
            # Consent remains revocable even for an ineligible skill.
            set_verify_optin(store, hub, False)
            self.assertFalse(store.is_verify_opted_in("hub"))

            agent = Skill(name="agent", path="", provenance=Provenance.AGENT_CREATED)
            set_verify_optin(store, agent, True)
            self.assertTrue(store.is_verify_opted_in("agent"))
            set_verify_optin(store, agent, False)
            self.assertFalse(store.is_verify_opted_in("agent"))

            bundled = Skill(name="builtin", path="", provenance=Provenance.BUNDLED)
            with self.assertRaises(VerifyOptInError):
                set_verify_optin(store, bundled, True)
            set_verify_optin(store, bundled, True, prune_builtins=True)
            self.assertTrue(store.is_verify_opted_in("builtin"))


class VerifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def make_skill(self, run: str, **kwargs) -> Skill:
        return Skill(
            name=kwargs.pop("name", "s"),
            path=str(self.dir),
            provenance=Provenance.AGENT_CREATED,
            verify=VerifyConfig(run=run, **kwargs),
        )

    def test_pass_and_fail_strict_json(self) -> None:
        ok = self.make_skill(py_cmd("import json;print(json.dumps({'success': True, 'reason': 'ok'}))"))
        res = run_verifier(ok, TurnVerifyBudget(5))
        self.assertEqual(res.status, VerifyStatus.PASS)
        self.assertEqual(res.reason, "ok")

        bad = self.make_skill(py_cmd("import json;print(json.dumps({'success': False, 'reason': 'nope'}))"))
        res = run_verifier(bad, TurnVerifyBudget(5))
        self.assertEqual(res.status, VerifyStatus.FAIL)
        self.assertEqual(res.reason, "nope")

    def test_nonzero_exit_with_success_json_is_fail(self) -> None:
        skill = self.make_skill(
            py_cmd("import json,sys;print(json.dumps({'success': True}));sys.exit(3)")
        )
        res = run_verifier(skill, TurnVerifyBudget(5))
        self.assertEqual(res.status, VerifyStatus.FAIL)
        self.assertIn("exited 3", res.reason)

    def test_malformed_output_is_fail(self) -> None:
        skill = self.make_skill(py_cmd("print('not json')"))
        res = run_verifier(skill, TurnVerifyBudget(5))
        self.assertEqual(res.status, VerifyStatus.FAIL)
        self.assertIn("invalid verifier output", res.reason)

    def test_applicability_nonzero_is_skip(self) -> None:
        skill = self.make_skill(
            py_cmd("import json;print(json.dumps({'success': True}))"),
            applicability_check="test -f does-not-exist",
        )
        res = run_verifier(skill, TurnVerifyBudget(5))
        self.assertEqual(res.status, VerifyStatus.SKIP)
        self.assertIn("applicability check exited", res.reason)

    def test_applicability_pass_runs_verifier(self) -> None:
        marker = self.dir / "marker"
        marker.write_text("x", encoding="utf-8")
        skill = self.make_skill(
            py_cmd("import json;print(json.dumps({'success': True, 'reason': 'ran'}))"),
            applicability_check=f"test -f {shlex.quote(str(marker))}",
        )
        res = run_verifier(skill, TurnVerifyBudget(5))
        self.assertEqual(res.status, VerifyStatus.PASS)

    def test_timeout_is_fail(self) -> None:
        skill = self.make_skill(py_cmd("import time;time.sleep(5)"), timeout_seconds=0.2)
        res = run_verifier(skill, TurnVerifyBudget(5))
        self.assertEqual(res.status, VerifyStatus.FAIL)
        self.assertIn("timed out", res.reason)

    def test_exhausted_budget_is_skip(self) -> None:
        skill = self.make_skill(py_cmd("import json;print(json.dumps({'success': True}))"))
        res = run_verifier(skill, TurnVerifyBudget(0))
        self.assertEqual(res.status, VerifyStatus.SKIP)
        self.assertIn("budget", res.reason)

    def test_budget_consumed_across_skills(self) -> None:
        skill = self.make_skill(py_cmd("import json;print(json.dumps({'success': True}))"))
        budget = TurnVerifyBudget(5)
        res = run_verifier(skill, budget)
        self.assertEqual(res.status, VerifyStatus.PASS)
        self.assertGreater(budget.spent_seconds, 0)
        self.assertLess(budget.remaining, 5)

    def test_applicability_probe_time_is_not_counted_twice(self) -> None:
        skill = self.make_skill(
            py_cmd("import json;print(json.dumps({'success': True}))"),
            applicability_check=py_cmd("import time;time.sleep(0.3)"),
        )
        budget = TurnVerifyBudget(5)
        res = run_verifier(skill, budget)
        self.assertEqual(res.status, VerifyStatus.PASS)
        self.assertGreaterEqual(budget.spent_seconds, 0.25)
        self.assertLess(budget.spent_seconds, 0.55)

    def test_timeout_kills_process_group_children(self) -> None:
        marker = self.dir / "late-marker"
        command = (
            f"(sleep 0.8; echo late > {shlex.quote(str(marker))}) & sleep 5"
        )
        skill = self.make_skill(command, timeout_seconds=0.3)
        res = run_verifier(skill, TurnVerifyBudget(5))
        self.assertEqual(res.status, VerifyStatus.FAIL)
        self.assertIn("timed out", res.reason)
        time.sleep(1.0)
        self.assertFalse(marker.exists(), "background child survived the timeout")

    def test_excessive_stdout_is_bounded_and_reports_truncation(self) -> None:
        code = (
            "import sys; sys.stdout.write('x' * 200000); "
            "sys.stdout.write('{\"success\": true}')"
        )
        skill = self.make_skill(py_cmd(code))
        res = run_verifier(skill, TurnVerifyBudget(5), max_output_bytes=1024)
        self.assertEqual(res.status, VerifyStatus.FAIL)
        self.assertIn("invalid verifier output", res.reason)
        self.assertIn("stdout truncated at 1024 bytes", res.reason)
        self.assertLess(len(res.reason), 600)

    def test_excessive_stderr_is_bounded_even_on_pass(self) -> None:
        code = (
            "import json, sys; sys.stderr.write('e' * 200000); "
            "print(json.dumps({'success': True, 'reason': 'checked'}))"
        )
        skill = self.make_skill(py_cmd(code))
        res = run_verifier(skill, TurnVerifyBudget(5), max_output_bytes=1024)
        self.assertEqual(res.status, VerifyStatus.PASS)
        self.assertIn("checked", res.reason)
        self.assertIn("stderr truncated at 1024 bytes", res.reason)
        self.assertLess(len(res.reason), 600)

    def test_excessive_applicability_output_reports_truncation(self) -> None:
        code = "import sys; sys.stderr.write('e' * 200000); sys.exit(3)"
        skill = self.make_skill(
            py_cmd("import json;print(json.dumps({'success': True}))"),
            applicability_check=py_cmd(code),
        )
        res = run_verifier(skill, TurnVerifyBudget(5), max_output_bytes=1024)
        self.assertEqual(res.status, VerifyStatus.SKIP)
        self.assertIn("applicability check exited 3", res.reason)
        self.assertIn("stderr truncated at 1024 bytes", res.reason)
        self.assertLess(len(res.reason), 600)

    def test_run_turn_verifiers_requires_optin_and_skips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillSidecarStore(Path(tmp) / "sidecar.json")
            skill = self.make_skill(py_cmd("import json;print(json.dumps({'success': True}))"), name="a")
            results, budget = run_turn_verifiers(store, {"a": skill}, ["a", "unknown"])
            self.assertEqual(results[0].status, VerifyStatus.SKIP)
            self.assertIn("not opted in", results[0].reason)
            self.assertEqual(results[1].status, VerifyStatus.SKIP)
            self.assertIn("unknown skill", results[1].reason)
            self.assertEqual(budget.spent_seconds, 0)

            store.set_verify_optin("a", True, identity=str(Path(skill.path).resolve()))
            results, _ = run_turn_verifiers(store, {"a": skill}, ["a"])
            self.assertEqual(results[0].status, VerifyStatus.PASS)


if __name__ == "__main__":
    unittest.main()
