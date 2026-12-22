from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome import (
    OutcomeConfig,
    SkillSidecarStore,
    SkillState,
    arm_turn_skill_accumulator,
    bump_use,
    curated_report,
    disarm_turn_skill_accumulator,
    discover_skills,
    finalize_turn,
    set_verify_optin,
    turn_used_skills,
)


class EndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        skill_dir = self.root / "skills" / "a"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: a\n"
            "description: demo\n"
            "metadata:\n"
            "  hermes:\n"
            "    provenance: agent_created\n"
            "    verify:\n"
            "      run: python3 verify.py\n"
            "      applicability_check: test -f output.txt\n"
            "      timeout_seconds: 5\n"
            "---\n",
            encoding="utf-8",
        )
        (skill_dir / "verify.py").write_text(
            "import json, pathlib\n"
            "ok = 'DONE' in pathlib.Path('output.txt').read_text()\n"
            "print(json.dumps({'success': ok, 'reason': 'marker check'}))\n",
            encoding="utf-8",
        )
        self.skill_dir = skill_dir
        self.store = SkillSidecarStore(self.root / ".skill-outcome" / "sidecar.json")
        self.skills = discover_skills(self.root / "skills")
        set_verify_optin(self.store, self.skills["a"], enabled=True)

    def _turn(self, evaluator=None) -> None:
        token = arm_turn_skill_accumulator()
        try:
            bump_use(self.store, "a")
            finalize_turn(
                self.store,
                self.skills,
                turn_used_skills(),
                evaluator=evaluator,
                config=OutcomeConfig(),
            )
        finally:
            disarm_turn_skill_accumulator(token)

    def test_failures_flag_review_then_passes_recover_then_archive_clears(self) -> None:
        (self.skill_dir / "output.txt").write_text("report without marker\n", encoding="utf-8")
        judge = lambda _p: {
            "task_succeeded": False,
            "confidence": 0.99,
            "failure_points": [{"skill": "a", "evidence": [1]}],
            "reason": "verifier failed",
        }
        for _ in range(4):
            self._turn(judge)
        rec = self.store.get("a")
        self.assertEqual(rec.recent_outcomes, [False] * 4)
        self.assertTrue(rec.needs_review)
        report = curated_report(self.store)
        self.assertEqual(report.needs_review_count, 1)
        self.assertEqual(report.needs_review[0].skill, "a")
        status = report.format_status()
        self.assertIn("needs review (1): a", status)
        self.assertIn("failure_rate=100%", status)

        (self.skill_dir / "output.txt").write_text("report\nDONE\n", encoding="utf-8")
        for _ in range(5):
            self._turn()
        rec = self.store.get("a")
        self.assertEqual(rec.recent_outcomes[-5:], [True] * 5)
        self.assertEqual(self.store.failure_rate("a"), 4 / 9)
        self.assertFalse(rec.needs_review)
        self.assertEqual(curated_report(self.store).needs_review_count, 0)

        self.store.set_state("a", SkillState.ARCHIVED)
        self.assertFalse(self.store.get("a").needs_review)
        self.assertEqual(curated_report(self.store).total_skills, 0)

    def test_applicability_skip_records_nothing(self) -> None:
        # No output.txt at all -> applicability probe exits non-zero -> SKIP.
        self._turn()
        rec = self.store.get("a")
        self.assertIsNotNone(rec)  # usage recorded
        self.assertEqual(rec.recent_outcomes, [])
        self.assertEqual(rec.use_count, 1)


if __name__ == "__main__":
    unittest.main()
