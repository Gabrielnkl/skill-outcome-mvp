from __future__ import annotations

import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.models import SkillState
from skill_outcome.sidecar import (
    APPLIED_TURN_WINDOW,
    OUTCOME_MIN_SAMPLES,
    OUTCOME_WINDOW,
    SkillSidecarStore,
)


def _record_uses(path_str: str, count: int) -> None:
    store = SkillSidecarStore(path_str)
    for _ in range(count):
        store.record_use("a")


class SidecarTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SkillSidecarStore(Path(self.tmp.name) / "sidecar.json")

    def test_failure_rate_none_without_samples(self) -> None:
        self.assertIsNone(self.store.failure_rate("missing"))
        self.store.record_use("a")
        self.assertIsNone(self.store.failure_rate("a"))

    def test_window_is_bounded_and_reasons_stay_aligned(self) -> None:
        for i in range(OUTCOME_WINDOW + 5):
            self.store.record_outcome("a", i % 2 == 0, f"reason-{i}")
        rec = self.store.get("a")
        self.assertEqual(len(rec.recent_outcomes), OUTCOME_WINDOW)
        self.assertEqual(len(rec.recent_outcome_reasons), OUTCOME_WINDOW)
        self.assertEqual(rec.recent_outcome_reasons[0], "reason-5")
        self.assertEqual(rec.recent_outcome_reasons[-1], f"reason-{OUTCOME_WINDOW + 4}")

    def test_needs_review_min_samples_floor(self) -> None:
        for _ in range(OUTCOME_MIN_SAMPLES - 1):
            self.store.record_outcome("a", False, "broken")
        self.assertFalse(self.store.get("a").needs_review)
        self.store.record_outcome("a", False, "broken")
        rec = self.store.get("a")
        self.assertTrue(rec.needs_review)
        self.assertIsNotNone(rec.needs_review_since)

    def test_threshold_is_half_of_window(self) -> None:
        self.store.record_outcome("a", True)
        self.store.record_outcome("a", False)
        self.store.record_outcome("a", True)
        self.store.record_outcome("a", False)
        self.assertEqual(self.store.failure_rate("a"), 0.5)
        self.assertTrue(self.store.get("a").needs_review)

        self.store.record_outcome("a", True)  # 2/5 = 0.4 -> recovery
        self.assertFalse(self.store.get("a").needs_review)
        self.assertIsNone(self.store.get("a").needs_review_since)

    def test_neutrals_slide_window_but_are_never_passes_or_failures(self) -> None:
        for _ in range(4):
            self.store.record_outcome("a", False, "bad")
        self.assertTrue(self.store.get("a").needs_review)

        self.store.record_outcome("a", None, "unverified")
        # 4/5 failures is still >= 50%.
        self.assertTrue(self.store.get("a").needs_review)
        self.assertEqual(self.store.failure_rate("a"), 4 / 5)

        for _ in range(4):
            self.store.record_outcome("a", None, "unverified")
        # 4/9 < 50%: recovery via neutrals, without minting any pass.
        self.assertFalse(self.store.get("a").needs_review)
        self.assertEqual(self.store.failure_rate("a"), 4 / 9)
        self.assertEqual(self.store.recent_unknown_count("a"), 5)

    def test_all_neutral_samples_never_flag(self) -> None:
        for _ in range(6):
            self.store.record_outcome("a", None, "no signal")
        self.assertFalse(self.store.get("a").needs_review)
        self.assertEqual(self.store.failure_rate("a"), 0.0)
        self.assertEqual(self.store.recent_unknown_count("a"), 6)

    def test_archiving_clears_needs_review_and_blocks_reflagging(self) -> None:
        for _ in range(4):
            self.store.record_outcome("a", False, "bad")
        self.assertTrue(self.store.get("a").needs_review)
        self.store.set_state("a", SkillState.ARCHIVED)
        rec = self.store.get("a")
        self.assertFalse(rec.needs_review)
        self.assertIsNone(rec.needs_review_since)
        self.store.record_outcome("a", False, "still bad")
        self.assertFalse(self.store.get("a").needs_review)
        self.assertEqual(self.store.needs_review_skills(), [])

    def test_persistence_roundtrip(self) -> None:
        self.store.record_use("a")
        for _ in range(4):
            self.store.record_outcome("a", False, "broken")
        self.store.set_verify_optin("a", True)
        reloaded = SkillSidecarStore(self.store.path)
        rec = reloaded.get("a")
        self.assertEqual(rec.use_count, 1)
        self.assertTrue(rec.needs_review)
        self.assertTrue(rec.verify_optin)
        self.assertEqual(rec.recent_outcomes, [False] * 4)
        self.assertEqual(rec.recent_outcome_reasons, ["broken"] * 4)

    def test_rejects_non_bool_outcome(self) -> None:
        with self.assertRaises(TypeError):
            self.store.record_outcome("a", "pass")  # type: ignore[arg-type]

    def test_turn_id_deduplicates_use_and_outcome_across_reloads(self) -> None:
        self.assertTrue(self.store.record_use("a", turn_id="turn-1"))
        self.assertFalse(self.store.record_use("a", turn_id="turn-1"))
        self.assertEqual(self.store.get("a").use_count, 1)

        self.store.record_outcome("a", False, "first", turn_id="turn-1")
        self.store.record_outcome("a", True, "replayed", turn_id="turn-1")
        rec = self.store.get("a")
        self.assertEqual(rec.recent_outcomes, [False])
        self.assertEqual(rec.recent_outcome_reasons, ["first"])

        # Replay through a fresh store after reload remains idempotent.
        reloaded = SkillSidecarStore(self.store.path)
        self.assertFalse(reloaded.record_use("a", turn_id="turn-1"))
        reloaded.record_outcome("a", True, "replayed", turn_id="turn-1")
        rec = reloaded.get("a")
        self.assertEqual(rec.use_count, 1)
        self.assertEqual(rec.recent_outcomes, [False])
        self.assertEqual(rec.applied_use_turns, ["turn-1"])
        self.assertEqual(rec.applied_outcome_turns, ["turn-1"])

        # A new turn still records normally and turn keys are per skill.
        self.assertTrue(reloaded.record_use("a", turn_id="turn-2"))
        self.assertTrue(reloaded.record_use("b", turn_id="turn-1"))
        reloaded.record_outcome("a", True, "second", turn_id="turn-2")
        rec = reloaded.get("a")
        self.assertEqual(rec.use_count, 2)
        self.assertEqual(rec.recent_outcomes, [False, True])
        self.assertEqual(reloaded.get("b").use_count, 1)

    def test_applied_turn_keys_are_bounded(self) -> None:
        for i in range(APPLIED_TURN_WINDOW + 5):
            self.store.record_use("a", turn_id=f"turn-{i}")
        rec = self.store.get("a")
        self.assertEqual(len(rec.applied_use_turns), APPLIED_TURN_WINDOW)
        self.assertEqual(rec.applied_use_turns[0], "turn-5")
        self.assertEqual(rec.applied_use_turns[-1], f"turn-{APPLIED_TURN_WINDOW + 4}")
        # Evicted keys are no longer deduplicated.
        self.assertTrue(self.store.record_use("a", turn_id="turn-0"))

    def test_concurrent_processes_do_not_lose_updates(self) -> None:
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("fork start method unavailable")
        ctx = multiprocessing.get_context("fork")
        workers = [
            ctx.Process(target=_record_uses, args=(str(self.store.path), 5))
            for _ in range(4)
        ]
        for proc in workers:
            proc.start()
        for proc in workers:
            proc.join(timeout=10)
            self.assertEqual(proc.exitcode, 0)
        reloaded = SkillSidecarStore(self.store.path)
        self.assertEqual(reloaded.get("a").use_count, 20)

    def test_corrupt_sidecar_is_tolerated(self) -> None:
        path = Path(self.tmp.name) / "corrupt.json"
        path.write_text("{not json", encoding="utf-8")
        store = SkillSidecarStore(path)
        self.assertEqual(store.records(), [])


if __name__ == "__main__":
    unittest.main()
