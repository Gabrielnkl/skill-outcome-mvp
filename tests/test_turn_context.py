from __future__ import annotations

import contextvars
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.sidecar import SkillSidecarStore
from skill_outcome.turn_context import (
    arm_turn_skill_accumulator,
    bump_use,
    current_accumulator,
    disarm_turn_skill_accumulator,
    turn_used_skills,
)


class TurnContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SkillSidecarStore(Path(self.tmp.name) / "sidecar.json")

    def test_arm_bump_disarm(self) -> None:
        self.assertIsNone(current_accumulator())
        token = arm_turn_skill_accumulator("turn-1")
        bump_use(self.store, "a")
        bump_use(self.store, "b")
        bump_use(self.store, "a")
        self.assertEqual(turn_used_skills(), ("a", "b"))
        self.assertEqual(self.store.get("a").use_count, 2)
        self.assertEqual(self.store.get("b").use_count, 1)

        disarm_turn_skill_accumulator(token)
        self.assertIsNone(current_accumulator())
        bump_use(self.store, "c")  # out-of-turn: persists usage, no dead set write
        self.assertEqual(turn_used_skills(), ())
        self.assertEqual(self.store.get("c").use_count, 1)

    def test_child_context_cannot_pollute_parent(self) -> None:
        token = arm_turn_skill_accumulator("parent")
        try:
            bump_use(self.store, "parent-skill")
            child_ctx = contextvars.copy_context()
            child_ctx.run(bump_use, self.store, "child-skill")
            # Parent attribution is untouched; child usage still persisted.
            self.assertEqual(turn_used_skills(), ("parent-skill",))
            self.assertEqual(self.store.get("child-skill").use_count, 1)
            bump_use(self.store, "second-parent-skill")
            self.assertEqual(turn_used_skills(), ("parent-skill", "second-parent-skill"))
        finally:
            disarm_turn_skill_accumulator(token)

    def test_nested_arm_restores_previous_accumulator(self) -> None:
        outer = arm_turn_skill_accumulator("outer")
        try:
            bump_use(self.store, "a")
            inner = arm_turn_skill_accumulator("inner")
            bump_use(self.store, "b")
            self.assertEqual(turn_used_skills(), ("b",))
            disarm_turn_skill_accumulator(inner)
            self.assertEqual(current_accumulator().turn_id, "outer")
            self.assertEqual(turn_used_skills(), ("a",))
        finally:
            disarm_turn_skill_accumulator(outer)

    def test_same_skill_twice_counted_once_in_turn_set(self) -> None:
        token = arm_turn_skill_accumulator()
        try:
            bump_use(self.store, "a")
            bump_use(self.store, "a")
            self.assertEqual(turn_used_skills(), ("a",))
            self.assertEqual(self.store.get("a").use_count, 2)
        finally:
            disarm_turn_skill_accumulator(token)


if __name__ == "__main__":
    unittest.main()
