"""Per-turn skill attribution via an immutable ContextVar accumulator.

Because the accumulator is immutable and only replaced in the *current* context,
a child context (subagent/task) that copies the ContextVar cannot mutate the
parent turn's set. Disarming at turn end makes out-of-turn bump_use calls
(preloads, cron, shared gateway threads) stop writing into a dead set.
"""

from __future__ import annotations

import uuid
from contextvars import ContextVar, Token
from dataclasses import dataclass

from .sidecar import SkillSidecarStore


@dataclass(frozen=True)
class TurnAccumulator:
    turn_id: str
    skills: frozenset[str] = frozenset()

    def with_skill(self, skill: str) -> "TurnAccumulator":
        if skill in self.skills:
            return self
        return TurnAccumulator(turn_id=self.turn_id, skills=self.skills | {skill})


_turn_accumulator: ContextVar[TurnAccumulator | None] = ContextVar(
    "skill_outcome_turn_accumulator", default=None
)


def arm_turn_skill_accumulator(turn_id: str | None = None) -> Token:
    """Start a fresh accumulator for this turn in the current context."""
    return _turn_accumulator.set(TurnAccumulator(turn_id=turn_id or uuid.uuid4().hex))


def disarm_turn_skill_accumulator(token: Token) -> None:
    """Reset the accumulator to its prior value (usually None)."""
    _turn_accumulator.reset(token)


def current_accumulator() -> TurnAccumulator | None:
    return _turn_accumulator.get()


def turn_used_skills() -> tuple[str, ...]:
    acc = _turn_accumulator.get()
    return tuple(sorted(acc.skills)) if acc else ()


def bump_use(store: SkillSidecarStore, skill: str, *, now: str | None = None) -> None:
    """Single chokepoint for skill use: persists usage and attributes to the turn."""
    store.record_use(skill, now=now)
    acc = _turn_accumulator.get()
    if acc is not None:
        _turn_accumulator.set(acc.with_skill(skill))
