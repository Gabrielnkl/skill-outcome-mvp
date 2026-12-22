"""Curator reporting and priority candidates driven by needs_review."""

from __future__ import annotations

from dataclasses import dataclass

from .models import SkillState
from .sidecar import NEEDS_REVIEW_FAILURE_RATE, OUTCOME_MIN_SAMPLES, SkillSidecarStore


@dataclass(frozen=True)
class CuratorEntry:
    skill: str
    state: SkillState
    needs_review: bool
    failure_rate: float | None
    samples: int
    recent_unknown_count: int
    recent_failure_reasons: tuple[str, ...]

    @property
    def no_signal(self) -> bool:
        return self.failure_rate is None or self.samples == 0

    def summary_line(self) -> str:
        rate = "n/a" if self.failure_rate is None else f"{self.failure_rate:.0%}"
        line = (
            f"{self.skill}: state={self.state.value} failure_rate={rate} "
            f"samples={self.samples} no_signal={str(self.no_signal).lower()} "
            f"recent_unknown={self.recent_unknown_count}"
        )
        if self.recent_failure_reasons:
            line += f" last_failure={self.recent_failure_reasons[-1]!r}"
        return line


@dataclass(frozen=True)
class CuratorReport:
    needs_review: tuple[CuratorEntry, ...]
    candidates: tuple[CuratorEntry, ...]
    total_skills: int

    @property
    def needs_review_count(self) -> int:
        return len(self.needs_review)

    def format_status(self) -> str:
        lines = [
            f"curator: {self.total_skills} tracked skill(s), "
            f"needs_review={self.needs_review_count}",
            f"needs review ({self.needs_review_count}): "
            + (", ".join(entry.skill for entry in self.needs_review) or "none"),
        ]
        for entry in self.candidates:
            lines.append("  - " + entry.summary_line())
        return "\n".join(lines)


def curated_report(store: SkillSidecarStore) -> CuratorReport:
    """Build needs_review list plus priority candidates (needs_review first)."""
    entries: list[CuratorEntry] = []
    for rec in store.records():
        if rec.state == SkillState.ARCHIVED:
            continue
        reasons = tuple(
            reason
            for outcome, reason in zip(rec.recent_outcomes, rec.recent_outcome_reasons)
            if outcome is False and reason
        )
        entries.append(
            CuratorEntry(
                skill=rec.skill,
                state=rec.state,
                needs_review=rec.needs_review,
                failure_rate=store.failure_rate(rec.skill),
                samples=len(rec.recent_outcomes),
                recent_unknown_count=sum(1 for item in rec.recent_outcomes if item is None),
                recent_failure_reasons=reasons,
            )
        )

    def sort_key(entry: CuratorEntry):
        return (
            0 if entry.needs_review else 1,
            -(entry.failure_rate if entry.failure_rate is not None else -1.0),
            -entry.samples,
            entry.skill,
        )

    ordered = tuple(sorted(entries, key=sort_key))
    needs = tuple(entry for entry in ordered if entry.needs_review)
    return CuratorReport(
        needs_review=needs,
        candidates=ordered,
        total_skills=len(ordered),
    )


__all__ = [
    "CuratorEntry",
    "CuratorReport",
    "NEEDS_REVIEW_FAILURE_RATE",
    "OUTCOME_MIN_SAMPLES",
    "curated_report",
]
