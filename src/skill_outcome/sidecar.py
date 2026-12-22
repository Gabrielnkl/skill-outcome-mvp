"""Per-skill sidecar: usage, bounded outcome window, and needs_review flag."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import SkillState

OUTCOME_WINDOW = 20
OUTCOME_MIN_SAMPLES = 4
NEEDS_REVIEW_FAILURE_RATE = 0.5
SIDECAR_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class SidecarRecord:
    skill: str
    state: SkillState = SkillState.ACTIVE
    use_count: int = 0
    last_used_at: str | None = None
    verify_optin: bool = False
    recent_outcomes: list[bool | None] = field(default_factory=list)
    recent_outcome_reasons: list[str] = field(default_factory=list)
    needs_review: bool = False
    needs_review_since: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "use_count": self.use_count,
            "last_used_at": self.last_used_at,
            "verify_optin": self.verify_optin,
            "recent_outcomes": self.recent_outcomes,
            "recent_outcome_reasons": self.recent_outcome_reasons,
            "needs_review": self.needs_review,
            "needs_review_since": self.needs_review_since,
        }

    @classmethod
    def from_dict(cls, skill: str, data: dict[str, Any]) -> "SidecarRecord":
        try:
            state = SkillState(data.get("state", "active"))
        except ValueError:
            state = SkillState.ACTIVE
        outcomes = list(data.get("recent_outcomes") or [])[-OUTCOME_WINDOW:]
        reasons = list(data.get("recent_outcome_reasons") or [])[-OUTCOME_WINDOW:]
        if len(reasons) < len(outcomes):
            reasons = [""] * (len(outcomes) - len(reasons)) + reasons
        elif len(reasons) > len(outcomes):
            reasons = reasons[-len(outcomes) :] if outcomes else []
        return cls(
            skill=skill,
            state=state,
            use_count=int(data.get("use_count") or 0),
            last_used_at=data.get("last_used_at"),
            verify_optin=bool(data.get("verify_optin") or False),
            recent_outcomes=outcomes,
            recent_outcome_reasons=reasons,
            needs_review=bool(data.get("needs_review") or False),
            needs_review_since=data.get("needs_review_since"),
        )


class SkillSidecarStore:
    """JSON-backed sidecar. Thread-safe within one process, atomic on disk."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._records: dict[str, SidecarRecord] = {}
        self._load()

    # ------------------------------------------------------------------ io
    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        records = payload.get("records") if isinstance(payload, dict) else None
        if not isinstance(records, dict):
            return
        for name, data in records.items():
            if isinstance(data, dict):
                self._records[name] = SidecarRecord.from_dict(name, data)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": SIDECAR_VERSION,
            "records": {name: rec.to_dict() for name, rec in sorted(self._records.items())},
        }
        fd, tmp_name = tempfile.mkstemp(prefix=".sidecar-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(tmp_name, self.path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    # -------------------------------------------------------------- access
    def _record(self, skill: str) -> SidecarRecord:
        rec = self._records.get(skill)
        if rec is None:
            rec = SidecarRecord(skill=skill)
            self._records[skill] = rec
        return rec

    def get(self, skill: str) -> SidecarRecord | None:
        with self._lock:
            return self._records.get(skill)

    def records(self) -> list[SidecarRecord]:
        with self._lock:
            return [self._records[name] for name in sorted(self._records)]

    # ------------------------------------------------------------- usage
    def record_use(self, skill: str, *, now: str | None = None) -> None:
        with self._lock:
            rec = self._record(skill)
            rec.use_count += 1
            rec.last_used_at = now or _utc_now()
            self._save()

    def record_outcome(
        self,
        skill: str,
        outcome: bool | None,
        reason: str = "",
        *,
        now: str | None = None,
    ) -> SidecarRecord:
        """Record True (PASS), False (FAIL), or None (NEUTRAL).

        Neutrals are real window samples: they slide old failures out so recovery
        works, but they are never counted as passes or failures.
        """
        if outcome is not None and not isinstance(outcome, bool):
            raise TypeError("outcome must be True, False, or None")
        with self._lock:
            rec = self._record(skill)
            rec.recent_outcomes.append(outcome)
            rec.recent_outcome_reasons.append(reason or "")
            if len(rec.recent_outcomes) > OUTCOME_WINDOW:
                rec.recent_outcomes = rec.recent_outcomes[-OUTCOME_WINDOW:]
                rec.recent_outcome_reasons = rec.recent_outcome_reasons[-OUTCOME_WINDOW:]
            self._recompute_needs_review(rec, now or _utc_now())
            self._save()
            return rec

    def _recompute_needs_review(self, rec: SidecarRecord, now: str) -> None:
        if rec.state == SkillState.ARCHIVED:
            rec.needs_review = False
            rec.needs_review_since = None
            return
        rate = self.failure_rate(rec.skill)
        samples = len(rec.recent_outcomes)
        should_flag = (
            samples >= OUTCOME_MIN_SAMPLES
            and rate is not None
            and rate >= NEEDS_REVIEW_FAILURE_RATE
        )
        if should_flag and not rec.needs_review:
            rec.needs_review = True
            rec.needs_review_since = now
        elif not should_flag:
            rec.needs_review = False
            rec.needs_review_since = None

    def failure_rate(self, skill: str) -> float | None:
        with self._lock:
            rec = self._records.get(skill)
            if rec is None or not rec.recent_outcomes:
                return None
            failures = sum(1 for item in rec.recent_outcomes if item is False)
            return failures / len(rec.recent_outcomes)

    def recent_unknown_count(self, skill: str) -> int:
        with self._lock:
            rec = self._records.get(skill)
            if rec is None:
                return 0
            return sum(1 for item in rec.recent_outcomes if item is None)

    # ------------------------------------------------------------- state
    def set_state(self, skill: str, state: SkillState) -> SidecarRecord:
        with self._lock:
            rec = self._record(skill)
            rec.state = state
            if state == SkillState.ARCHIVED:
                rec.needs_review = False
                rec.needs_review_since = None
            self._save()
            return rec

    def set_verify_optin(self, skill: str, enabled: bool) -> SidecarRecord:
        with self._lock:
            rec = self._record(skill)
            rec.verify_optin = bool(enabled)
            self._save()
            return rec

    def is_verify_opted_in(self, skill: str) -> bool:
        with self._lock:
            rec = self._records.get(skill)
            return bool(rec and rec.verify_optin)

    def needs_review_skills(self) -> list[str]:
        with self._lock:
            return sorted(
                name
                for name, rec in self._records.items()
                if rec.needs_review and rec.state != SkillState.ARCHIVED
            )
