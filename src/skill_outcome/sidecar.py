"""Per-skill sidecar: usage, bounded outcome window, and needs_review flag."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:  # POSIX advisory locking; absent on Windows.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from .models import SkillState

OUTCOME_WINDOW = 20
OUTCOME_MIN_SAMPLES = 4
NEEDS_REVIEW_FAILURE_RATE = 0.5
APPLIED_TURN_WINDOW = 256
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
    verify_optin_identity: str | None = None
    recent_outcomes: list[bool | None] = field(default_factory=list)
    recent_outcome_reasons: list[str] = field(default_factory=list)
    needs_review: bool = False
    needs_review_since: str | None = None
    applied_use_turns: list[str] = field(default_factory=list)
    applied_outcome_turns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "use_count": self.use_count,
            "last_used_at": self.last_used_at,
            "verify_optin": self.verify_optin,
            "verify_optin_identity": self.verify_optin_identity,
            "recent_outcomes": self.recent_outcomes,
            "recent_outcome_reasons": self.recent_outcome_reasons,
            "needs_review": self.needs_review,
            "needs_review_since": self.needs_review_since,
            "applied_use_turns": self.applied_use_turns,
            "applied_outcome_turns": self.applied_outcome_turns,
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
        raw_use_turns = data.get("applied_use_turns") or []
        raw_outcome_turns = data.get("applied_outcome_turns") or []
        use_turns = (
            [item for item in raw_use_turns if isinstance(item, str)]
            if isinstance(raw_use_turns, list)
            else []
        )[-APPLIED_TURN_WINDOW:]
        outcome_turns = (
            [item for item in raw_outcome_turns if isinstance(item, str)]
            if isinstance(raw_outcome_turns, list)
            else []
        )[-APPLIED_TURN_WINDOW:]
        return cls(
            skill=skill,
            state=state,
            use_count=int(data.get("use_count") or 0),
            last_used_at=data.get("last_used_at"),
            verify_optin=bool(data.get("verify_optin") or False),
            verify_optin_identity=(
                data.get("verify_optin_identity")
                if isinstance(data.get("verify_optin_identity"), str)
                else None
            ),
            recent_outcomes=outcomes,
            recent_outcome_reasons=reasons,
            needs_review=bool(data.get("needs_review") or False),
            needs_review_since=data.get("needs_review_since"),
            applied_use_turns=use_turns,
            applied_outcome_turns=outcome_turns,
        )


class SkillSidecarStore:
    """JSON-backed sidecar. Thread-safe in-process, file-locked across processes.

    Mutations reload the on-disk snapshot under an exclusive advisory lock
    (``<sidecar>.lock``), apply the change, and atomically replace the file.
    Reads take a shared lock and refresh if the file changed on disk, so
    multiple Codex hook workers and the CLI can share one project sidecar.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._lock_path = self.path.parent / f"{self.path.name}.lock"
        self._records: dict[str, SidecarRecord] = {}
        self._signature: tuple[int, int, int] | None = None
        with self._lock, self._file_lock(exclusive=False):
            self._load_locked()

    # ------------------------------------------------------------------ io
    def _disk_signature(self) -> tuple[int, int, int] | None:
        try:
            st = self.path.stat()
        except OSError:
            return None
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    @contextlib.contextmanager
    def _file_lock(self, *, exclusive: bool) -> Iterator[None]:
        if fcntl is None:  # pragma: no cover - non-POSIX fallback
            yield
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(self._lock_path, "a+", encoding="utf-8")
        except OSError:
            # A read-only/unwritable directory should not make reads fail; the
            # subsequent I/O error (if any) is handled by the normal paths.
            yield
            return
        with handle:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(handle.fileno(), mode)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _load_locked(self) -> None:
        records: dict[str, SidecarRecord] = {}
        if self.path.is_file():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            raw_records = payload.get("records") if isinstance(payload, dict) else None
            if isinstance(raw_records, dict):
                for name, data in raw_records.items():
                    if isinstance(data, dict):
                        records[name] = SidecarRecord.from_dict(name, data)
        self._records = records
        self._signature = self._disk_signature()

    def _sync_locked(self) -> None:
        if self._disk_signature() != self._signature:
            self._load_locked()

    def _save_locked(self) -> None:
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
            self._signature = self._disk_signature()
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    # -------------------------------------------------------------- access
    def _record_locked(self, skill: str) -> SidecarRecord:
        rec = self._records.get(skill)
        if rec is None:
            rec = SidecarRecord(skill=skill)
            self._records[skill] = rec
        return rec

    def get(self, skill: str) -> SidecarRecord | None:
        with self._lock, self._file_lock(exclusive=False):
            self._sync_locked()
            return self._records.get(skill)

    def records(self) -> list[SidecarRecord]:
        with self._lock, self._file_lock(exclusive=False):
            self._sync_locked()
            return [self._records[name] for name in sorted(self._records)]

    # ------------------------------------------------------------- usage
    @staticmethod
    def _turn_key(turn_id: str | None) -> str | None:
        if turn_id is None:
            return None
        key = str(turn_id).strip()
        return key or None

    @staticmethod
    def _remember_turn(turns: list[str], key: str) -> None:
        turns.append(key)
        if len(turns) > APPLIED_TURN_WINDOW:
            del turns[:-APPLIED_TURN_WINDOW]

    def record_use(
        self,
        skill: str,
        *,
        now: str | None = None,
        turn_id: str | None = None,
    ) -> bool:
        """Record one skill use, deduplicated per ``turn_id`` when given.

        Returns True when the use was applied and False when a replay of the
        same turn was skipped.
        """
        key = self._turn_key(turn_id)
        with self._lock, self._file_lock(exclusive=True):
            self._sync_locked()
            rec = self._record_locked(skill)
            if key is not None and key in rec.applied_use_turns:
                return False
            if key is not None:
                self._remember_turn(rec.applied_use_turns, key)
            rec.use_count += 1
            rec.last_used_at = now or _utc_now()
            self._save_locked()
            return True

    def record_outcome(
        self,
        skill: str,
        outcome: bool | None,
        reason: str = "",
        *,
        now: str | None = None,
        turn_id: str | None = None,
    ) -> SidecarRecord:
        """Record True (PASS), False (FAIL), or None (NEUTRAL).

        Neutrals are real window samples: they slide old failures out so recovery
        works, but they are never counted as passes or failures. When ``turn_id``
        is given, replays of the same turn return the record without appending a
        duplicate sample.
        """
        if outcome is not None and not isinstance(outcome, bool):
            raise TypeError("outcome must be True, False, or None")
        key = self._turn_key(turn_id)
        with self._lock, self._file_lock(exclusive=True):
            self._sync_locked()
            rec = self._record_locked(skill)
            if key is not None and key in rec.applied_outcome_turns:
                return rec
            if key is not None:
                self._remember_turn(rec.applied_outcome_turns, key)
            rec.recent_outcomes.append(outcome)
            rec.recent_outcome_reasons.append(reason or "")
            if len(rec.recent_outcomes) > OUTCOME_WINDOW:
                rec.recent_outcomes = rec.recent_outcomes[-OUTCOME_WINDOW:]
                rec.recent_outcome_reasons = rec.recent_outcome_reasons[-OUTCOME_WINDOW:]
            self._recompute_needs_review_locked(rec, now or _utc_now())
            self._save_locked()
            return rec

    def _recompute_needs_review_locked(self, rec: SidecarRecord, now: str) -> None:
        if rec.state == SkillState.ARCHIVED:
            rec.needs_review = False
            rec.needs_review_since = None
            return
        rate = self._failure_rate_locked(rec.skill)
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

    def _failure_rate_locked(self, skill: str) -> float | None:
        rec = self._records.get(skill)
        if rec is None or not rec.recent_outcomes:
            return None
        failures = sum(1 for item in rec.recent_outcomes if item is False)
        return failures / len(rec.recent_outcomes)

    def failure_rate(self, skill: str) -> float | None:
        with self._lock, self._file_lock(exclusive=False):
            self._sync_locked()
            return self._failure_rate_locked(skill)

    def recent_unknown_count(self, skill: str) -> int:
        with self._lock, self._file_lock(exclusive=False):
            self._sync_locked()
            rec = self._records.get(skill)
            if rec is None:
                return 0
            return sum(1 for item in rec.recent_outcomes if item is None)

    # ------------------------------------------------------------- state
    def set_state(self, skill: str, state: SkillState) -> SidecarRecord:
        with self._lock, self._file_lock(exclusive=True):
            self._sync_locked()
            rec = self._record_locked(skill)
            rec.state = state
            if state == SkillState.ARCHIVED:
                rec.needs_review = False
                rec.needs_review_since = None
            self._save_locked()
            return rec

    def set_verify_optin(
        self, skill: str, enabled: bool, *, identity: str | None = None
    ) -> SidecarRecord:
        with self._lock, self._file_lock(exclusive=True):
            self._sync_locked()
            rec = self._record_locked(skill)
            rec.verify_optin = bool(enabled)
            rec.verify_optin_identity = identity if enabled else None
            self._save_locked()
            return rec

    def is_verify_opted_in(self, skill: str, *, identity: str | None = None) -> bool:
        with self._lock, self._file_lock(exclusive=False):
            self._sync_locked()
            rec = self._records.get(skill)
            if rec is None or not rec.verify_optin:
                return False
            if identity is not None:
                return rec.verify_optin_identity == identity
            return True

    def needs_review_skills(self) -> list[str]:
        with self._lock, self._file_lock(exclusive=False):
            self._sync_locked()
            return sorted(
                name
                for name, rec in self._records.items()
                if rec.needs_review and rec.state != SkillState.ARCHIVED
            )
