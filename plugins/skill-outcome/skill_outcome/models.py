"""Core data types for skill outcome telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Provenance(str, Enum):
    """Where a skill came from. Controls whether its verifier may be opted into."""

    AGENT_CREATED = "agent_created"
    CURATOR_MANAGED = "curator_managed"
    BUNDLED = "bundled"
    HUB_INSTALLED = "hub_installed"
    EXTERNAL = "external"
    PROTECTED = "protected"
    UNMANAGED = "unmanaged"


class SkillState(str, Enum):
    ACTIVE = "active"
    STALE = "stale"
    ARCHIVED = "archived"


class VerifyStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"


class EvidenceKind(str, Enum):
    VERIFIER = "verifier"
    TOOL_ERROR = "tool_error"
    FILE_MUTATION = "file_mutation"
    SUCCESSFUL_ACTION = "successful_action"


@dataclass(frozen=True)
class VerifyConfig:
    """Declared in SKILL.md under metadata.hermes.verify."""

    run: str
    applicability_check: str | None = None
    timeout_seconds: float = 30.0


@dataclass(frozen=True)
class Skill:
    """A discovered skill with trusted provenance and descriptive metadata."""

    name: str
    path: str
    provenance: Provenance = Provenance.UNMANAGED
    description: str = ""
    verify: VerifyConfig | None = None
    declared_provenance: str | None = None


@dataclass(frozen=True)
class VerifyResult:
    skill: str
    status: VerifyStatus
    reason: str = ""
    duration_ms: int = 0


@dataclass(frozen=True)
class ToolError:
    tool: str
    message: str


@dataclass(frozen=True)
class FileMutation:
    path: str
    error: str


@dataclass(frozen=True)
class SuccessfulAction:
    """A concise transcript summary of a completed command or file change."""

    tool: str
    summary: str


@dataclass(frozen=True)
class EvidenceItem:
    """A numbered item in this turn's evidence catalog."""

    id: int
    kind: EvidenceKind
    subject: str
    text: str
    success: bool | None = None

    def render(self) -> str:
        return f"[{self.id}] ({self.kind.value}) {self.subject}: {self.text}"


@dataclass(frozen=True)
class FailureCitation:
    """A judge's blame for one skill, with evidence IDs required for acceptance."""

    skill: str
    evidence: tuple[int, ...] = ()
    legacy: bool = False


@dataclass(frozen=True)
class JudgeVerdict:
    task_succeeded: bool
    confidence: float
    failure_points: tuple[FailureCitation, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class SkillOutcome:
    """The single outcome recorded for one skill in one turn."""

    skill: str
    outcome: bool | None
    reason: str = ""
    source: str = "mechanical"  # "mechanical" | "judge" | "neutral"


@dataclass
class TurnOutcomeResult:
    used_skills: tuple[str, ...] = ()
    verifier_results: tuple[VerifyResult, ...] = ()
    evidence: tuple[EvidenceItem, ...] = ()
    judge_verdict: JudgeVerdict | None = None
    outcomes: tuple[SkillOutcome, ...] = ()
    notes: list[str] = field(default_factory=list)
