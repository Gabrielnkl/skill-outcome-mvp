"""End-of-turn outcome evaluation with evidence-cited, down-only attribution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .models import (
    EvidenceItem,
    EvidenceKind,
    FailureCitation,
    FileMutation,
    JudgeVerdict,
    Skill,
    SkillOutcome,
    ToolError,
    TurnOutcomeResult,
    VerifyResult,
    VerifyStatus,
)
from .sidecar import SkillSidecarStore
from .verify import TurnVerifyBudget, run_turn_verifiers


class JudgeParseError(ValueError):
    """Raised when the judge response cannot be parsed."""


def extract_balanced_objects(text: str) -> list[str]:
    """Return top-level balanced {...} spans, respecting JSON strings/escapes.

    Unlike a greedy regex, this handles trailing prose containing braces and
    multiple JSON fragments.
    """
    spans: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    spans.append(text[start : i + 1])
                    start = None
    return spans


def _citation_from_raw(raw: Any) -> FailureCitation | None:
    if isinstance(raw, str):
        skill = raw.strip()
        return FailureCitation(skill=skill, legacy=True) if skill else None
    if not isinstance(raw, dict):
        return None
    skill = raw.get("skill")
    if not isinstance(skill, str) or not skill.strip():
        return None
    raw_evidence = raw.get("evidence")
    if raw_evidence is None:
        return FailureCitation(skill=skill.strip(), legacy=True)
    if isinstance(raw_evidence, (int, float)) and not isinstance(raw_evidence, bool):
        raw_evidence = [raw_evidence]
    if not isinstance(raw_evidence, list):
        return FailureCitation(skill=skill.strip(), evidence=(), legacy=False)
    ids: list[int] = []
    for item in raw_evidence:
        if isinstance(item, int) and not isinstance(item, bool):
            ids.append(item)
    return FailureCitation(skill=skill.strip(), evidence=tuple(ids), legacy=False)


def parse_judge_verdict(payload: str | dict[str, Any]) -> JudgeVerdict:
    """Parse a judge response (JSON text or dict) into a JudgeVerdict."""
    if isinstance(payload, dict):
        data = payload
    else:
        data = None
        for candidate in extract_balanced_objects(payload):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and isinstance(parsed.get("task_succeeded"), bool):
                data = parsed
                break
        if data is None:
            raise JudgeParseError("no JSON object with boolean task_succeeded found")

    if not isinstance(data.get("task_succeeded"), bool):
        raise JudgeParseError("task_succeeded must be a boolean")
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = min(1.0, max(0.0, confidence))
    raw_points = data.get("failure_points") or []
    citations: list[FailureCitation] = []
    if isinstance(raw_points, list):
        for raw in raw_points:
            citation = _citation_from_raw(raw)
            if citation is not None:
                citations.append(citation)
    reason = data.get("reason")
    return JudgeVerdict(
        task_succeeded=data["task_succeeded"],
        confidence=confidence,
        failure_points=tuple(citations),
        reason=str(reason) if reason is not None else "",
    )


class EvidenceCatalog:
    """Numbered catalog of this turn's real artifacts (IDs start at 1)."""

    def __init__(self) -> None:
        self._items: list[EvidenceItem] = []

    def add(
        self,
        kind: EvidenceKind,
        subject: str,
        text: str,
        *,
        success: bool | None = None,
    ) -> EvidenceItem:
        item = EvidenceItem(
            id=len(self._items) + 1,
            kind=kind,
            subject=subject,
            text=text,
            success=success,
        )
        self._items.append(item)
        return item

    @property
    def items(self) -> tuple[EvidenceItem, ...]:
        return tuple(self._items)

    def by_id(self, evidence_id: int) -> EvidenceItem | None:
        if 1 <= evidence_id <= len(self._items):
            return self._items[evidence_id - 1]
        return None

    def render(self) -> str:
        if not self._items:
            return "(no evidence)"
        return "\n".join(item.render() for item in self._items)


def build_evidence_catalog(
    verifier_results: list[VerifyResult] | tuple[VerifyResult, ...] = (),
    tool_errors: list[ToolError] | tuple[ToolError, ...] = (),
    failed_mutations: list[FileMutation] | tuple[FileMutation, ...] = (),
) -> EvidenceCatalog:
    catalog = EvidenceCatalog()
    for result in verifier_results:
        if result.status == VerifyStatus.SKIP:
            continue
        success = result.status == VerifyStatus.PASS
        text = result.reason or result.status.value
        catalog.add(
            EvidenceKind.VERIFIER,
            result.skill,
            f"{result.status.value}: {text}",
            success=success,
        )
    for err in tool_errors:
        catalog.add(EvidenceKind.TOOL_ERROR, err.tool, err.message, success=False)
    for mutation in failed_mutations:
        catalog.add(EvidenceKind.FILE_MUTATION, mutation.path, mutation.error, success=False)
    return catalog


def build_judge_prompt(
    *,
    task_summary: str,
    used_skills: list[str] | tuple[str, ...],
    catalog: EvidenceCatalog,
) -> str:
    return (
        "Did the work hold up, not merely did the loop end?\n"
        "Answer with one JSON object and nothing else:\n"
        '{"task_succeeded": bool, "confidence": 0..1, "failure_points": '
        '[{"skill": "<name>", "evidence": [<catalog id>, ...]}], "reason": "..."}\n'
        "Only blame a skill listed as used; cite evidence IDs from the catalog. "
        "Do not cite PASS results or another skill's verifier FAIL.\n\n"
        f"Used skills: {', '.join(used_skills) or '(none)'}\n"
        f"Task summary:\n{task_summary}\n\n"
        f"Evidence catalog:\n{catalog.render()}\n"
    )


@dataclass(frozen=True)
class OutcomeConfig:
    confidence_threshold: float = 0.7
    run: str = "auto"  # "auto" | "always"
    verify_budget_seconds: float = 60.0


@dataclass(frozen=True)
class CitationDecision:
    skill: str
    accepted: bool
    outcome: bool | None
    reason: str
    hard: bool = False
    rejected: bool = False


def validate_citation(
    citation: FailureCitation,
    *,
    used_skills: list[str] | tuple[str, ...] | set[str],
    catalog: EvidenceCatalog,
    confidence: float,
    threshold: float = 0.7,
    judge_reason: str = "",
) -> CitationDecision:
    """Mechanically validate one judge citation before any False is written."""
    skill = citation.skill
    if skill not in used_skills:
        return CitationDecision(
            skill, False, None, f"ignored blame for unused skill {skill!r}", rejected=True
        )

    base_reason = judge_reason or f"judge blamed {skill}"

    if citation.legacy or not citation.evidence:
        if confidence >= threshold:
            return CitationDecision(skill, True, False, base_reason)
        return CitationDecision(
            skill,
            False,
            None,
            f"{base_reason} [low confidence {confidence:.2f} < {threshold:.2f}; recorded neutral]",
        )

    items: list[EvidenceItem] = []
    missing: list[int] = []
    for evidence_id in citation.evidence:
        item = catalog.by_id(evidence_id)
        if item is None:
            missing.append(evidence_id)
        else:
            items.append(item)
    if missing:
        ids = ", ".join(str(i) for i in missing)
        return CitationDecision(
            skill,
            False,
            None,
            f"{base_reason} [rejected citation: fabricated evidence id(s) {ids}]",
            rejected=True,
        )

    verifier_items = [item for item in items if item.kind == EvidenceKind.VERIFIER]
    if any(item.success is True for item in verifier_items):
        return CitationDecision(
            skill,
            False,
            None,
            f"{base_reason} [rejected citation: cites a PASS result]",
            rejected=True,
        )
    other_fails = [
        item
        for item in verifier_items
        if item.success is False and item.subject != skill
    ]
    if other_fails:
        other = other_fails[0]
        return CitationDecision(
            skill,
            False,
            None,
            f"{base_reason} [rejected citation: cites another skill's FAIL ({other.subject})]",
            rejected=True,
        )
    own_fails = [
        item
        for item in verifier_items
        if item.success is False and item.subject == skill
    ]
    if own_fails:
        return CitationDecision(skill, True, False, base_reason, hard=True)

    # Only tool-error / file-mutation evidence: judge-attributed, so gated.
    if confidence >= threshold:
        return CitationDecision(skill, True, False, base_reason)
    return CitationDecision(
        skill,
        False,
        None,
        f"{base_reason} [low confidence {confidence:.2f} < {threshold:.2f}; recorded neutral]",
    )


def _should_call_judge(
    used_skills: tuple[str, ...],
    verifier_results: list[VerifyResult],
    run: str,
) -> bool:
    if not used_skills:
        return False
    if run == "always":
        return True
    if any(result.status == VerifyStatus.FAIL for result in verifier_results):
        return True
    decisive = {
        result.skill
        for result in verifier_results
        if result.status in (VerifyStatus.PASS, VerifyStatus.FAIL)
    }
    return any(skill not in decisive for skill in used_skills)


Evaluator = Callable[[str], str | dict[str, Any] | JudgeVerdict]


def _invoke_evaluator(
    evaluator: Evaluator,
    prompt: str,
) -> JudgeVerdict:
    result = evaluator(prompt)
    if isinstance(result, JudgeVerdict):
        return result
    return parse_judge_verdict(result)


def finalize_turn(
    store: SkillSidecarStore,
    skills: dict[str, Skill],
    used_skills: tuple[str, ...] | list[str],
    *,
    verifier_results: list[VerifyResult] | None = None,
    tool_errors: list[ToolError] | tuple[ToolError, ...] = (),
    failed_mutations: list[FileMutation] | tuple[FileMutation, ...] = (),
    evaluator: Evaluator | None = None,
    config: OutcomeConfig | None = None,
    task_summary: str = "",
    budget: TurnVerifyBudget | None = None,
    cwd: str | None = None,
    now: str | None = None,
) -> TurnOutcomeResult:
    """Evaluate a finished turn and record at most one outcome per used skill."""
    cfg = config or OutcomeConfig()
    unique_skills = tuple(sorted(set(used_skills)))
    result = TurnOutcomeResult(used_skills=unique_skills)

    if verifier_results is None:
        verifier_results, _ = run_turn_verifiers(
            store,
            skills,
            unique_skills,
            budget=budget or TurnVerifyBudget(cfg.verify_budget_seconds),
            cwd=cwd,
        )
    verifier_results = list(verifier_results)
    result.verifier_results = tuple(verifier_results)

    catalog = build_evidence_catalog(verifier_results, tool_errors, failed_mutations)
    result.evidence = catalog.items

    mechanical: dict[str, SkillOutcome] = {}
    for vr in verifier_results:
        if vr.status == VerifyStatus.PASS:
            mechanical[vr.skill] = SkillOutcome(
                vr.skill, True, vr.reason, "mechanical"
            )
        elif vr.status == VerifyStatus.FAIL:
            mechanical[vr.skill] = SkillOutcome(
                vr.skill, False, vr.reason, "mechanical"
            )

    judge_ran = False
    verdict: JudgeVerdict | None = None
    if evaluator is not None and _should_call_judge(unique_skills, verifier_results, cfg.run):
        prompt = build_judge_prompt(
            task_summary=task_summary,
            used_skills=unique_skills,
            catalog=catalog,
        )
        try:
            verdict = _invoke_evaluator(evaluator, prompt)
        except Exception as exc:  # best-effort: never break the turn
            result.notes.append(f"outcome evaluation failed: {exc}")
            verdict = None
        if verdict is not None:
            judge_ran = True
            result.judge_verdict = verdict

    final: dict[str, SkillOutcome] = dict(mechanical)
    mechanical_fails = {
        name for name, out in mechanical.items() if out.outcome is False
    }
    record_unverified_neutral = False

    if judge_ran and verdict is not None:
        record_unverified_neutral = True
        if verdict.task_succeeded:
            for skill in unique_skills:
                if skill in final:
                    continue
                final[skill] = SkillOutcome(
                    skill,
                    None,
                    verdict.reason or "confident success; unverified skill records neutral",
                    "neutral",
                )
        elif mechanical_fails:
            # Mechanical FAIL is foreclosed; ignore the judge's extra blame.
            if verdict.failure_points:
                result.notes.append(
                    "mechanical FAIL present; ignored judge failure_points"
                )
            for skill in unique_skills:
                if skill in final:
                    continue
                final[skill] = SkillOutcome(
                    skill,
                    None,
                    verdict.reason or "turn failed; unverified skill records neutral",
                    "neutral",
                )
        else:
            for citation in verdict.failure_points:
                decision = validate_citation(
                    citation,
                    used_skills=unique_skills,
                    catalog=catalog,
                    confidence=verdict.confidence,
                    threshold=cfg.confidence_threshold,
                    judge_reason=verdict.reason,
                )
                if decision.rejected or decision.skill not in unique_skills:
                    result.notes.append(
                        f"citation for {decision.skill!r} not applied: {decision.reason}"
                    )
                    if decision.skill in unique_skills and decision.skill not in final:
                        final[decision.skill] = SkillOutcome(
                            decision.skill,
                            None,
                            decision.reason,
                            "neutral",
                        )
                    continue
                if decision.accepted and decision.outcome is False:
                    # Eval blame beats a narrow verifier PASS (never double-record).
                    final[decision.skill] = SkillOutcome(
                        decision.skill,
                        False,
                        decision.reason,
                        "judge",
                    )
                elif decision.skill not in final:
                    # Low-confidence / rejected blame becomes a neutral sample for
                    # unverified skills, preserving the judge's reason. A mechanical
                    # PASS is never downgraded by blame that did not land.
                    final[decision.skill] = SkillOutcome(
                        decision.skill,
                        None,
                        decision.reason,
                        "neutral",
                    )
            for skill in unique_skills:
                if skill in final:
                    continue
                final[skill] = SkillOutcome(
                    skill,
                    None,
                    verdict.reason or "turn failed; unverified skill records neutral",
                    "neutral",
                )

    recorded: list[SkillOutcome] = []
    for skill in unique_skills:
        outcome = final.get(skill)
        if outcome is None:
            continue
        if outcome.outcome is None and not record_unverified_neutral:
            # No judge ran: do not manufacture neutral samples.
            continue
        store.record_outcome(skill, outcome.outcome, outcome.reason, now=now)
        recorded.append(outcome)

    result.outcomes = tuple(recorded)
    return result
