#!/usr/bin/env python3
"""End-to-end demo of the MVP: verifier fail -> needs_review -> recovery."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from skill_outcome import (
    OutcomeConfig,
    SkillSidecarStore,
    arm_turn_skill_accumulator,
    bump_use,
    curated_report,
    disarm_turn_skill_accumulator,
    discover_skills,
    finalize_turn,
    set_verify_optin,
    turn_used_skills,
)

ROOT = Path(__file__).resolve().parent


def run_turn(root: Path, store: SkillSidecarStore, skill_name: str) -> None:
    skills = discover_skills(root / "skills")
    token = arm_turn_skill_accumulator()
    try:
        bump_use(store, skill_name)
        used = turn_used_skills()
        result = finalize_turn(
            store,
            skills,
            used,
            evaluator=lambda _prompt: {
                "task_succeeded": False,
                "confidence": 0.95,
                "failure_points": [{"skill": skill_name, "evidence": [1]}],
                "reason": "mechanical verifier failed",
            },
            config=OutcomeConfig(),
            task_summary=f"turn using {skill_name}",
        )
    finally:
        disarm_turn_skill_accumulator(token)
    for outcome in result.outcomes:
        state = "neutral" if outcome.outcome is None else ("pass" if outcome.outcome else "fail")
        print(f"  {outcome.skill}: {state} ({outcome.source}) — {outcome.reason}")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="skill-outcome-demo-") as tmp:
        root = Path(tmp)
        shutil.copytree(ROOT / "skills", root / "skills")
        store = SkillSidecarStore(root / ".skill-outcome" / "sidecar.json")
        skills = discover_skills(root / "skills")
        set_verify_optin(store, skills["pdf-report"], enabled=True)

        print("== 4 failing turns (output.txt missing DONE) ==")
        (root / "skills" / "pdf-report" / "output.txt").write_text("report\n", encoding="utf-8")
        for _ in range(4):
            run_turn(root, store, "pdf-report")
        print(curated_report(store).format_status())

        print("\n== fix output and run 5 passing turns (recovery below 50%) ==")
        (root / "skills" / "pdf-report" / "output.txt").write_text("report\nDONE\n", encoding="utf-8")
        skills = discover_skills(root / "skills")
        for _ in range(5):
            token = arm_turn_skill_accumulator()
            try:
                bump_use(store, "pdf-report")
                finalize_turn(store, skills, turn_used_skills())
            finally:
                disarm_turn_skill_accumulator(token)
        print(curated_report(store).format_status())

        print("\n== unverified skill on confident judge success -> neutral ==")
        token = arm_turn_skill_accumulator()
        try:
            bump_use(store, "notes")
            finalize_turn(
                store,
                skills,
                turn_used_skills(),
                evaluator=lambda _prompt: {
                    "task_succeeded": True,
                    "confidence": 0.92,
                    "failure_points": [],
                    "reason": "work held up",
                },
                task_summary="write notes",
            )
        finally:
            disarm_turn_skill_accumulator(token)
        rec = store.get("notes")
        print(f"  notes outcomes={rec.recent_outcomes} needs_review={rec.needs_review}")


if __name__ == "__main__":
    main()
