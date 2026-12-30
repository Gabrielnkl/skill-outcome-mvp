from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.models import (
    EvidenceKind,
    FailureCitation,
    FileMutation,
    JudgeVerdict,
    Provenance,
    Skill,
    SuccessfulAction,
    ToolError,
    VerifyResult,
    VerifyStatus,
)
from skill_outcome.outcome import (
    EvidenceCatalog,
    JudgeParseError,
    OutcomeConfig,
    build_evidence_catalog,
    build_judge_prompt,
    extract_balanced_objects,
    finalize_turn,
    parse_judge_verdict,
    validate_citation,
)
from skill_outcome.sidecar import SkillSidecarStore


def make_skills(*names: str) -> dict[str, Skill]:
    return {
        name: Skill(name=name, path="", provenance=Provenance.AGENT_CREATED)
        for name in names
    }


class JudgeParsingTests(unittest.TestCase):
    def test_balanced_extraction_with_trailing_braces(self) -> None:
        text = (
            'Analysis... {"task_succeeded": true, "confidence": 0.9, "reason": "ok"} '
            "then {not json} and more"
        )
        verdict = parse_judge_verdict(text)
        self.assertTrue(verdict.task_succeeded)
        self.assertEqual(verdict.confidence, 0.9)
        self.assertEqual(verdict.reason, "ok")

    def test_braces_inside_json_strings_are_ignored(self) -> None:
        text = '{"task_succeeded": false, "confidence": 0.8, "reason": "unbalanced } in text", "failure_points": []}'
        verdict = parse_judge_verdict(text)
        self.assertFalse(verdict.task_succeeded)
        self.assertIn("unbalanced }", verdict.reason)

    def test_multiple_objects_picks_one_with_verdict(self) -> None:
        text = '{"note": 1} then {"task_succeeded": true, "confidence": 0.7}'
        verdict = parse_judge_verdict(text)
        self.assertTrue(verdict.task_succeeded)

    def test_parses_citations_and_legacy_bare_names(self) -> None:
        verdict = parse_judge_verdict(
            {
                "task_succeeded": False,
                "confidence": 0.8,
                "failure_points": [
                    {"skill": "a", "evidence": [1, 2]},
                    "b",
                    {"skill": "c"},
                    {"skill": "d", "evidence": "bad"},
                ],
                "reason": "r",
            }
        )
        points = verdict.failure_points
        self.assertEqual(points[0], FailureCitation("a", (1, 2), False))
        self.assertEqual(points[1], FailureCitation("b", (), True))
        self.assertEqual(points[2], FailureCitation("c", (), True))
        self.assertEqual(points[3], FailureCitation("d", (), False))

    def test_invalid_payload_raises(self) -> None:
        with self.assertRaises(JudgeParseError):
            parse_judge_verdict("no json here")
        with self.assertRaises(JudgeParseError):
            parse_judge_verdict('{"task_succeeded": "yes"}')

    def test_confidence_clamped(self) -> None:
        self.assertEqual(parse_judge_verdict({"task_succeeded": True, "confidence": 5}).confidence, 1.0)
        self.assertEqual(parse_judge_verdict({"task_succeeded": True, "confidence": -1}).confidence, 0.0)

    def test_extract_balanced_objects(self) -> None:
        self.assertEqual(extract_balanced_objects('a {"x": {"y": 1}} b {bad}'), ['{"x": {"y": 1}}', "{bad}"])


class CitationValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = build_evidence_catalog(
            [
                VerifyResult("a", VerifyStatus.PASS, "ok"),
                VerifyResult("b", VerifyStatus.FAIL, "bad"),
                VerifyResult("c", VerifyStatus.SKIP, "not opted in"),
            ],
            [ToolError("write", "disk full")],
            [FileMutation("/tmp/x", "permission denied")],
        )
        # ids: 1 = a PASS, 2 = b FAIL, 3 = write tool error, 4 = file mutation

    def test_catalog_ids_start_at_one_and_skip_skips(self) -> None:
        self.assertEqual([item.id for item in self.catalog.items], [1, 2, 3, 4])
        self.assertEqual(self.catalog.by_id(1).subject, "a")
        self.assertEqual(self.catalog.by_id(2).kind, EvidenceKind.VERIFIER)
        self.assertIsNone(self.catalog.by_id(99))

    def test_fabricated_id_rejected_to_neutral(self) -> None:
        d = validate_citation(
            FailureCitation("a", (99,)), used_skills={"a"}, catalog=self.catalog, confidence=0.99
        )
        self.assertFalse(d.accepted)
        self.assertTrue(d.rejected)
        self.assertIsNone(d.outcome)
        self.assertIn("fabricated", d.reason)

    def test_cited_pass_rejected_to_neutral(self) -> None:
        d = validate_citation(
            FailureCitation("a", (1,)), used_skills={"a"}, catalog=self.catalog, confidence=0.99
        )
        self.assertFalse(d.accepted)
        self.assertTrue(d.rejected)
        self.assertIsNone(d.outcome)
        self.assertIn("successful evidence", d.reason)

    def test_other_skills_fail_rejected(self) -> None:
        d = validate_citation(
            FailureCitation("a", (2,)), used_skills={"a", "b"}, catalog=self.catalog, confidence=0.99
        )
        self.assertFalse(d.accepted)
        self.assertTrue(d.rejected)
        self.assertIsNone(d.outcome)
        self.assertIn("another skill", d.reason)

    def test_own_verifier_fail_is_hard_even_at_low_confidence(self) -> None:
        d = validate_citation(
            FailureCitation("b", (2,)), used_skills={"b"}, catalog=self.catalog, confidence=0.1
        )
        self.assertTrue(d.accepted)
        self.assertTrue(d.hard)
        self.assertIs(d.outcome, False)

    def test_tool_error_is_confidence_gated(self) -> None:
        high = validate_citation(
            FailureCitation("a", (3,)), used_skills={"a"}, catalog=self.catalog, confidence=0.9
        )
        self.assertTrue(high.accepted)
        self.assertIs(high.outcome, False)
        low = validate_citation(
            FailureCitation("a", (3,)), used_skills={"a"}, catalog=self.catalog, confidence=0.4
        )
        self.assertFalse(low.accepted)
        self.assertIsNone(low.outcome)
        self.assertIn("low confidence", low.reason)

    def test_file_mutation_is_gated_too(self) -> None:
        d = validate_citation(
            FailureCitation("a", (4,)), used_skills={"a"}, catalog=self.catalog, confidence=0.9
        )
        self.assertTrue(d.accepted)
        self.assertIs(d.outcome, False)

    def test_legacy_bare_name_is_rejected_even_at_high_confidence(self) -> None:
        high = validate_citation(
            FailureCitation("a", (), legacy=True),
            used_skills={"a"},
            catalog=self.catalog,
            confidence=0.9,
        )
        self.assertFalse(high.accepted)
        self.assertTrue(high.rejected)
        self.assertIsNone(high.outcome)
        self.assertIn("evidence IDs are required", high.reason)
        low = validate_citation(
            FailureCitation("a", (), legacy=True),
            used_skills={"a"},
            catalog=self.catalog,
            confidence=0.4,
        )
        self.assertFalse(low.accepted)
        self.assertTrue(low.rejected)
        self.assertIsNone(low.outcome)

    def test_empty_evidence_is_rejected_and_successful_actions_are_positive_evidence(self) -> None:
        catalog = build_evidence_catalog(
            successful_actions=[SuccessfulAction("shell", "created notes/summary.md")]
        )
        empty = validate_citation(
            FailureCitation("a", ()),
            used_skills={"a"},
            catalog=catalog,
            confidence=0.99,
        )
        self.assertFalse(empty.accepted)
        self.assertTrue(empty.rejected)
        positive = validate_citation(
            FailureCitation("a", (1,)),
            used_skills={"a"},
            catalog=catalog,
            confidence=0.99,
        )
        self.assertFalse(positive.accepted)
        self.assertTrue(positive.rejected)
        self.assertIn("successful evidence", positive.reason)

    def test_judge_prompt_explains_absence_of_evidence_is_not_failure(self) -> None:
        prompt = build_judge_prompt(
            task_summary="the file was created",
            used_skills=["a"],
            catalog=build_evidence_catalog(),
        )
        self.assertIn("Lack of positive evidence alone is not evidence of failure", prompt)
        self.assertIn("A failure citation without evidence IDs is invalid", prompt)

    def test_unused_skill_is_ignored(self) -> None:
        d = validate_citation(
            FailureCitation("b", (2,)), used_skills={"a"}, catalog=self.catalog, confidence=0.99
        )
        self.assertFalse(d.accepted)
        self.assertTrue(d.rejected)
        self.assertIsNone(d.outcome)
        self.assertIn("unused skill", d.reason)


class FinalizeTurnTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SkillSidecarStore(Path(self.tmp.name) / "sidecar.json")
        self.skills = make_skills("a", "b")

    def test_mechanical_pass_recorded_without_judge(self) -> None:
        def should_not_run(_prompt):
            raise AssertionError("judge should not run for a decisive PASS turn")

        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[VerifyResult("a", VerifyStatus.PASS, "ok")],
            evaluator=should_not_run,
        )
        self.assertEqual(len(result.outcomes), 1)
        outcome = result.outcomes[0]
        self.assertIs(outcome.outcome, True)
        self.assertEqual(outcome.source, "mechanical")
        self.assertEqual(self.store.get("a").recent_outcomes, [True])
        self.assertIsNone(result.judge_verdict)

    def test_unverified_success_records_neutral_never_pass(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[],
            evaluator=lambda _p: {
                "task_succeeded": True,
                "confidence": 0.95,
                "failure_points": [],
                "reason": "work held up",
            },
        )
        self.assertEqual(result.outcomes[0].outcome, None)
        self.assertEqual(result.outcomes[0].source, "neutral")
        self.assertEqual(self.store.get("a").recent_outcomes, [None])
        self.assertEqual(self.store.get("a").recent_outcome_reasons, ["work held up"])

    def test_low_confidence_success_records_nothing(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[],
            evaluator=lambda _p: {
                "task_succeeded": True,
                "confidence": 0.4,
                "failure_points": [],
                "reason": "maybe okay",
            },
        )
        self.assertEqual(result.outcomes, ())
        self.assertIsNone(self.store.get("a"))
        self.assertIsNotNone(result.judge_verdict)
        self.assertTrue(
            any("confidence" in note and "not recorded" in note for note in result.notes)
        )

    def test_unverified_without_evaluator_records_nothing(self) -> None:
        result = finalize_turn(self.store, self.skills, ["a"], verifier_results=[])
        self.assertEqual(result.outcomes, ())
        self.assertIsNone(self.store.get("a"))

    def test_mechanical_fail_foreclosed_against_judge_success(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[VerifyResult("a", VerifyStatus.FAIL, "broken")],
            evaluator=lambda _p: {
                "task_succeeded": True,
                "confidence": 0.99,
                "failure_points": [],
                "reason": "looks fine to me",
            },
        )
        self.assertEqual(result.outcomes[0].outcome, False)
        self.assertEqual(result.outcomes[0].source, "mechanical")
        self.assertEqual(self.store.get("a").recent_outcomes, [False])

    def test_mechanical_fail_present_ignores_judge_failure_points(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a", "b"],
            verifier_results=[VerifyResult("a", VerifyStatus.FAIL, "broken")],
            evaluator=lambda _p: {
                "task_succeeded": False,
                "confidence": 0.99,
                "failure_points": [{"skill": "b", "evidence": [1]}],
                "reason": "a failed, b maybe too",
            },
        )
        outcomes = {o.skill: o for o in result.outcomes}
        self.assertEqual(set(outcomes), {"a"})
        self.assertIs(outcomes["a"].outcome, False)
        self.assertEqual(outcomes["a"].source, "mechanical")
        self.assertIsNone(self.store.get("b"))
        self.assertTrue(any("ignored judge failure_points" in n for n in result.notes))

    def test_eval_blame_beats_narrow_verifier_pass_without_double_record(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[VerifyResult("a", VerifyStatus.PASS, "ok")],
            tool_errors=[ToolError("write", "disk full")],
            evaluator=lambda _p: {
                "task_succeeded": False,
                "confidence": 0.9,
                "failure_points": [{"skill": "a", "evidence": [2]}],
                "reason": "disk full broke output",
            },
            config=OutcomeConfig(run="always"),
        )
        self.assertEqual(len(result.outcomes), 1)
        self.assertIs(result.outcomes[0].outcome, False)
        self.assertEqual(result.outcomes[0].source, "judge")
        self.assertEqual(self.store.get("a").recent_outcomes, [False])

    def test_clean_success_with_empty_catalog_cannot_be_failed_by_uncited_blame(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[],
            evaluator=lambda _p: {
                "task_succeeded": False,
                "confidence": 0.99,
                "failure_points": [{"skill": "a", "evidence": []}],
                "reason": "there is no proof the work exists",
            },
            config=OutcomeConfig(run="always"),
        )
        self.assertEqual(result.outcomes, ())
        self.assertIsNone(self.store.get("a"))
        self.assertTrue(any("evidence IDs are required" in note for note in result.notes))

    def test_fabricated_citation_records_nothing_and_preserves_reason(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[],
            tool_errors=[ToolError("write", "disk full")],
            evaluator=lambda _p: {
                "task_succeeded": False,
                "confidence": 0.99,
                "failure_points": [{"skill": "a", "evidence": [99]}],
                "reason": "judge says a failed",
            },
        )
        self.assertEqual(result.outcomes, ())
        self.assertIsNone(self.store.get("a"))
        self.assertTrue(
            any(
                "not applied" in note
                and "judge says a failed" in note
                and "fabricated" in note
                for note in result.notes
            )
        )

    def test_rejected_citation_does_not_downgrade_mechanical_pass(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[VerifyResult("a", VerifyStatus.PASS, "ok")],
            tool_errors=[ToolError("write", "disk full")],
            evaluator=lambda _p: {
                "task_succeeded": False,
                "confidence": 0.99,
                "failure_points": [{"skill": "a", "evidence": [1]}],  # cites PASS
                "reason": "bad blame",
            },
            config=OutcomeConfig(run="always"),
        )
        self.assertIs(result.outcomes[0].outcome, True)
        self.assertEqual(result.outcomes[0].source, "mechanical")
        self.assertEqual(self.store.get("a").recent_outcomes, [True])

    def test_low_confidence_blame_does_not_downgrade_mechanical_pass(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[VerifyResult("a", VerifyStatus.PASS, "ok")],
            tool_errors=[ToolError("write", "disk full")],
            evaluator=lambda _p: {
                "task_succeeded": False,
                "confidence": 0.4,
                "failure_points": [{"skill": "a", "evidence": [2]}],
                "reason": "unsure",
            },
            config=OutcomeConfig(run="always"),
        )
        self.assertIs(result.outcomes[0].outcome, True)
        self.assertEqual(self.store.get("a").recent_outcomes, [True])

    def test_low_confidence_blame_of_unverified_records_nothing(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[],
            tool_errors=[ToolError("write", "disk full")],
            evaluator=lambda _p: {
                "task_succeeded": False,
                "confidence": 0.4,
                "failure_points": [{"skill": "a", "evidence": [1]}],
                "reason": "unsure",
            },
        )
        self.assertEqual(result.outcomes, ())
        self.assertIsNone(self.store.get("a"))
        self.assertTrue(
            any(
                "low confidence" in note and "unsure" in note
                for note in result.notes
            )
        )

    def test_unused_skill_blame_is_ignored(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[],
            tool_errors=[ToolError("write", "disk full")],
            evaluator=lambda _p: {
                "task_succeeded": False,
                "confidence": 0.99,
                "failure_points": [{"skill": "b", "evidence": [1]}],
                "reason": "blame b",
            },
        )
        self.assertEqual(result.outcomes, ())
        self.assertIsNone(self.store.get("a"))
        self.assertTrue(any("unused skill" in n for n in result.notes))

    def test_judge_success_ignores_failure_points_and_neutrals_unverified(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a", "b"],
            verifier_results=[VerifyResult("a", VerifyStatus.PASS, "ok")],
            evaluator=lambda _p: {
                "task_succeeded": True,
                "confidence": 0.9,
                "failure_points": ["b"],
                "reason": "all good",
            },
        )
        outcomes = {o.skill: o for o in result.outcomes}
        self.assertIs(outcomes["a"].outcome, True)
        self.assertIsNone(outcomes["b"].outcome)
        self.assertEqual(outcomes["b"].source, "neutral")

    def test_run_always_calls_judge_on_mechanical_pass(self) -> None:
        calls = []

        def evaluator(prompt: str):
            calls.append(prompt)
            return JudgeVerdict(True, 0.9, (), "always")

        finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[VerifyResult("a", VerifyStatus.PASS, "ok")],
            evaluator=evaluator,
            config=OutcomeConfig(run="always"),
        )
        self.assertEqual(len(calls), 1)
        self.assertIn("Evidence catalog", calls[0])

    def test_evaluator_failure_never_breaks_turn(self) -> None:
        def boom(_prompt):
            raise RuntimeError("model offline")

        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[VerifyResult("a", VerifyStatus.PASS, "ok")],
            evaluator=boom,
            config=OutcomeConfig(run="always"),
        )
        self.assertIs(result.outcomes[0].outcome, True)
        self.assertTrue(any("model offline" in n for n in result.notes))
        self.assertIsNone(result.judge_verdict)

    def test_confident_failure_without_blame_records_nothing(self) -> None:
        result = finalize_turn(
            self.store,
            self.skills,
            ["a"],
            verifier_results=[],
            evaluator=lambda _p: {
                "task_succeeded": False,
                "confidence": 0.9,
                "failure_points": [],
                "reason": "not done",
            },
        )
        self.assertEqual(result.outcomes, ())
        self.assertIsNone(self.store.get("a"))
        self.assertTrue(
            any("no valid failure citation" in note for note in result.notes)
        )


if __name__ == "__main__":
    unittest.main()
