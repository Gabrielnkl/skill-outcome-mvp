"""Command-line surface for the skill outcome MVP."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .codex_adapter import discover_workspace_skills
from .curator import curated_report
from .models import Provenance, SkillState
from .sidecar import SkillSidecarStore
from .verify import VerifyOptInError, is_verify_optin_eligible, set_verify_optin


def _store(root: Path) -> SkillSidecarStore:
    return SkillSidecarStore(root / ".skill-outcome" / "sidecar.json")


def _verify_cell(skill, opted_in: bool, prune_builtins: bool) -> str:
    if skill.verify is None:
        return "-"
    if opted_in:
        return "on"
    if is_verify_optin_eligible(skill, prune_builtins=prune_builtins):
        return "available"
    return "ineligible"


def _cmd_list(args: argparse.Namespace) -> int:
    root = Path(args.root)
    store = _store(root)
    skills = discover_workspace_skills(root, include_global=True)
    names = sorted(set(skills) | {rec.skill for rec in store.records()})
    if not names:
        print("no skills found")
        return 0
    rows = [("SKILL", "STATE", "USES", "VERIFY", "FAIL_RATE", "REVIEW")]
    for name in names:
        rec = store.get(name)
        skill = skills.get(name)
        state = rec.state.value if rec else SkillState.ACTIVE.value
        uses = str(rec.use_count) if rec else "0"
        opted = bool(rec and rec.verify_optin)
        if skill is not None:
            verify_cell = _verify_cell(skill, opted, args.prune_builtins)
        else:
            verify_cell = "on" if opted else "-"
        rate = store.failure_rate(name)
        rate_cell = "-" if rate is None else f"{rate:.0%}"
        review_cell = "yes" if (rec and rec.needs_review) else "no"
        rows.append((name, state, uses, verify_cell, rate_cell, review_cell))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    root = Path(args.root)
    store = _store(root)
    skills = discover_workspace_skills(root, include_global=True)
    skill = skills.get(args.name)
    if skill is None:
        print(f"error: unknown skill {args.name!r}", file=sys.stderr)
        return 2
    if args.provenance:
        try:
            provenance = Provenance(args.provenance)
        except ValueError:
            print(f"error: invalid provenance {args.provenance!r}", file=sys.stderr)
            return 2
        skill = replace(skill, provenance=provenance)
    try:
        set_verify_optin(
            store,
            skill,
            enabled=not args.disable,
            prune_builtins=args.prune_builtins,
        )
    except VerifyOptInError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.disable:
        print(f"verifier disabled for {skill.name}")
    else:
        print(f"verifier enabled for {skill.name}")
    return 0


def _cmd_curator_status(args: argparse.Namespace) -> int:
    store = _store(Path(args.root))
    print(curated_report(store).format_status())
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    store = _store(Path(args.root))
    mapping = {"pass": True, "fail": False, "neutral": None}
    rec = store.record_outcome(args.name, mapping[args.outcome], args.reason or "")
    rate = store.failure_rate(args.name)
    print(
        f"recorded {args.outcome} for {rec.skill}: failure_rate="
        f"{'n/a' if rate is None else f'{rate:.0%}'} needs_review={rec.needs_review}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skill-outcome", description=__doc__)
    parser.add_argument(
        "--root",
        default=".",
        help="workspace root containing skills/ and .skill-outcome/ (default: .)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list skills with verify/review status")
    p_list.add_argument(
        "--prune-builtins",
        action="store_true",
        help="mirror curator.prune_builtins for bundled-skill eligibility",
    )
    p_list.set_defaults(func=_cmd_list)

    p_verify = sub.add_parser("verify", help="enable/disable a skill verifier (user consent)")
    p_verify.add_argument("name")
    p_verify.add_argument("--disable", action="store_true", help="always allowed")
    p_verify.add_argument(
        "--provenance",
        choices=[p.value for p in Provenance],
        help="override discovered skill provenance",
    )
    p_verify.add_argument("--prune-builtins", action="store_true")
    p_verify.set_defaults(func=_cmd_verify)

    p_curator = sub.add_parser("curator", help="curator reporting")
    curator_sub = p_curator.add_subparsers(dest="curator_command", required=True)
    p_status = curator_sub.add_parser("status", help="show needs_review skills")
    p_status.set_defaults(func=_cmd_curator_status)

    p_record = sub.add_parser("record", help="manually record a skill outcome")
    p_record.add_argument("name")
    p_record.add_argument("--outcome", choices=["pass", "fail", "neutral"], required=True)
    p_record.add_argument("--reason", default="")
    p_record.set_defaults(func=_cmd_record)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
