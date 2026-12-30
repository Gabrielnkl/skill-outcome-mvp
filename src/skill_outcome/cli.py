"""Command-line surface for the skill outcome MVP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .codex_adapter import discover_workspace_skills
from .curator import curated_report
from .models import Provenance, SkillState
from .sidecar import SkillSidecarStore
from .trust import (
    load_trust_config,
    load_trust_roots,
    remove_trusted_skill,
    set_trusted_skill,
    trust_file_path,
)
from .verify import (
    VerifyOptInError,
    is_verify_optin_eligible,
    set_verify_optin,
    verify_optin_identity,
)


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
        opted = bool(
            skill
            and store.is_verify_opted_in(
                skill.name, identity=verify_optin_identity(skill)
            )
        )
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
    if args.provenance and not args.disable:
        print(
            "error: --provenance cannot grant verifier eligibility; configure "
            "trusted provenance with `skill-outcome trust set`",
            file=sys.stderr,
        )
        return 1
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


def _cmd_trust(args: argparse.Namespace) -> int:
    if args.trust_command == "set":
        set_trusted_skill(args.name, args.provenance)
        print(f"trusted provenance for {args.name}: {args.provenance}")
        return 0
    if args.trust_command == "remove":
        if remove_trusted_skill(args.name):
            print(f"removed trusted provenance for {args.name}")
        else:
            print(f"no trusted provenance configured for {args.name}")
        return 0
    if args.trust_command == "list":
        skills = load_trust_config()
        roots = load_trust_roots()
        print(f"trust file: {trust_file_path()}")
        if not skills and not roots:
            print("no trusted provenance configured")
            return 0
        for name in sorted(skills):
            print(f"skill {name}: {skills[name].value}")
        for root, provenance in roots:
            print(f"root {root}: {provenance.value}")
        return 0
    return 2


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
        help=argparse.SUPPRESS,
    )
    p_verify.add_argument("--prune-builtins", action="store_true")
    p_verify.set_defaults(func=_cmd_verify)

    p_trust = sub.add_parser(
        "trust", help="manage trusted provenance in the user trust file"
    )
    trust_sub = p_trust.add_subparsers(dest="trust_command", required=True)
    p_trust_set = trust_sub.add_parser("set", help="trust a skill name's provenance")
    p_trust_set.add_argument("name")
    p_trust_set.add_argument(
        "--provenance",
        choices=[p.value for p in Provenance],
        required=True,
    )
    p_trust_set.set_defaults(func=_cmd_trust)
    p_trust_remove = trust_sub.add_parser("remove", help="remove a trusted entry")
    p_trust_remove.add_argument("name")
    p_trust_remove.set_defaults(func=_cmd_trust)
    p_trust_list = trust_sub.add_parser("list", help="show trusted provenance")
    p_trust_list.set_defaults(func=_cmd_trust)
    p_trust.set_defaults(func=_cmd_trust)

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
