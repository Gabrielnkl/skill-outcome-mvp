"""Skill discovery and SKILL.md metadata parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .frontmatter import FrontmatterError, parse_yaml_subset, split_frontmatter
from .models import Provenance, Skill, VerifyConfig


def parse_skill_markdown(text: str, *, path: str = "", provenance: Provenance | None = None) -> Skill:
    front, _body = split_frontmatter(text)
    data: dict[str, Any] = parse_yaml_subset(front) if front is not None else {}

    name = str(data.get("name") or (Path(path).parent.name if path else "unnamed"))
    description = str(data.get("description") or "")
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    hermes = meta.get("hermes") if isinstance(meta.get("hermes"), dict) else {}
    raw_verify = hermes.get("verify")

    verify: VerifyConfig | None = None
    if isinstance(raw_verify, dict) and raw_verify.get("run"):
        timeout_raw = raw_verify.get("timeout_seconds", 30.0)
        try:
            timeout = float(timeout_raw)
        except (TypeError, ValueError):
            timeout = 30.0
        applicability = raw_verify.get("applicability_check")
        verify = VerifyConfig(
            run=str(raw_verify["run"]),
            applicability_check=str(applicability) if applicability else None,
            timeout_seconds=max(0.1, timeout),
        )

    inferred = provenance
    if inferred is None:
        declared = str(hermes.get("provenance") or "").strip().lower()
        try:
            inferred = Provenance(declared) if declared else Provenance.UNMANAGED
        except ValueError:
            inferred = Provenance.UNMANAGED

    return Skill(
        name=name,
        path=path,
        provenance=inferred,
        description=description,
        verify=verify,
    )


def load_skill(skill_dir: Path, *, provenance: Provenance | None = None) -> Skill:
    md = skill_dir / "SKILL.md"
    if not md.is_file():
        raise FileNotFoundError(f"no SKILL.md in {skill_dir}")
    return parse_skill_markdown(md.read_text(encoding="utf-8"), path=str(skill_dir), provenance=provenance)


def discover_skills(skills_dir: Path, *, provenance: Provenance | None = None) -> dict[str, Skill]:
    """Load every skills/<name>/SKILL.md. Unparseable skills are skipped."""
    skills: dict[str, Skill] = {}
    if not skills_dir.is_dir():
        return skills
    for child in sorted(skills_dir.iterdir()):
        if not child.is_dir() or not (child / "SKILL.md").is_file():
            continue
        try:
            skill = load_skill(child, provenance=provenance)
        except (FrontmatterError, OSError):
            continue
        skills[skill.name] = skill
    return skills
