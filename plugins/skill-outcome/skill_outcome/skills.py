"""Skill discovery and SKILL.md metadata parsing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from .frontmatter import FrontmatterError, parse_yaml_subset, split_frontmatter
from .models import Provenance, Skill, VerifyConfig
from .trust import load_trust_config, load_trust_roots, provenance_for_path


def parse_skill_markdown(
    text: str,
    *,
    path: str = "",
    provenance: Provenance | None = None,
) -> Skill:
    """Parse a skill; ``provenance`` must come from trusted discovery context.

    Metadata ``metadata.hermes.provenance`` is kept as descriptive
    ``declared_provenance`` only and never grants verifier eligibility.
    """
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

    declared_raw = hermes.get("provenance")
    declared = str(declared_raw).strip().lower() if declared_raw else None

    return Skill(
        name=name,
        path=path,
        provenance=provenance if provenance is not None else Provenance.UNMANAGED,
        description=description,
        verify=verify,
        declared_provenance=declared,
    )


def load_skill(
    skill_dir: Path,
    *,
    provenance: Provenance | None = None,
    workspace_root: str | Path | None = None,
    trust: Mapping[str, Provenance] | None = None,
    trust_roots: tuple[tuple[Path, Provenance], ...] | None = None,
) -> Skill:
    md = skill_dir / "SKILL.md"
    if not md.is_file():
        raise FileNotFoundError(f"no SKILL.md in {skill_dir}")
    skill = parse_skill_markdown(
        md.read_text(encoding="utf-8"),
        path=str(skill_dir),
        provenance=provenance,
    )
    if provenance is None:
        resolved = provenance_for_path(
            skill.name,
            skill_dir,
            workspace_root=workspace_root,
            trust=trust,
            roots=trust_roots,
        )
        skill = replace(skill, provenance=resolved)
    return skill


def discover_skills(
    skills_dir: Path,
    *,
    provenance: Provenance | None = None,
    workspace_root: str | Path | None = None,
    trust: Mapping[str, Provenance] | None = None,
    trust_roots: tuple[tuple[Path, Provenance], ...] | None = None,
) -> dict[str, Skill]:
    """Load every skills/<name>/SKILL.md. Unparseable skills are skipped.

    Provenance is resolved from trusted discovery context (known roots or the
    user-managed trust file). An explicit ``provenance`` fixes every discovered
    skill to that trusted class. Metadata in ``SKILL.md`` is descriptive only.
    """
    skills: dict[str, Skill] = {}
    if not skills_dir.is_dir():
        return skills
    effective_trust = load_trust_config() if trust is None and provenance is None else trust
    effective_roots = load_trust_roots() if trust_roots is None and provenance is None else trust_roots
    for child in sorted(skills_dir.iterdir()):
        if not child.is_dir() or not (child / "SKILL.md").is_file():
            continue
        try:
            skill = load_skill(
                child,
                provenance=provenance,
                workspace_root=workspace_root,
                trust=effective_trust,
                trust_roots=effective_roots,
            )
        except (FrontmatterError, OSError):
            continue
        skills[skill.name] = skill
    return skills
