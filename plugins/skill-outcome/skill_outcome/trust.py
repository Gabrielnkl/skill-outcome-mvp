"""Trusted provenance resolution for skill discovery.

Provenance declared inside ``SKILL.md`` is descriptive metadata only. Verifier
eligibility comes from trusted discovery context: known local roots and an
optional user-managed trust file outside the workspace.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from .models import Provenance

TRUST_FILE_ENV = "SKILL_OUTCOME_TRUST_FILE"


def trust_file_path() -> Path:
    override = os.environ.get(TRUST_FILE_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "skill-outcome" / "trust.json"


def _parse_provenance(value: Any) -> Provenance | None:
    if not isinstance(value, str):
        return None
    try:
        return Provenance(value.strip().lower())
    except ValueError:
        return None


def _load_raw(path: Path | str | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else trust_file_path()
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def load_trust_config(path: Path | str | None = None) -> dict[str, Provenance]:
    """Load ``{"skills": {"<name>": "<provenance>"}}`` from the trust file.

    Missing/corrupt files and unknown provenance values are ignored (fail
    closed: no skill becomes eligible from a bad or absent config).
    """
    data = _load_raw(path)
    skills = data.get("skills")
    if not isinstance(skills, dict):
        return {}
    resolved: dict[str, Provenance] = {}
    for name, value in skills.items():
        if not isinstance(name, str):
            continue
        provenance = _parse_provenance(value)
        if provenance is not None:
            resolved[name] = provenance
    return resolved


def load_trust_roots(path: Path | str | None = None) -> tuple[tuple[Path, Provenance], ...]:
    """Load optional trusted root mappings from the trust file.

    Accepted shapes::

        {"roots": [{"path": "/opt/bundled", "provenance": "bundled"}]}
        {"roots": {"/opt/bundled": "bundled"}}
    """
    data = _load_raw(path)
    raw = data.get("roots")
    entries: list[tuple[Path, Provenance]] = []
    if isinstance(raw, dict):
        for root_path, value in raw.items():
            provenance = _parse_provenance(value)
            if isinstance(root_path, str) and provenance is not None:
                entries.append((Path(root_path).expanduser(), provenance))
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            root_path = item.get("path")
            provenance = _parse_provenance(item.get("provenance"))
            if isinstance(root_path, str) and provenance is not None:
                entries.append((Path(root_path).expanduser(), provenance))
    return tuple(entries)


def _write_raw(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".trust-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def set_trusted_skill(
    name: str,
    provenance: Provenance | str,
    path: Path | str | None = None,
) -> dict[str, Provenance]:
    """Record a user-managed trusted provenance entry for one skill name."""
    resolved = provenance if isinstance(provenance, Provenance) else Provenance(str(provenance))
    config_path = Path(path) if path is not None else trust_file_path()
    data = _load_raw(config_path)
    skills = data.get("skills")
    if not isinstance(skills, dict):
        skills = {}
        data["skills"] = skills
    skills[name] = resolved.value
    _write_raw(data, config_path)
    return load_trust_config(config_path)


def remove_trusted_skill(
    name: str,
    path: Path | str | None = None,
) -> bool:
    config_path = Path(path) if path is not None else trust_file_path()
    data = _load_raw(config_path)
    skills = data.get("skills")
    if not isinstance(skills, dict) or name not in skills:
        return False
    del skills[name]
    _write_raw(data, config_path)
    return True


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _skill_dir(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate.parent if candidate.name == "SKILL.md" else candidate


def infer_workspace_root(skill_path: str | Path) -> Path | None:
    """Infer the workspace root for conventional skill directory layouts."""
    directory = Path(skill_path)
    if directory.name == "skills":
        if directory.parent.name in (".codex", ".agents"):
            return directory.parent.parent
        return directory.parent
    if directory.parent.name == "skills":
        skills_dir = directory.parent
        if skills_dir.parent.name in (".codex", ".agents"):
            return skills_dir.parent.parent
        return skills_dir.parent
    return None


def provenance_for_path(
    name: str,
    path: str | Path,
    *,
    workspace_root: str | Path | None = None,
    trust: Mapping[str, Provenance] | None = None,
    roots: tuple[tuple[Path, Provenance], ...] | None = None,
) -> Provenance:
    """Resolve a skill's trusted provenance from its path and user config.

    Trusted sources, in order:

    1. User-managed trust file entry for this skill name.
    2. User-managed trust file root mappings (longest matching root wins).
    3. Known user install roots: ``~/.codex/skills`` and ``~/.agents/skills``
       are ``curator_managed``; ``~/.codex/plugins/cache`` is ``external``.
    4. Known workspace roots: ``<workspace>/skills`` is ``agent_created``;
       project ``.codex/skills`` / ``.agents/skills`` are ``unmanaged``.
    5. Everything else is ``unmanaged``.

    ``SKILL.md`` metadata is never consulted here.
    """
    if trust is None:
        trust = load_trust_config()
    if name in trust:
        return trust[name]

    skill_dir = _skill_dir(path)
    configured_roots = load_trust_roots() if roots is None else roots
    for root_path, provenance in sorted(
        configured_roots, key=lambda item: len(str(item[0])), reverse=True
    ):
        if _is_under(skill_dir, root_path):
            return provenance

    home = Path.home()
    if _is_under(skill_dir, home / ".codex" / "skills") or _is_under(
        skill_dir, home / ".agents" / "skills"
    ):
        return Provenance.CURATOR_MANAGED
    if _is_under(skill_dir, home / ".codex" / "plugins" / "cache"):
        return Provenance.EXTERNAL

    if workspace_root is not None:
        workspace = Path(workspace_root)
        if _is_under(skill_dir, workspace / "skills"):
            return Provenance.AGENT_CREATED
        if _is_under(skill_dir, workspace / ".codex" / "skills") or _is_under(
            skill_dir, workspace / ".agents" / "skills"
        ):
            return Provenance.UNMANAGED
    else:
        inferred = infer_workspace_root(skill_dir)
        if inferred is not None and _is_under(skill_dir, inferred / "skills"):
            return Provenance.AGENT_CREATED
    return Provenance.UNMANAGED
