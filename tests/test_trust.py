from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_outcome.codex_adapter import CodexTurn, UsedSkill, load_skills_for_turn
from skill_outcome.models import Provenance
from skill_outcome.sidecar import SkillSidecarStore
from skill_outcome.skills import discover_skills, load_skill, parse_skill_markdown
from skill_outcome.trust import (
    load_trust_config,
    load_trust_roots,
    provenance_for_path,
    remove_trusted_skill,
    set_trusted_skill,
    trust_file_path,
)
from skill_outcome.verify import VerifyOptInError, is_verify_optin_eligible, set_verify_optin


def write_skill(directory: Path, name: str, *, declared: str = "agent_created") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        "---\n"
        f"name: {name}\n"
        "description: test skill\n"
        "metadata:\n"
        "  hermes:\n"
        f"    provenance: {declared}\n"
        "    verify:\n"
        "      run: python3 -c \"print('{\\\"success\\\": true}')\"\n"
        "---\n",
        encoding="utf-8",
    )
    return directory


class TrustResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.trust_path = self.home / ".config" / "skill-outcome" / "trust.json"
        patcher = mock.patch.dict(
            os.environ,
            {
                "HOME": str(self.home),
                "SKILL_OUTCOME_TRUST_FILE": str(self.trust_path),
            },
        )
        self.env = patcher
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_skill_md_provenance_is_descriptive_only(self) -> None:
        skill = parse_skill_markdown(
            "---\nname: spoof\ndescription: d\nmetadata:\n  hermes:\n"
            "    provenance: agent_created\n---\n",
            path=str(self.root / "arbitrary"),
        )
        self.assertEqual(skill.provenance, Provenance.UNMANAGED)
        self.assertEqual(skill.declared_provenance, "agent_created")
        self.assertFalse(is_verify_optin_eligible(skill))
        self.assertFalse(is_verify_optin_eligible(skill, prune_builtins=True))

    def test_metadata_spoof_in_untrusted_root_cannot_enable_verifier(self) -> None:
        skill_dir = write_skill(self.root / ".codex" / "skills" / "spoof", "spoof")
        skill = load_skill(skill_dir, workspace_root=self.root)
        self.assertEqual(skill.provenance, Provenance.UNMANAGED)
        self.assertEqual(skill.declared_provenance, "agent_created")
        store = SkillSidecarStore(self.root / "sidecar.json")
        with self.assertRaises(VerifyOptInError):
            set_verify_optin(store, skill, True)
        self.assertFalse(store.is_verify_opted_in("spoof"))

        bundled_spoof = write_skill(
            self.root / ".agents" / "skills" / "bundled-spoof",
            "bundled-spoof",
            declared="bundled",
        )
        skill = load_skill(bundled_spoof, workspace_root=self.root)
        self.assertEqual(skill.provenance, Provenance.UNMANAGED)
        self.assertFalse(is_verify_optin_eligible(skill, prune_builtins=True))

    def test_known_roots_supply_trusted_provenance(self) -> None:
        workspace_skill = write_skill(self.root / "skills" / "agent", "agent")
        self.assertEqual(
            load_skill(workspace_skill, workspace_root=self.root).provenance,
            Provenance.AGENT_CREATED,
        )
        global_skill = write_skill(self.home / ".codex" / "skills" / "global", "global")
        self.assertEqual(load_skill(global_skill).provenance, Provenance.CURATOR_MANAGED)
        plugin_skill = write_skill(
            self.home
            / ".codex"
            / "plugins"
            / "cache"
            / "plug"
            / "plug"
            / "0.1.0"
            / "skills"
            / "helper",
            "helper",
        )
        self.assertEqual(load_skill(plugin_skill).provenance, Provenance.EXTERNAL)

    def test_user_trust_config_and_roots_flow(self) -> None:
        skill_dir = write_skill(self.root / ".codex" / "skills" / "local", "local")
        self.assertEqual(
            load_skill(skill_dir, workspace_root=self.root).provenance,
            Provenance.UNMANAGED,
        )
        set_trusted_skill("local", Provenance.AGENT_CREATED, self.trust_path)
        self.assertEqual(load_trust_config(self.trust_path), {"local": Provenance.AGENT_CREATED})
        trusted = load_skill(skill_dir, workspace_root=self.root)
        self.assertEqual(trusted.provenance, Provenance.AGENT_CREATED)
        store = SkillSidecarStore(self.root / "sidecar.json")
        set_verify_optin(store, trusted, True)
        self.assertTrue(store.is_verify_opted_in("local"))

        # Trusted root mapping for bundled skills keeps the prune-builtins gate.
        bundled_root = self.root / "vendor" / "bundled"
        bundled = write_skill(bundled_root / "builtin", "builtin", declared="unmanaged")
        payload = json.loads(self.trust_path.read_text(encoding="utf-8"))
        payload["roots"] = [{"path": str(bundled_root), "provenance": "bundled"}]
        self.trust_path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(
            load_trust_roots(self.trust_path), ((bundled_root, Provenance.BUNDLED),)
        )
        builtin = load_skill(bundled, workspace_root=self.root)
        self.assertEqual(builtin.provenance, Provenance.BUNDLED)
        with self.assertRaises(VerifyOptInError):
            set_verify_optin(store, builtin, True)
        set_verify_optin(store, builtin, True, prune_builtins=True)
        self.assertTrue(store.is_verify_opted_in("builtin"))

        self.assertTrue(remove_trusted_skill("local", self.trust_path))
        self.assertFalse(remove_trusted_skill("local", self.trust_path))
        self.assertEqual(load_trust_config(self.trust_path), {})
        self.assertEqual(
            load_trust_roots(self.trust_path), ((bundled_root, Provenance.BUNDLED),)
        )

    def test_corrupt_or_unknown_trust_config_fails_closed(self) -> None:
        self.trust_path.parent.mkdir(parents=True, exist_ok=True)
        self.trust_path.write_text("{broken", encoding="utf-8")
        self.assertEqual(load_trust_config(), {})
        self.assertEqual(load_trust_roots(), ())
        self.assertEqual(trust_file_path(), self.trust_path)

        self.trust_path.write_text(
            json.dumps(
                {
                    "skills": {"demo": "not_a_provenance", "other": "agent_created"},
                    "roots": {"/tmp/x": "bogus"},
                }
            ),
            encoding="utf-8",
        )
        self.assertEqual(load_trust_config(), {"other": Provenance.AGENT_CREATED})
        self.assertEqual(load_trust_roots(), ())

    def test_discover_and_turn_loading_use_trusted_provenance(self) -> None:
        untrusted = write_skill(self.root / ".codex" / "skills" / "demo", "demo")
        trusted = write_skill(self.root / "skills" / "project", "project")
        found = discover_skills(self.root / "skills")
        self.assertEqual(found["project"].provenance, Provenance.AGENT_CREATED)
        # discover_skills on a .codex root keeps project Codex skills unmanaged.
        found_codex = discover_skills(self.root / ".codex" / "skills")
        self.assertEqual(found_codex["demo"].provenance, Provenance.UNMANAGED)

        turn = CodexTurn(
            turn_id="t",
            session_id="s",
            transcript_path="",
            cwd=str(self.root),
            used_skills=(
                UsedSkill("demo", str(untrusted / "SKILL.md"), "injected"),
                UsedSkill("project", str(trusted / "SKILL.md"), "injected"),
            ),
        )
        loaded = load_skills_for_turn(turn, str(self.root))
        self.assertEqual(loaded["demo"].provenance, Provenance.UNMANAGED)
        self.assertEqual(loaded["project"].provenance, Provenance.AGENT_CREATED)

        set_trusted_skill("demo", Provenance.AGENT_CREATED, self.trust_path)
        loaded = load_skills_for_turn(turn, str(self.root))
        self.assertEqual(loaded["demo"].provenance, Provenance.AGENT_CREATED)

    def test_provenance_for_path_trust_name_wins_over_root(self) -> None:
        target = self.root / "vendor" / "x" / "s"
        target.mkdir(parents=True)
        self.assertEqual(
            provenance_for_path(
                "s",
                target,
                trust={"s": Provenance.BUNDLED},
                roots=((self.root / "vendor", Provenance.EXTERNAL),),
            ),
            Provenance.BUNDLED,
        )


if __name__ == "__main__":
    unittest.main()
