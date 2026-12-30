from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = ROOT / "plugins" / "skill-outcome"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "codex"


class PluginBundleTests(unittest.TestCase):
    def test_vendored_package_matches_src(self) -> None:
        src_dir = ROOT / "src" / "skill_outcome"
        vendor_dir = PLUGIN_ROOT / "skill_outcome"
        src_files = {p.name: p.read_bytes() for p in src_dir.glob("*.py")}
        vendor_files = {p.name: p.read_bytes() for p in vendor_dir.glob("*.py")}
        self.assertEqual(sorted(src_files), sorted(vendor_files))
        for name, content in src_files.items():
            self.assertEqual(
                vendor_files[name],
                content,
                f"{name} is stale in the plugin bundle; run scripts/sync_plugin.py",
            )

    def test_manifest_hooks_and_marketplace(self) -> None:
        manifest = json.loads(
            (PLUGIN_ROOT / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["name"], "skill-outcome")
        self.assertEqual(manifest["hooks"], "./hooks.json")
        hooks = json.loads((PLUGIN_ROOT / "hooks.json").read_text(encoding="utf-8"))
        events = hooks["hooks"]
        self.assertIn("Stop", events)
        self.assertIn("Interrupt", events)
        command = events["Stop"][0]["hooks"][0]["command"]
        self.assertIn("${PLUGIN_ROOT}/scripts/hook.py", command)

        marketplace = json.loads(
            (ROOT / ".agents" / "plugins" / "marketplace.json").read_text(encoding="utf-8")
        )
        source = marketplace["plugins"][0]["source"]
        plugin_dir = (ROOT / source["path"]).resolve()
        self.assertEqual(plugin_dir, PLUGIN_ROOT.resolve())

    def test_plugin_hook_worker_script_runs_with_bundled_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            workspace = tmp_path / "ws"
            workspace.mkdir()
            plugin_data = tmp_path / "data"
            payload_path = plugin_data / "pending" / "payload.json"
            payload_path.parent.mkdir(parents=True)
            payload = {
                "session_id": "sess",
                "turn_id": "11111111-1111-4111-8111-000000000001",
                "transcript_path": str(FIXTURES / "skill-turn.jsonl"),
                "cwd": str(workspace),
                "hook_event_name": "Stop",
            }
            payload_path.write_text(json.dumps(payload), encoding="utf-8")
            env = os.environ.copy()
            env["PLUGIN_DATA"] = str(plugin_data)
            env.pop("PYTHONPATH", None)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PLUGIN_ROOT / "scripts" / "hook.py"),
                    "--worker",
                    str(payload_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(payload_path.exists())
            sidecar = workspace / ".skill-outcome" / "sidecar.json"
            self.assertTrue(sidecar.is_file())
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(data["records"]["probe-skill"]["use_count"], 1)

    def test_stop_hook_spawns_detached_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            workspace = tmp_path / "ws"
            workspace.mkdir()
            plugin_data = tmp_path / "data"
            payload = {
                "session_id": "sess",
                "turn_id": "11111111-1111-4111-8111-000000000001",
                "transcript_path": str(FIXTURES / "skill-turn.jsonl"),
                "cwd": str(workspace),
                "hook_event_name": "Stop",
            }
            env = os.environ.copy()
            env["PLUGIN_DATA"] = str(plugin_data)
            env.pop("PYTHONPATH", None)
            proc = subprocess.run(
                [sys.executable, str(PLUGIN_ROOT / "scripts" / "hook.py")],
                input=json.dumps(payload),
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, "")
            sidecar = workspace / ".skill-outcome" / "sidecar.json"
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not sidecar.is_file():
                time.sleep(0.05)
            self.assertTrue(sidecar.is_file(), "detached worker did not write sidecar")
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(data["records"]["probe-skill"]["use_count"], 1)
            pending = list((plugin_data / "pending").glob("*.json"))
            self.assertEqual(pending, [])


if __name__ == "__main__":
    unittest.main()
