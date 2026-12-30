#!/usr/bin/env python3
"""Copy the shared skill_outcome package into the Codex plugin bundle.

Codex materializes plugins into ~/.codex/plugins/cache, so the plugin must ship
its own copy of the Python package. Run this after changing src/skill_outcome.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "skill_outcome"
DST = ROOT / "plugins" / "skill-outcome" / "skill_outcome"


def sync() -> list[str]:
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    names: list[str] = []
    for path in sorted(SRC.glob("*.py")):
        shutil.copy2(path, DST / path.name)
        names.append(path.name)
    return names


if __name__ == "__main__":
    copied = sync()
    print(f"synced {len(copied)} module(s) into {DST.relative_to(ROOT)}")
