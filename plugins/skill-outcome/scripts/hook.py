#!/usr/bin/env python3
"""Codex plugin hook entrypoint: bootstrap the bundled skill_outcome package."""

from __future__ import annotations

import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from skill_outcome.codex_hook import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
