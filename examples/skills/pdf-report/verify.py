#!/usr/bin/env python3
"""Mechanical verifier for the example pdf-report skill."""

import json
import pathlib

output = pathlib.Path("output.txt")
if output.is_file() and "DONE" in output.read_text(encoding="utf-8"):
    print(json.dumps({"success": True, "reason": "output.txt contains DONE marker"}))
else:
    print(json.dumps({"success": False, "reason": "output.txt missing DONE marker"}))
