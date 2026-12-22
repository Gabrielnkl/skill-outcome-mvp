---
name: pdf-report
description: Generate a PDF report and mechanically verify the output.
metadata:
  hermes:
    provenance: agent_created
    verify:
      run: python3 verify.py
      applicability_check: test -f output.txt
      timeout_seconds: 10
---

# PDF Report

Generate `output.txt` in this skill directory, ending with a `DONE` marker.
The opt-in verifier checks that marker after the turn.
