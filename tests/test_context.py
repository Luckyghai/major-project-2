"""Unit tests for incident context bundle bounds and surprise ordering."""

import json

import pandas as pd

from rca.context import build_context


def test_context_bounds_lines_and_characters():
    rows = []
    for i in range(60):
        rows.append(
            {
                "line_id": i,
                "ts": f"2026-01-01T00:00:{i:02d}Z",
                "level": "ERROR" if i % 2 == 0 else "INFO",
                "template_id": 99 if i < 5 else 1,
                "template": "could not connect to db" if i < 5 else "heartbeat ok",
                "content": ("X" * 500) + f" line={i}",
            }
        )
    win = pd.DataFrame(rows)
    baseline = {1: 0.99}
    cfg = {"max_lines": 30, "max_line_chars": 200, "top_templates": 8}

    ctx = build_context(win, baseline, cfg, "INC-1", 0.91234)
    assert ctx["incident_id"] == "INC-1"
    assert len(ctx["evidence_lines"]) <= 30
    assert all(len(e["text"]) <= 200 for e in ctx["evidence_lines"])
    assert len(json.dumps(ctx)) < 12000
    assert ctx["top_templates"][0]["template_id"] == 99
