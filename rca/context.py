"""Incident context bundle builder using template surprise and severity filtering."""

from __future__ import annotations

import json
import math

import pandas as pd

SEVERE = ["ERROR", "WARN", "WARNING", "FATAL", "CRITICAL"]


def compute_baseline(normal_df: pd.DataFrame) -> dict[int, float]:
    """Compute normal template frequency distribution from parsed healthy logs."""
    if normal_df.empty:
        return {}
    return normal_df["template_id"].value_counts(normalize=True).to_dict()


def build_context(
    win: pd.DataFrame,
    baseline: dict[int, float],
    cfg: dict,
    incident_id: str,
    score: float,
) -> dict:
    """Compress an anomalous window into a bounded <=12KB JSON incident bundle."""
    if win.empty:
        return {
            "incident_id": incident_id,
            "anomaly_score": round(float(score), 3),
            "window": {"start": "", "end": "", "n_lines": 0},
            "top_templates": [],
            "evidence_lines": [],
        }

    n = len(win)
    t = win.groupby(["template_id", "template"]).size().rename("count").reset_index()
    t["surprise"] = [
        math.log(((c / n) + 1e-6) / (baseline.get(i, 0.0) + 1e-6))
        for i, c in zip(t["template_id"], t["count"])
    ]
    top = t.sort_values("surprise", ascending=False).head(cfg["top_templates"])

    sev = win[win["level"].isin(SEVERE)]
    rare = win[win["template_id"].isin(top["template_id"])]
    ev = (
        pd.concat([sev, rare])
        .drop_duplicates("line_id")
        .sort_values("line_id")
        .head(cfg["max_lines"])
    )

    max_chars = cfg["max_line_chars"]
    ctx = {
        "incident_id": incident_id,
        "anomaly_score": round(float(score), 3),
        "window": {
            "start": str(win["ts"].iloc[0]),
            "end": str(win["ts"].iloc[-1]),
            "n_lines": n,
        },
        "top_templates": [
            {
                "template_id": int(r["template_id"]),
                "template": str(r["template"]),
                "count": int(r["count"]),
                "surprise": round(float(r["surprise"]), 2),
            }
            for _, r in top.iterrows()
        ],
        "evidence_lines": [
            {
                "line_id": int(r["line_id"]),
                "ts": str(r["ts"]),
                "level": str(r["level"]),
                "text": str(r["content"])[:max_chars],
            }
            for _, r in ev.iterrows()
        ],
    }
    while len(json.dumps(ctx)) > 12000 and len(ctx["evidence_lines"]) > 5:
        ctx["evidence_lines"].pop()
    return ctx
