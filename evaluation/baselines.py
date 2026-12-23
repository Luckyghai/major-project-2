"""Rule-based RCA baseline (B1) for comparison against retrieval-augmented LLM RCA."""

from __future__ import annotations

RULES = [
    ("disk_full", ["no space left on device"]),
    ("db_unavailable", ["could not connect to database", "connection refused"]),
    ("memory_exhaustion", ["memory usage high"]),
    ("cpu_saturation", ["slow request"]),
]


def rule_rca(ctx: dict) -> list[str]:
    """Classify an incident context bundle using keyword heuristics."""
    text = " ".join(e["text"].lower() for e in ctx.get("evidence_lines", []))
    for cat, keys in RULES:
        if any(k in text for k in keys):
            return [cat]
    return ["service_crash"]
