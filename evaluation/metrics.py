"""Evaluation metrics for retrieval, RCA top-k accuracy, recovery, and safety."""

from __future__ import annotations


def topk(results: dict, truth: dict, k: int) -> float:
    """Compute Top-k root-cause category accuracy over incident runs."""
    if not results:
        return 0.0
    hit = sum(
        truth[i] in [h.category for h in r.hypotheses[:k]]
        for i, r in results.items()
    )
    return hit / len(results)


def recall_at_k(retrieved: dict[str, list[tuple[dict, float]]], truth: dict[str, str], k: int = 3) -> float:
    """Compute share of incidents where >=1 retrieved KB record matches true category."""
    if not retrieved:
        return 0.0
    hits = sum(
        any(doc.get("root_cause_category") == truth[run_id] for doc, _ in items[:k])
        for run_id, items in retrieved.items()
    )
    return hits / len(retrieved)
