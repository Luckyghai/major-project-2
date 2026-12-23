"""Closed Pydantic schema for structured LLM root-cause analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CATS = Literal[
    "service_crash",
    "db_unavailable",
    "memory_exhaustion",
    "cpu_saturation",
    "disk_full",
    "other",
]
ACTS = Literal[
    "restart_service",
    "scale_memory",
    "clear_cache",
    "rollback_release",
    "none",
]


class Hypothesis(BaseModel):
    category: CATS
    explanation: str
    evidence_line_ids: list[int]
    kb_refs: list[str]
    confidence: float = Field(ge=0.0, le=1.0)


class FixAction(BaseModel):
    action_id: ACTS
    target: str
    reason: str


class RCAResult(BaseModel):
    hypotheses: list[Hypothesis] = Field(min_length=1, max_length=3)
    fix_actions: list[FixAction]
