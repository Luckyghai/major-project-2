"""Structured LLM RCA client with evidence-ID validation, retry, and escalation."""

from __future__ import annotations

from typing import Callable

from rca.prompts import SYSTEM, user_prompt
from rca.schema import RCAResult


class Escalate(Exception):
    """Raised when LLM output fails schema or citation validation after retries."""


def evidence_ok(res: RCAResult, ctx: dict) -> bool:
    """Verify every hypothesis cites non-empty line IDs present in ctx['evidence_lines']."""
    ids = {e["line_id"] for e in ctx["evidence_lines"]}
    return all(
        bool(h.evidence_line_ids) and set(h.evidence_line_ids) <= ids
        for h in res.hypotheses
    )


def _default_chat(**kwargs):
    try:
        import ollama
    except ImportError as exc:
        raise ImportError("ollama package is required; run `pip install ollama`.") from exc
    return ollama.chat(**kwargs)


def run_llm(
    ctx: dict,
    hits: list[tuple[dict, float]],
    cfg: dict,
    retries: int = 1,
    chat_fn: Callable | None = None,
) -> RCAResult:
    """Call Ollama structured JSON generation and validate cited evidence IDs."""
    chat = chat_fn or _default_chat
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt(ctx, hits)},
    ]
    for _ in range(retries + 1):
        response = chat(
            model=cfg["model"],
            messages=msgs,
            format=RCAResult.model_json_schema(),
            options={
                "temperature": cfg.get("temperature", 0),
                "seed": cfg.get("seed", 42),
                "num_ctx": cfg.get("num_ctx", 8192),
            },
        )
        text = response["message"]["content"]
        try:
            res = RCAResult.model_validate_json(text)
            if res.hypotheses and evidence_ok(res, ctx):
                return res
            err = "evidence_line_ids must be non-empty and come from the evidence list."
        except Exception as exc:
            err = str(exc)[:300]
        msgs += [
            {"role": "assistant", "content": text},
            {"role": "user", "content": "Invalid: " + err + " Try again."},
        ]
    raise Escalate("LLM output failed validation")
