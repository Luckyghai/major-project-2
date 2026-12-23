"""Unit tests for LLM output validation, citation retry, and escalation."""

import json

import pytest

from rca.llm import Escalate, run_llm


def _ctx():
    return {
        "incident_id": "INC-TEST",
        "anomaly_score": 0.85,
        "window": {"start": "t0", "end": "t1", "n_lines": 2},
        "top_templates": [{"template_id": 1, "template": "db down", "count": 2, "surprise": 5.0}],
        "evidence_lines": [
            {"line_id": 10, "ts": "t0", "level": "ERROR", "text": "could not connect to database"},
            {"line_id": 11, "ts": "t1", "level": "ERROR", "text": "health check failed"},
        ],
    }


def _cfg():
    return {"model": "qwen2.5:7b-instruct", "temperature": 0, "seed": 42, "num_ctx": 8192}


def _resp(cited_ids):
    payload = {
        "hypotheses": [
            {
                "category": "db_unavailable",
                "explanation": "Database unreachable",
                "evidence_line_ids": cited_ids,
                "kb_refs": ["KB-001"],
                "confidence": 0.9,
            }
        ],
        "fix_actions": [
            {"action_id": "restart_service", "target": "db", "reason": "Recover DB"}
        ],
    }
    return {"message": {"content": json.dumps(payload)}}


def test_nonexistent_line_id_triggers_retry_then_escalate():
    calls = []

    def fake_chat(**kwargs):
        calls.append(kwargs)
        return _resp([9999])

    with pytest.raises(Escalate):
        run_llm(_ctx(), [], _cfg(), retries=1, chat_fn=fake_chat)
    assert len(calls) == 2


def test_nonexistent_line_id_recovers_on_retry():
    responses = [_resp([9999]), _resp([10])]

    def fake_chat(**_kwargs):
        return responses.pop(0)

    res = run_llm(_ctx(), [], _cfg(), retries=1, chat_fn=fake_chat)
    assert res.hypotheses[0].evidence_line_ids == [10]
