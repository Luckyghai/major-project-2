"""Unit tests for closed Pydantic schema validation in rca/schema.py."""

import pytest
from pydantic import ValidationError

from rca.schema import RCAResult


def test_unknown_action_id_fails_validation():
    bad_payload = {
        "hypotheses": [
            {
                "category": "db_unavailable",
                "explanation": "Database refused connection",
                "evidence_line_ids": [1, 2],
                "kb_refs": ["KB-001"],
                "confidence": 0.9,
            }
        ],
        "fix_actions": [
            {
                "action_id": "rm_rf_root",
                "target": "db",
                "reason": "malicious action",
            }
        ],
    }
    with pytest.raises(ValidationError):
        RCAResult.model_validate(bad_payload)
