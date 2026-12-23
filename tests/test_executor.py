"""Unit tests for dry-run executor and audit trail logging."""

import json

from healing.executor import execute
from rca.schema import FixAction


def test_executor_dry_run_writes_audit_without_docker(tmp_path):
    audit_file = tmp_path / "audit.jsonl"
    actions = [
        FixAction(action_id="restart_service", target="app", reason="recover app"),
        FixAction(action_id="clear_cache", target="app", reason="free tmpfs"),
    ]
    execute(actions, dry=True, audit=str(audit_file))

    lines = audit_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert records[0]["action"] == "restart_service"
    assert records[0]["target"] == "app"
    assert records[0]["dry"] is True
    assert records[1]["action"] == "clear_cache"
    assert records[1]["dry"] is True
