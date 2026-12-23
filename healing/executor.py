"""Allowlisted Docker SDK action executor with JSONL audit logging."""

from __future__ import annotations

import json
import pathlib
import time


def _c(name: str):
    try:
        import docker
    except ImportError as exc:
        raise ImportError("docker package is required; run `pip install docker`.") from exc
    client = docker.from_env()
    return client.containers.get(f"sandbox-{name}-1")


def restart_service(target: str, dry: bool) -> None:
    if not dry:
        _c(target).restart(timeout=10)


def scale_memory(target: str, dry: bool) -> None:
    if not dry:
        _c(target).update(mem_limit="512m", memswap_limit="512m")


def clear_cache(target: str, dry: bool) -> None:
    if not dry:
        _c(target).exec_run(["sh", "-c", "rm -rf /tmp/cache/*"])


ACTIONS = {
    "restart_service": restart_service,
    "scale_memory": scale_memory,
    "clear_cache": clear_cache,
}


def execute(actions, dry: bool = False, audit: str = "data/audit.jsonl") -> None:
    """Execute allowlisted healing actions and record each action to the audit log."""
    for a in actions:
        if a.action_id not in ACTIONS:
            raise NotImplementedError(f"Action {a.action_id!r} is not implemented for execution")

    audit_path = pathlib.Path(audit)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    for a in actions:
        ACTIONS[a.action_id](a.target, dry)
        with open(audit_path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "action": a.action_id,
                        "target": a.target,
                        "dry": dry,
                    }
                )
                + "\n"
            )
