"""Docker Compose log collector for sandbox incidents."""

from __future__ import annotations

import re
import subprocess

LINE = re.compile(r"^(\S+)\s+\|\s+(\S+)\s+(.*)$")
LEVEL = re.compile(r"\b(DEBUG|INFO|WARNING|WARN|ERROR|FATAL|LOG|CRITICAL)\b")


def collect(since: str = "2m", compose_file: str = "sandbox/docker-compose.yml") -> list[dict]:
    """Collect and structure recent logs from the Docker Compose sandbox."""
    out = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            compose_file,
            "logs",
            "--no-color",
            "--timestamps",
            "--since",
            since,
        ],
        capture_output=True,
        text=True,
    ).stdout
    rows = []
    for i, line in enumerate(out.splitlines()):
        m = LINE.match(line)
        if not m:
            continue
        svc, ts, rest = m.groups()
        lv = LEVEL.search(rest)
        rows.append(
            {
                "line_id": i,
                "ts": ts,
                "service": svc,
                "level": lv.group(1) if lv else "INFO",
                "content": rest,
            }
        )
    return rows
