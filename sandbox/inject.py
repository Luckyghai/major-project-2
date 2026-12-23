"""Fault injection script for the five labeled sandbox incident scenarios."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import threading
import time
import urllib.request


def sh(*args: str) -> None:
    subprocess.run(args, check=False)


def hit(path: str, n: int = 1, gap: float = 1.0) -> None:
    for _ in range(n):
        try:
            urllib.request.urlopen("http://localhost:8000" + path, timeout=15)
        except Exception:
            pass
        time.sleep(gap)


def cpu() -> None:
    threads = [threading.Thread(target=hit, args=("/burn", 4, 0)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


FAULTS = {
    "service_crash": (lambda: sh("docker", "kill", "sandbox-app-1"), "restart_service:app"),
    "db_unavailable": (lambda: sh("docker", "stop", "sandbox-db-1"), "restart_service:db"),
    "memory_exhaustion": (lambda: hit("/leak", 18, 1.0), "scale_memory:app"),
    "cpu_saturation": (cpu, "restart_service:app"),
    "disk_full": (lambda: hit("/fill", 10, 0.5), "clear_cache:app"),
}


if __name__ == "__main__":
    fault, run = sys.argv[1], int(sys.argv[2])
    out = pathlib.Path("data/runs/%s_%02d" % (fault, run))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    FAULTS[fault][0]()
    (out / "meta.json").write_text(
        json.dumps(
            {
                "fault": fault,
                "run": run,
                "t_inject": t0,
                "true_category": fault,
                "true_action": FAULTS[fault][1],
            }
        ),
        encoding="utf-8",
    )
