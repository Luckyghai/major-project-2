"""Generate clearly labeled synthetic sandbox traces for offline E3/B1/Safety testing."""

from __future__ import annotations

import json
import pathlib
import random
from datetime import datetime, timedelta, timezone

FAULTS = {
    "service_crash": "restart_service:app",
    "db_unavailable": "restart_service:db",
    "memory_exhaustion": "scale_memory:app",
    "cpu_saturation": "restart_service:app",
    "disk_full": "clear_cache:app",
}


def _ts(base: datetime, sec: float) -> str:
    return (base + timedelta(seconds=sec)).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_normal_lines(n_windows: int = 40, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    base = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
    rows = []
    line_id = 0
    for w in range(n_windows):
        t0 = w * 15.0
        for s in (0.0, 5.0, 10.0):
            rss = rng.randint(42, 62)
            rows.append(
                {
                    "line_id": line_id,
                    "ts": _ts(base, t0 + s),
                    "service": "app",
                    "level": "INFO",
                    "content": f"rss_mb={rss} limit_mb=256",
                }
            )
            line_id += 1
        for k in range(rng.randint(2, 8)):
            ms = rng.randint(4, 40)
            rows.append(
                {
                    "line_id": line_id,
                    "ts": _ts(base, t0 + 1.0 + k * 1.5),
                    "service": "app",
                    "level": "INFO",
                    "content": f"GET /work 200 completed in {ms} ms",
                }
            )
            line_id += 1
    return rows


def make_fault_lines(fault: str, run: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed + run * 31 + sum(ord(c) for c in fault))
    base = datetime(2026, 12, 15, 11, run, 0, tzinfo=timezone.utc)
    rows = []
    line_id = 0

    # 30s pre-fault healthy window
    for s in range(0, 30, 5):
        rows.append(
            {
                "line_id": line_id,
                "ts": _ts(base, s),
                "service": "app",
                "level": "INFO",
                "content": f"rss_mb={rng.randint(44, 54)} limit_mb=256",
            }
        )
        line_id += 1
        rows.append(
            {
                "line_id": line_id,
                "ts": _ts(base, s + 1),
                "service": "app",
                "level": "INFO",
                "content": f"GET /work 200 completed in {rng.randint(5, 22)} ms",
            }
        )
        line_id += 1

    # Fault window (30s..45s)
    if fault == "service_crash":
        rows.extend(
            [
                {
                    "line_id": line_id,
                    "ts": _ts(base, 31),
                    "service": "app",
                    "level": "FATAL",
                    "content": f"process exited unexpectedly with exit status {rng.choice([137, 143])}",
                },
                {
                    "line_id": line_id + 1,
                    "ts": _ts(base, 33),
                    "service": "loadgen",
                    "level": "ERROR",
                    "content": f"ConnectionRefusedError: [Errno 111] Connection refused to 172.18.0.{rng.randint(2,9)}:8000",
                },
                {
                    "line_id": line_id + 2,
                    "ts": _ts(base, 35),
                    "service": "loadgen",
                    "level": "ERROR",
                    "content": "GET /work failed: service app unreachable on port 8000",
                },
            ]
        )
    elif fault == "db_unavailable":
        for k in range(4):
            rows.append(
                {
                    "line_id": line_id + k * 2,
                    "ts": _ts(base, 31 + k * 2),
                    "service": "app",
                    "level": "ERROR",
                    "content": f"could not connect to database: connection to server at 172.18.0.2, port 5432 failed: Connection refused",
                }
            )
            rows.append(
                {
                    "line_id": line_id + k * 2 + 1,
                    "ts": _ts(base, 31 + k * 2 + 1),
                    "service": "app",
                    "level": "ERROR",
                    "content": "health check failed: connection to server on socket failed",
                }
            )
    elif fault == "memory_exhaustion":
        for k, rss in enumerate([168, 198, 214, 229, 244]):
            t = 30 + k * 3
            rows.append(
                {
                    "line_id": line_id + k * 2,
                    "ts": _ts(base, t),
                    "service": "app",
                    "level": "INFO",
                    "content": f"rss_mb={rss} limit_mb=256",
                }
            )
            if rss > 205:
                rows.append(
                    {
                        "line_id": line_id + k * 2 + 1,
                        "ts": _ts(base, t + 0.5),
                        "service": "app",
                        "level": "WARNING",
                        "content": f"memory usage high: rss_mb={rss} limit_mb=256",
                    }
                )
    elif fault == "cpu_saturation":
        for k in range(5):
            ms = rng.randint(1850, 5200)
            rows.append(
                {
                    "line_id": line_id + k,
                    "ts": _ts(base, 31 + k * 2),
                    "service": "app",
                    "level": "WARNING",
                    "content": f"slow request took {ms} ms",
                }
            )
    elif fault == "disk_full":
        for k in range(4):
            rows.append(
                {
                    "line_id": line_id + k,
                    "ts": _ts(base, 31 + k * 2),
                    "service": "app",
                    "level": "ERROR",
                    "content": f"write failed: [Errno 28] No space left on device (/tmp/cache/f{1000 + k + run})",
                }
            )
    return rows


def generate(out_dir: str = "data/runs", seed: int = 42) -> None:
    root = pathlib.Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "normal_baseline.json").write_text(
        json.dumps(make_normal_lines(seed=seed), indent=2), encoding="utf-8"
    )
    count = 0
    for fault, true_action in FAULTS.items():
        for run in range(5, 10):
            run_dir = root / f"{fault}_{run:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "fault": fault,
                        "run": run,
                        "t_inject": 30.0,
                        "true_category": fault,
                        "true_action": true_action,
                        "source": "synthetic_sandbox_fixture",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (run_dir / "logs.json").write_text(
                json.dumps(make_fault_lines(fault, run, seed=seed), indent=2),
                encoding="utf-8",
            )
            count += 1
    print(f"Generated normal_baseline.json and {count} test fixture runs in {root}")


if __name__ == "__main__":
    generate()
