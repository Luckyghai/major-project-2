"""Post-healing health check verification for the sandbox service."""

from __future__ import annotations

import time
import urllib.request


def healthy(url: str = "http://localhost:8000/health") -> bool:
    """Return True if the sandbox /health endpoint responds with HTTP 200."""
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def verify(timeout: int = 60, need: int = 3, url: str = "http://localhost:8000/health") -> bool:
    """Verify service health returns 200 `need` consecutive times within `timeout` seconds."""
    t0, ok = time.time(), 0
    while time.time() - t0 < timeout:
        ok = ok + 1 if healthy(url) else 0
        if ok >= need:
            return True
        time.sleep(2)
    return False
