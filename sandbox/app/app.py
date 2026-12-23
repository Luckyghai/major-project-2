"""Demo Flask + PostgreSQL application for reproducible sandbox fault injection."""

from __future__ import annotations

import logging
import threading
import time

import psycopg2
from flask import Flask

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s app: %(message)s")
log = logging.getLogger("app")
app = Flask(__name__)
LEAK: list[bytearray] = []


def db():
    return psycopg2.connect(
        host="db",
        dbname="shop",
        user="postgres",
        password="pw",
        connect_timeout=2,
    )


@app.route("/health")
def health():
    try:
        db().close()
        return "ok"
    except Exception as exc:
        log.error("health check failed: %s", exc)
        return "db down", 500


@app.route("/work")
def work():
    t = time.time()
    try:
        conn = db()
        cur = conn.cursor()
        cur.execute("select 1")
        conn.close()
    except Exception as exc:
        log.error("could not connect to database: %s", exc)
        return "error", 500
    ms = (time.time() - t) * 1000
    if ms > 1000:
        log.warning("slow request took %d ms", ms)
    return "done"


@app.route("/leak")
def leak():
    LEAK.append(bytearray(10 * 1024 * 1024))
    return "leaked"


@app.route("/burn")
def burn():
    end = time.time() + 5
    while time.time() < end:
        pass
    return "burned"


@app.route("/fill")
def fill():
    try:
        with open("/tmp/cache/f%d" % time.time_ns(), "wb") as f:
            f.write(b"0" * 8 * 1024 * 1024)
        return "filled"
    except OSError as exc:
        log.error("write failed: %s", exc)
        return "disk full", 500


def rss_mb() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) // 1024
    except Exception:
        return 0
    return 0


def limit_mb() -> int:
    try:
        with open("/sys/fs/cgroup/memory.max", encoding="utf-8") as f:
            v = f.read().strip()
        return 0 if v == "max" else int(v) // (1024 * 1024)
    except Exception:
        return 0


def monitor() -> None:
    while True:
        r, lim = rss_mb(), limit_mb()
        log.info("rss_mb=%d limit_mb=%d", r, lim)
        if lim and r > 0.8 * lim:
            log.warning("memory usage high: rss_mb=%d limit_mb=%d", r, lim)
        time.sleep(5)


if __name__ == "__main__":
    threading.Thread(target=monitor, daemon=True).start()
    app.run(host="0.0.0.0", port=8000, threaded=True)
