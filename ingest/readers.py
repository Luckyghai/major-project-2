"""Log readers for HDFS, BGL, and sandbox datasets."""

from __future__ import annotations

import re
from typing import Iterator

HDFS_RE = re.compile(r"^(\d{6}) (\d{6}) (\d+) (\w+) ([\w.$]+): (.*)$")
BLK_RE = re.compile(r"blk_-?\d+")


def read_hdfs(path: str, limit: int | None = None) -> Iterator[dict]:
    """Yield parsed metadata dicts for each valid line in an HDFS log file."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            m = HDFS_RE.match(line.rstrip("\r\n"))
            if not m:
                continue
            date, time_str, _pid, level, comp, content = m.groups()
            blk = BLK_RE.findall(content)
            yield {
                "line_id": i,
                "ts": f"{date} {time_str}",
                "level": level,
                "comp": comp,
                "content": content,
                "block": blk[0] if blk else None,
            }


def read_bgl(path: str, limit: int | None = None) -> Iterator[dict]:
    """Yield parsed metadata dicts for each valid line in a BGL log file."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            p = line.rstrip("\r\n").split(" ", 9)
            if len(p) < 10:
                continue
            yield {
                "line_id": i,
                "ts": p[4],
                "level": p[8],
                "comp": p[7],
                "content": p[9],
                "is_anomaly": p[0] != "-",
            }
