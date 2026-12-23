"""Regex-based masking of variable log tokens prior to template mining."""

from __future__ import annotations

import re

MASKS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"\d+\.\d+\.\d+\.\d+(?::\d+)?"), "<IP>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"(?<![\w<])/[\w./-]+"), "<PATH>"),
    (re.compile(r"\b\d+\b"), "<NUM>"),
]


def mask(msg: str) -> str:
    """Replace variable identifiers (blocks, IPs, hex, paths, numbers) with placeholders."""
    for rx, tok in MASKS:
        msg = rx.sub(tok, msg)
    return msg
