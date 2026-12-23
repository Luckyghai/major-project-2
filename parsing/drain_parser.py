"""Two-pass unsupervised log template mining using Drain3."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from parsing.mask import mask


def build_miner(sim_th: float = 0.4, depth: int = 4, max_children: int = 100):
    """Instantiate a Drain3 TemplateMiner with the requested hyperparameters."""
    try:
        from drain3 import TemplateMiner
        from drain3.template_miner_config import TemplateMinerConfig
    except ImportError as exc:
        raise ImportError("drain3 is required for log parsing; run `pip install drain3`.") from exc

    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth
    cfg.drain_max_children = max_children
    cfg.profiling_enabled = False
    return TemplateMiner(config=cfg)


def parse(rows: Iterable[dict], miner) -> pd.DataFrame:
    """Run two-pass Drain parsing so all lines receive final merged template IDs."""
    row_list = list(rows)
    masked = [mask(r["content"]) for r in row_list]

    # Pass 1: learn templates without using labels
    for msg in masked:
        miner.add_log_message(msg)

    # Pass 2: assign final merged template ID to every line
    out = []
    for r, msg in zip(row_list, masked):
        cluster = miner.match(msg)
        out.append(
            {
                **r,
                "template_id": cluster.cluster_id if cluster else -1,
                "template": cluster.get_template() if cluster else "<UNSEEN>",
            }
        )
    return pd.DataFrame(out)
