"""CLI script to parse HDFS_v1 and BGL logs into Parquet files under data/processed/."""

from __future__ import annotations

import argparse
import pathlib

from ingest.readers import read_bgl, read_hdfs
from parsing.drain_parser import build_miner, parse
from pipeline.config import load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse Loghub datasets with two-pass Drain3.")
    parser.add_argument("--limit", type=int, default=200000, help="Max lines per file (0 for full)")
    args = parser.parse_args()
    limit = None if args.limit <= 0 else args.limit

    cfg = load_config()
    set_seed(cfg["seed"])
    raw = pathlib.Path("data/raw")
    proc = pathlib.Path("data/processed")
    proc.mkdir(parents=True, exist_ok=True)

    hdfs_path = raw / "HDFS.log"
    if hdfs_path.exists():
        miner = build_miner(**cfg["parsing"])
        df = parse(read_hdfs(str(hdfs_path), limit=limit), miner)
        out = proc / "hdfs_parsed.parquet"
        df.to_parquet(out, index=False)
        print(f"Wrote {len(df)} HDFS rows -> {out}")
    else:
        print(f"[skip] {hdfs_path} not found.")

    bgl_path = raw / "BGL.log"
    if bgl_path.exists():
        miner = build_miner(**cfg["parsing"])
        df = parse(read_bgl(str(bgl_path), limit=limit), miner)
        out = proc / "bgl_parsed.parquet"
        df.to_parquet(out, index=False)
        print(f"Wrote {len(df)} BGL rows -> {out}")
    else:
        print(f"[skip] {bgl_path} not found.")


if __name__ == "__main__":
    main()
