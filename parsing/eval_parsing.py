"""Parsing evaluation metrics (E1) on Loghub 2k ground-truth samples."""

from __future__ import annotations

import pathlib
import re

import pandas as pd

from parsing.drain_parser import build_miner, parse
from pipeline.config import load_config, set_seed


def grouping_accuracy(gt, pred) -> float:
    """Share of lines whose predicted cluster matches a single ground-truth cluster 1-to-1."""
    if len(gt) == 0:
        return 0.0
    df = pd.DataFrame({"gt": list(gt), "pred": list(pred)})
    gt_counts = df["gt"].value_counts().to_dict()
    ok = 0
    for _, group in df.groupby("pred"):
        if group["gt"].nunique() == 1 and gt_counts[group["gt"].iloc[0]] == len(group):
            ok += len(group)
    return ok / len(df)


def _norm_template(t: str) -> str:
    """Normalize Drain3/mask tokens to Loghub <*> wildcard for string comparison."""
    t = re.sub(r"<(?:BLK|IP|HEX|PATH|NUM|\*)>", "<*>", str(t))
    return " ".join(t.split())


def parsing_accuracy(gt_templates, pred_templates) -> float:
    """Share of lines whose normalized predicted template string matches ground truth."""
    if len(gt_templates) == 0:
        return 0.0
    matches = sum(
        _norm_template(g) == _norm_template(p)
        for g, p in zip(gt_templates, pred_templates)
    )
    return matches / len(gt_templates)


def evaluate_2k(
    structured_csv: pathlib.Path,
    dataset_name: str,
    sim_ths: tuple[float, ...] = (0.3, 0.4, 0.5),
    depths: tuple[int, ...] = (3, 4, 5),
    max_children: int = 100,
) -> list[dict]:
    """Sweep Drain hyperparameters on a Loghub *_2k.log_structured.csv file."""
    df = pd.read_csv(structured_csv)
    rows = [{"line_id": i, "content": str(c)} for i, c in enumerate(df["Content"])]
    results = []
    for sim_th in sim_ths:
        for depth in depths:
            miner = build_miner(sim_th=sim_th, depth=depth, max_children=max_children)
            parsed = parse(rows, miner)
            ga = grouping_accuracy(df["EventId"], parsed["template_id"])
            pa = parsing_accuracy(df["EventTemplate"], parsed["template"])
            results.append(
                {
                    "dataset": dataset_name,
                    "sim_th": sim_th,
                    "depth": depth,
                    "grouping_accuracy": round(ga, 4),
                    "parsing_accuracy": round(pa, 4),
                    "n_pred_templates": int(parsed["template_id"].nunique()),
                    "n_true_templates": int(df["EventId"].nunique()),
                }
            )
    return results


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    raw_dir = pathlib.Path("data/raw")
    candidates = [
        ("HDFS_2k", raw_dir / "HDFS_2k.log_structured.csv"),
        ("BGL_2k", raw_dir / "BGL_2k.log_structured.csv"),
    ]
    all_rows: list[dict] = []
    for name, path in candidates:
        if not path.exists():
            print(f"[skip] {path} not found. Place Loghub 2k structured CSVs in data/raw/.")
            continue
        all_rows.extend(
            evaluate_2k(path, name, max_children=cfg["parsing"]["max_children"])
        )

    if all_rows:
        out_path = pathlib.Path("reports/parsing.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df = pd.DataFrame(all_rows)
        out_df.to_csv(out_path, index=False)
        print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
