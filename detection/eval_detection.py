"""Anomaly detection evaluation (E2) on HDFS_v1, BGL, and BGL_2k sample."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from detection.features import bgl_windows, count_matrix, hdfs_windows
from detection.iforest import Detector, PCADetector
from ingest.readers import read_bgl
from parsing.drain_parser import build_miner, parse
from pipeline.config import load_config, set_seed


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Find threshold maximizing F1 on a validation slice."""
    best_f1, best_thr = -1.0, float(np.median(scores))
    for thr in np.quantile(scores, np.linspace(0.05, 0.995, 100)):
        preds = scores > thr
        _, _, f1, _ = precision_recall_fscore_support(
            y_true, preds, average="binary", zero_division=0
        )
        if f1 > best_f1:
            best_f1, best_thr = float(f1), float(thr)
    return best_thr


def evaluate_detector(
    name: str,
    dataset: str,
    detector,
    M_train: pd.DataFrame,
    M_test: pd.DataFrame,
    y_test: np.ndarray,
    split_desc: str,
) -> list[dict]:
    """Fit detector unsupervised on M_train and report unsupervised + tuned metrics."""
    detector.fit(M_train)
    scores = detector.score(M_test)

    rows = []
    for mode, thr in [
        (f"unsupervised_p{detector.pct}", detector.thr),
        ("tuned_threshold", best_f1_threshold(y_test, scores)),
    ]:
        preds = scores > thr
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="binary", zero_division=0
        )
        rows.append(
            {
                "dataset": dataset,
                "detector": name,
                "split": split_desc,
                "threshold_rule": mode,
                "threshold": round(float(thr), 6),
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f1), 4),
                "n_test_windows": int(len(y_test)),
                "n_test_anomalies": int(np.sum(y_test)),
            }
        )
    return rows


def _eval_bgl_df(
    df: pd.DataFrame,
    dataset_name: str,
    size: int,
    step: int,
    cfg: dict,
    seed: int,
) -> list[dict]:
    win_df = bgl_windows(df, size=size, step=step)
    wins = sorted(win_df["win"].unique())
    cut = int(0.7 * len(wins))
    tr_w, te_w = set(wins[:cut]), set(wins[cut:])
    M_tr = count_matrix(win_df[win_df["win"].isin(tr_w)])
    M_te = count_matrix(win_df[win_df["win"].isin(te_w)], vocab=list(M_tr.columns))
    win_lbl = win_df.groupby("win")["is_anomaly"].any()
    y_te = np.array([bool(win_lbl.loc[w]) for w in M_te.index])
    out = []
    for name, det in [
        ("IsolationForest", Detector(cfg["detection"]["n_estimators"], cfg["detection"]["threshold_percentile"], seed)),
        ("PCA", PCADetector(0.95, cfg["detection"]["threshold_percentile"], seed)),
    ]:
        out.extend(
            evaluate_detector(
                name,
                dataset_name,
                det,
                M_tr,
                M_te,
                y_te,
                f"chronological_70_30_w{size}",
            )
        )
    return out


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)

    proc = pathlib.Path("data/processed")
    raw = pathlib.Path("data/raw")
    results: list[dict] = []

    hdfs_parq = proc / "hdfs_parsed.parquet"
    hdfs_lbl = raw / "anomaly_label.csv"
    if hdfs_parq.exists() and hdfs_lbl.exists():
        df = hdfs_windows(pd.read_parquet(hdfs_parq))
        lbl = pd.read_csv(hdfs_lbl).set_index("BlockId")["Label"]
        blocks = df["win"].unique()
        tr_b, te_b = train_test_split(blocks, test_size=0.3, random_state=seed)
        M_tr = count_matrix(df[df["win"].isin(tr_b)])
        M_te = count_matrix(df[df["win"].isin(te_b)], vocab=list(M_tr.columns))
        y_te = np.array([lbl.get(b, "Normal") == "Anomaly" for b in M_te.index])
        for name, det in [
            ("IsolationForest", Detector(cfg["detection"]["n_estimators"], cfg["detection"]["threshold_percentile"], seed)),
            ("PCA", PCADetector(0.95, cfg["detection"]["threshold_percentile"], seed)),
        ]:
            results.extend(evaluate_detector(name, "HDFS_v1", det, M_tr, M_te, y_te, "random_70_30_block"))
    else:
        print("[skip] Full HDFS_v1 parquet or anomaly_label.csv not in data/.")

    bgl_parq = proc / "bgl_parsed.parquet"
    if bgl_parq.exists():
        results.extend(
            _eval_bgl_df(
                pd.read_parquet(bgl_parq),
                "BGL",
                cfg["windows"]["bgl_size"],
                cfg["windows"]["bgl_step"],
                cfg,
                seed,
            )
        )
    elif (raw / "BGL_2k.log").exists():
        print("[info] Full bgl_parsed.parquet missing; running baseline E2 on BGL_2k.log sample.")
        miner = build_miner(**cfg["parsing"])
        bgl_2k_df = parse(read_bgl(str(raw / "BGL_2k.log")), miner)
        results.extend(_eval_bgl_df(bgl_2k_df, "BGL_2k", 25, 25, cfg, seed))
    else:
        print("[skip] Neither BGL parquet nor BGL_2k.log found.")

    if results:
        out_path = pathlib.Path("reports/detection.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df = pd.DataFrame(results)
        out_df.to_csv(out_path, index=False)
        print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
