"""Aggregate report CSVs into summary tables and thesis-ready matplotlib figures."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def make_parsing_figure(parsing_csv: pathlib.Path, out_png: pathlib.Path) -> None:
    df = pd.read_csv(parsing_csv)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for ds, grp in df.groupby("dataset"):
        labels = [f"{r.sim_th}/{r.depth}" for _, r in grp.iterrows()]
        ax.plot(labels, grp["grouping_accuracy"], marker="o", label=f"{ds} Grouping Acc")
    ax.set_title("E1: Drain3 Parsing Grouping Accuracy across (sim_th / depth)")
    ax.set_xlabel("sim_th / depth")
    ax.set_ylabel("Grouping Accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def make_detection_figure(detection_csv: pathlib.Path, out_png: pathlib.Path) -> None:
    df = pd.read_csv(detection_csv)
    df["label"] = df["dataset"] + "\n" + df["detector"] + "\n(" + df["threshold_rule"] + ")"
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = range(len(df))
    w = 0.25
    ax.bar([i - w for i in x], df["precision"], width=w, label="Precision")
    ax.bar(x, df["recall"], width=w, label="Recall")
    ax.bar([i + w for i in x], df["f1"], width=w, label="F1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["label"], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("E2: Unsupervised Anomaly Detection Performance")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def make_summary_table(raw_csv: pathlib.Path, out_csv: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(raw_csv)
    metric_cols = ["top1", "top3", "faithfulness", "recovered", "unsafe_actions", "diag_seconds"]
    grouped = df.groupby("system")[metric_cols].agg(["mean", "std"]).round(4)
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    grouped = grouped.reset_index()
    grouped.to_csv(out_csv, index=False)
    return grouped


def main() -> None:
    reports = pathlib.Path("reports")
    reports.mkdir(parents=True, exist_ok=True)

    parsing_csv = reports / "parsing.csv"
    if parsing_csv.exists():
        make_parsing_figure(parsing_csv, reports / "fig_parsing.png")
        print("Generated reports/fig_parsing.png")

    detection_csv = reports / "detection.csv"
    if detection_csv.exists():
        make_detection_figure(detection_csv, reports / "fig_detection.png")
        print("Generated reports/fig_detection.png")

    raw_csv = reports / "experiments_raw.csv"
    if raw_csv.exists():
        summary = make_summary_table(raw_csv, reports / "summary_table.csv")
        print("Generated reports/summary_table.csv:")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
