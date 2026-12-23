"""Window construction and event-count matrix builders."""

from __future__ import annotations

import pandas as pd


def hdfs_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Group HDFS log lines by blk_* block ID."""
    return df.dropna(subset=["block"]).assign(win=lambda d: d["block"])


def bgl_windows(df: pd.DataFrame, size: int = 100, step: int = 100) -> pd.DataFrame:
    """Group BGL log lines into fixed or sliding line windows."""
    df = df.reset_index(drop=True)
    if size == step:
        return df.assign(win=df.index // step)

    chunks = []
    win_id = 0
    for start in range(0, len(df), step):
        slice_df = df.iloc[start : start + size]
        if slice_df.empty:
            break
        chunks.append(slice_df.assign(win=win_id))
        win_id += 1
    return pd.concat(chunks, ignore_index=True) if chunks else df.assign(win=pd.Series(dtype=int))


def sandbox_windows(df: pd.DataFrame, seconds: int = 15) -> pd.DataFrame:
    """Group sandbox logs into fixed time windows by timestamp."""
    if df.empty:
        return df.assign(win=pd.Series(dtype="datetime64[ns]"))
    ts = pd.to_datetime(df["ts"], errors="coerce", utc=True)
    valid = df.loc[ts.notna()].copy()
    valid["win"] = ts.loc[ts.notna()].dt.floor(f"{seconds}s").astype(str)
    return valid


def count_matrix(df: pd.DataFrame, vocab: list | None = None) -> pd.DataFrame:
    """Build a window x template_id event-count matrix, routing unseen IDs to 'unseen'."""
    if df.empty:
        cols = list(vocab) + (["unseen"] if vocab is not None else [])
        return pd.DataFrame(columns=cols)

    m = df.pivot_table(
        index="win",
        columns="template_id",
        values="line_id",
        aggfunc="count",
        fill_value=0,
    )
    if vocab is not None:
        vocab_list = [c for c in vocab if c != "unseen"]
        seen = [c for c in m.columns if c in vocab_list]
        unseen = m.drop(columns=seen).sum(axis=1)
        m = m[seen].reindex(columns=vocab_list, fill_value=0)
        m["unseen"] = unseen
    return m
