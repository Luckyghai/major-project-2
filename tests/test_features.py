"""Unit tests for windowing, count matrix, unseen routing, and detectors."""

import pandas as pd

from detection.features import bgl_windows, count_matrix, hdfs_windows
from detection.iforest import Detector, PCADetector


def test_count_matrix_rows_and_unseen_column():
    train = pd.DataFrame(
        [
            {"win": "w1", "line_id": 1, "template_id": 10},
            {"win": "w1", "line_id": 2, "template_id": 10},
            {"win": "w2", "line_id": 3, "template_id": 20},
        ]
    )
    M_tr = count_matrix(train)
    assert list(M_tr.index) == ["w1", "w2"]
    assert M_tr.loc["w1", 10] == 2

    test = pd.DataFrame(
        [
            {"win": "w3", "line_id": 4, "template_id": 10},
            {"win": "w3", "line_id": 5, "template_id": 999},
            {"win": "w4", "line_id": 6, "template_id": 888},
        ]
    )
    M_te = count_matrix(test, vocab=list(M_tr.columns))
    assert list(M_te.index) == ["w3", "w4"]
    assert "unseen" in M_te.columns
    assert M_te.loc["w3", 10] == 1
    assert M_te.loc["w3", "unseen"] == 1
    assert M_te.loc["w4", "unseen"] == 1


def test_detectors_preserve_unseen_feature():
    train = pd.DataFrame(
        [
            {"win": "w1", "line_id": 1, "template_id": 10},
            {"win": "w2", "line_id": 2, "template_id": 10},
            {"win": "w3", "line_id": 3, "template_id": 20},
            {"win": "w4", "line_id": 4, "template_id": 10},
        ]
    )
    M_tr = count_matrix(train)
    test = pd.DataFrame([{"win": "w5", "line_id": 5, "template_id": 999}])
    M_te = count_matrix(test, vocab=list(M_tr.columns))

    for det in [Detector(n_estimators=20, pct=95, seed=42), PCADetector(0.95, pct=95, seed=42)]:
        det.fit(M_tr)
        assert "unseen" in det.cols
        scores = det.score(M_te)
        assert len(scores) == 1


def test_hdfs_and_bgl_windows():
    hdfs_df = pd.DataFrame(
        [
            {"line_id": 0, "block": "blk_1"},
            {"line_id": 1, "block": None},
        ]
    )
    w_hdfs = hdfs_windows(hdfs_df)
    assert list(w_hdfs["win"]) == ["blk_1"]

    bgl_df = pd.DataFrame([{"line_id": i} for i in range(250)])
    w_bgl = bgl_windows(bgl_df, size=100, step=100)
    assert w_bgl["win"].nunique() == 3
