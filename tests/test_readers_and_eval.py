"""Unit tests for log readers, rule baseline, and evaluation metrics."""

from types import SimpleNamespace

from evaluation.baselines import rule_rca
from evaluation.metrics import recall_at_k, topk
from ingest.readers import read_bgl, read_hdfs


def test_read_hdfs_extracts_block(tmp_path):
    log = tmp_path / "hdfs.log"
    log.write_text(
        "081109 203615 148 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608 src: /10.0.0.1:50010\n"
        "bad line without expected format\n",
        encoding="utf-8",
    )
    rows = list(read_hdfs(str(log)))
    assert len(rows) == 1
    assert rows[0]["block"] == "blk_-1608"
    assert rows[0]["level"] == "INFO"


def test_read_bgl_extracts_anomaly_flag(tmp_path):
    log = tmp_path / "bgl.log"
    log.write_text(
        "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected\n"
        "APPREAD 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.51.363779 R02-M1-N0-C:J12-U11 RAS KERNEL FATAL data storage interrupt\n",
        encoding="utf-8",
    )
    rows = list(read_bgl(str(log)))
    assert len(rows) == 2
    assert rows[0]["is_anomaly"] is False
    assert rows[1]["is_anomaly"] is True


def test_rule_rca_and_metrics():
    ctx = {"evidence_lines": [{"text": "ERROR could not connect to database"}]}
    assert rule_rca(ctx) == ["db_unavailable"]

    results = {
        "r1": SimpleNamespace(hypotheses=[SimpleNamespace(category="db_unavailable")]),
        "r2": SimpleNamespace(hypotheses=[SimpleNamespace(category="service_crash"), SimpleNamespace(category="disk_full")]),
    }
    truth = {"r1": "db_unavailable", "r2": "disk_full"}
    assert topk(results, truth, 1) == 0.5
    assert topk(results, truth, 2) == 1.0

    retrieved = {
        "r1": [({"root_cause_category": "db_unavailable"}, 0.9)],
        "r2": [({"root_cause_category": "cpu_saturation"}, 0.5)],
    }
    assert recall_at_k(retrieved, truth, k=3) == 0.5
