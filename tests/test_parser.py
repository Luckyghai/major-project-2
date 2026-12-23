"""Unit tests for two-pass Drain3 parsing and grouping accuracy."""

import pytest

from parsing.drain_parser import build_miner, parse
from parsing.eval_parsing import grouping_accuracy


def test_grouping_accuracy_perfect_and_split():
    assert grouping_accuracy(["A", "A", "B"], [1, 1, 2]) == 1.0
    assert grouping_accuracy(["A", "A", "B"], [1, 2, 3]) < 1.0


def test_parser_assigns_same_template_id_for_variable_lines():
    pytest.importorskip("drain3")
    miner = build_miner(sim_th=0.4, depth=4, max_children=100)
    rows = [
        {"line_id": 0, "content": "Receiving block blk_1001 src: 10.0.0.1:50010"},
        {"line_id": 1, "content": "Receiving block blk_-2002 src: 10.0.0.2:50010"},
        {"line_id": 2, "content": "slow request took 1520 ms"},
    ]
    df = parse(rows, miner)
    assert len(df) == 3
    assert df.loc[0, "template_id"] == df.loc[1, "template_id"]
    assert df.loc[0, "template_id"] != df.loc[2, "template_id"]
