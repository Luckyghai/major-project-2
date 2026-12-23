"""Unit tests for variable masking in parsing/mask.py."""

from parsing.mask import mask


def test_mask_replaces_variables_and_keeps_words():
    raw = (
        "Receiving block blk_-1608999687919862906 src: 10.250.19.102:54106 "
        "addr 0x7f1a2b path /var/log/app/run.log size 4096"
    )
    masked = mask(raw)
    assert "<BLK>" in masked
    assert "<IP>" in masked
    assert "<HEX>" in masked
    assert "<PATH>" in masked
    assert "<NUM>" in masked
    assert "Receiving" in masked
    assert "block" in masked
    assert "blk_-1608999687919862906" not in masked
    assert "10.250.19.102:54106" not in masked
    assert "0x7f1a2b" not in masked
    assert "/var/log/app/run.log" not in masked
    assert "4096" not in masked
