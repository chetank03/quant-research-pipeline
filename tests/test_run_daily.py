import csv

import pytest

from src.paper_trading import run_daily


def test_log_paper_trade_appends_row_and_carries_position(tmp_path):
    log_path = tmp_path / "paper_log.csv"

    first = run_daily.log_paper_trade(
        "TEST", "2024-01-01", predicted_return=0.01, price=100.0, volume=1000.0, log_path=log_path
    )
    assert first["position"] == 1.0

    second = run_daily.log_paper_trade(
        "TEST", "2024-01-02", predicted_return=-0.01, price=101.0, volume=1000.0, log_path=log_path
    )
    assert second["position"] == -1.0
    # position alone never depends on initial_position (the C++ engine sets
    # position[i] = signal[i] unconditionally), so this is the assertion that
    # actually proves carry happened: with initial_position=1.0 the trade is
    # -1.0 - 1.0 = -2.0, producing a different cost than the -1.0 trade you'd
    # get if carry were broken (initial_position stuck at 0.0).
    assert second["cost"] == pytest.approx(0.5049999999999955)

    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2


def test_log_paper_trade_handles_preexisting_empty_log_file(tmp_path):
    log_path = tmp_path / "paper_log.csv"
    log_path.touch()  # simulate an interrupted prior run leaving a zero-byte file

    run_daily.log_paper_trade(
        "TEST", "2024-01-01", predicted_return=0.01, price=100.0, volume=1000.0, log_path=log_path
    )

    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["position"] == "1.0"

    # A header must have been written, otherwise this second call would read
    # the first data row as the header and mis-carry the position.
    second = run_daily.log_paper_trade(
        "TEST", "2024-01-02", predicted_return=-0.01, price=101.0, volume=1000.0, log_path=log_path
    )
    assert second["cost"] == pytest.approx(0.5049999999999955)
