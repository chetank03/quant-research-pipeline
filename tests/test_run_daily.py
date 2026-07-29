import csv

import pytest

from src.paper_trading import run_daily


def test_log_paper_trade_appends_row_and_carries_position(tmp_path):
    log_path = tmp_path / "paper_log.csv"

    first = run_daily.log_paper_trade(
        "TEST", "2024-01-01", predicted_return=0.01, price=100.0, volume=1000.0, log_path=log_path
    )
    assert first["position"] == 1.0
    assert first["price"] == 100.0
    assert first["cost"] == pytest.approx(0.15)
    assert first["pnl"] == pytest.approx(-0.15)

    second = run_daily.log_paper_trade(
        "TEST", "2024-01-02", predicted_return=-0.01, price=101.0, volume=1000.0, log_path=log_path
    )
    assert second["position"] == -1.0
    assert second["price"] == 101.0
    # position alone never depends on initial_position (the C++ engine sets
    # position[i] = signal[i] unconditionally), so this is the assertion that
    # actually proves carry happened: with initial_position=1.0 the trade is
    # -1.0 - 1.0 = -2.0, producing a different cost than the -1.0 trade you'd
    # get if carry were broken (initial_position stuck at 0.0).
    assert second["cost"] == pytest.approx(0.505)
    # This is the assertion that would have caught the original mark-to-market
    # bug: under the old code, pnl was always prev_position * 0 - cost, so this
    # would have been -0.505 instead of +0.495 (the price moved 100 -> 101
    # while a +1.0 position was held).
    assert second["pnl"] == pytest.approx(0.495)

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
    assert second["cost"] == pytest.approx(0.505)
    assert second["pnl"] == pytest.approx(0.495)


def test_log_paper_trade_skips_duplicate_same_day_rerun(tmp_path):
    log_path = tmp_path / "paper_log.csv"

    first = run_daily.log_paper_trade(
        "TEST", "2024-01-01", predicted_return=0.01, price=100.0, volume=1000.0, log_path=log_path
    )
    rerun = run_daily.log_paper_trade(
        "TEST", "2024-01-01", predicted_return=0.01, price=100.0, volume=1000.0, log_path=log_path
    )
    assert rerun == first

    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1

    # A different date for the same ticker must still append normally.
    run_daily.log_paper_trade(
        "TEST", "2024-01-02", predicted_return=-0.01, price=101.0, volume=1000.0, log_path=log_path
    )
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2


def test_log_paper_trade_keeps_positions_isolated_per_ticker(tmp_path):
    log_path = tmp_path / "paper_log.csv"

    run_daily.log_paper_trade("AAA", "2024-01-01", predicted_return=0.01, price=100.0, volume=1000.0, log_path=log_path)
    bbb_first = run_daily.log_paper_trade("BBB", "2024-01-01", predicted_return=0.01, price=500.0, volume=1000.0, log_path=log_path)

    # BBB's first-ever entry must not inherit AAA's position/price — it should
    # behave as if it were BBB's own first call (prev_position=0, prev_price=500.0).
    assert bbb_first["position"] == 1.0
    assert bbb_first["pnl"] == pytest.approx(-0.75)
