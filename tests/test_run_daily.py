import csv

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

    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
