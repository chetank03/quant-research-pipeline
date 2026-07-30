import csv

import numpy as np
import pandas as pd

from src.research import ingest
from src import run_pipeline


def test_run_for_ticker_completes_and_logs_a_trade(tmp_path, monkeypatch):
    idx = pd.date_range("2024-01-01", periods=400, freq="D")
    rng = np.random.default_rng(0)
    close = pd.Series(100 + rng.normal(size=400).cumsum(), index=idx)
    volume = pd.Series(rng.integers(1000, 5000, size=400), index=idx)
    df = pd.DataFrame({"Close": close, "Volume": volume})

    monkeypatch.setattr(ingest, "cache_daily", lambda ticker: None)
    monkeypatch.setattr(ingest, "load_daily", lambda ticker: df)
    log_path = tmp_path / "paper_log.csv"
    monkeypatch.setattr(run_pipeline, "LOG_PATH", log_path)
    monkeypatch.setattr(run_pipeline, "build_intraday_curve", lambda ticker: [30, 15, 10, 15, 30])

    run_pipeline.run_for_ticker("TEST")

    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["ticker"] == "TEST"
