import pandas as pd
from src.research import ingest


def test_cache_and_load_daily(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "DATA_DIR", tmp_path)

    class FakeTicker:
        def __init__(self, ticker):
            pass

        def history(self, period, interval):
            idx = pd.date_range("2024-01-01", periods=3, freq="D")
            return pd.DataFrame(
                {
                    "Open": [1.0, 2.0, 3.0],
                    "High": [1.5, 2.5, 3.5],
                    "Low": [0.5, 1.5, 2.5],
                    "Close": [1.2, 2.2, 3.2],
                    "Volume": [100, 200, 300],
                    "Dividends": [0, 0, 0],
                },
                index=idx,
            )

    monkeypatch.setattr(ingest.yf, "Ticker", FakeTicker)

    path = ingest.cache_daily("TEST")
    assert path.exists()

    df = ingest.load_daily("TEST")
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(df) == 3


def test_cache_and_load_intraday(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "DATA_DIR", tmp_path)

    class FakeTicker:
        def __init__(self, ticker):
            pass

        def history(self, period, interval):
            idx = pd.date_range("2024-01-01 09:30", periods=6, freq="5min")
            return pd.DataFrame(
                {
                    "Open": [1.0] * 6,
                    "High": [1.5] * 6,
                    "Low": [0.5] * 6,
                    "Close": [1.2] * 6,
                    "Volume": [100, 200, 300, 400, 500, 600],
                    "Dividends": [0] * 6,
                },
                index=idx,
            )

    monkeypatch.setattr(ingest.yf, "Ticker", FakeTicker)

    path = ingest.cache_intraday("TEST")
    assert path.exists()

    df = ingest.load_intraday("TEST")
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(df) == 6
