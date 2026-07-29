from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def fetch_daily(ticker: str, period: str = "5y") -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period, interval="1d")
    df = df[COLUMNS]
    df.index.name = "date"
    return df


def cache_daily(ticker: str, period: str = "5y") -> Path:
    df = fetch_daily(ticker, period=period)
    out = DATA_DIR / "daily" / f"{ticker}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return out


def load_daily(ticker: str) -> pd.DataFrame:
    path = DATA_DIR / "daily" / f"{ticker}.parquet"
    return pd.read_parquet(path)
