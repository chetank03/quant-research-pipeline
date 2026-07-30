from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def fetch_history(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period, interval=interval)
    df = df[COLUMNS]
    df.index.name = "date"
    return df


def fetch_daily(ticker: str, period: str = "5y") -> pd.DataFrame:
    return fetch_history(ticker, period=period, interval="1d")


def cache_daily(ticker: str, period: str = "5y") -> Path:
    df = fetch_daily(ticker, period=period)
    out = DATA_DIR / "daily" / f"{ticker}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return out


def load_daily(ticker: str) -> pd.DataFrame:
    path = DATA_DIR / "daily" / f"{ticker}.parquet"
    return pd.read_parquet(path)


def fetch_intraday(ticker: str, period: str = "60d", interval: str = "5m") -> pd.DataFrame:
    return fetch_history(ticker, period=period, interval=interval)


def cache_intraday(ticker: str, period: str = "60d", interval: str = "5m") -> Path:
    df = fetch_intraday(ticker, period=period, interval=interval)
    out = DATA_DIR / "intraday" / f"{ticker}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return out


def load_intraday(ticker: str) -> pd.DataFrame:
    path = DATA_DIR / "intraday" / f"{ticker}.parquet"
    return pd.read_parquet(path)
