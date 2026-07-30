import numpy as np
import pandas as pd


def _rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    volume = df["Volume"]

    feats = pd.DataFrame(index=df.index)
    feats["mom_5"] = close.pct_change(5)
    feats["mom_20"] = close.pct_change(20)
    feats["mom_60"] = close.pct_change(60)

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    feats["mean_reversion_z"] = (close - ma20) / std20

    feats["realized_vol_20"] = close.pct_change().rolling(20).std()
    feats["log_dollar_volume"] = np.log1p(close * volume)
    feats["rsi_14"] = _rsi(close, window=14)

    return feats
