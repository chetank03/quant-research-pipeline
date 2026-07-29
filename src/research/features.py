import numpy as np
import pandas as pd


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

    return feats
