import numpy as np
import pandas as pd


def cumulative_pnl(pnl: pd.Series) -> pd.Series:
    return pnl.cumsum()


def rolling_sharpe(pnl: pd.Series, window: int = 20) -> pd.Series:
    mean = pnl.rolling(window).mean()
    std = pnl.rolling(window).std()
    return (mean / std) * np.sqrt(252)


def max_drawdown(cumulative: pd.Series) -> pd.Series:
    running_max = cumulative.cummax()
    return cumulative - running_max


def signal_decay(predicted: pd.Series, realized: pd.Series, window: int = 20) -> pd.Series:
    return predicted.rolling(window).corr(realized)
