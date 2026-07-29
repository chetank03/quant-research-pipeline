import numpy as np
import pandas as pd
import pytest

from src.research import attribution


def test_max_drawdown_tracks_peak_to_trough():
    cumulative = pd.Series([0, 5, 3, 3, 6, 2])
    dd = attribution.max_drawdown(cumulative)
    assert dd.tolist() == [0, 0, -2, -2, 0, -4]


def test_rolling_sharpe_is_nan_before_window():
    pnl = pd.Series([1.0] * 25)
    sharpe = attribution.rolling_sharpe(pnl, window=20)
    assert sharpe.iloc[:19].isna().all()
    assert not np.isnan(sharpe.iloc[19])


def test_signal_decay_is_one_when_predicted_equals_realized():
    predicted = pd.Series([1, 2, 3, 4, 5] * 4)
    decay = attribution.signal_decay(predicted, predicted, window=5)
    assert decay.iloc[4] == pytest.approx(1.0)
    assert decay.iloc[:4].isna().all()
