import numpy as np
import pandas as pd

from src.research import features


def test_features_no_lookahead():
    idx = pd.date_range("2024-01-01", periods=100, freq="D")
    rng = np.random.default_rng(0)
    close = pd.Series(100 + rng.normal(size=100).cumsum(), index=idx)
    volume = pd.Series(rng.integers(1000, 5000, size=100), index=idx)
    df = pd.DataFrame({"Close": close, "Volume": volume})

    full = features.build_features(df)
    cutoff = idx[70]
    truncated = features.build_features(df.loc[:cutoff])

    pd.testing.assert_series_equal(
        full.loc[cutoff], truncated.loc[cutoff], check_names=False
    )
