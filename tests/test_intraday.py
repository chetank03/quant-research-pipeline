import pandas as pd

from src.research import intraday


def test_build_volume_curve_averages_positional_buckets_across_days():
    idx = pd.date_range("2024-01-01 09:30", periods=10, freq="30min").append(
        pd.date_range("2024-01-02 09:30", periods=10, freq="30min")
    )
    volume = pd.Series([10, 10, 50, 50, 50, 50, 50, 50, 10, 10] * 2, index=idx)
    df = pd.DataFrame({"Volume": volume})

    curve = intraday.build_volume_curve(df, n_buckets=5)

    assert len(curve) == 5
    assert curve[0] < curve[2]
    assert curve[-1] < curve[2]
