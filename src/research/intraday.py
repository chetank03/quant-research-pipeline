import numpy as np
import pandas as pd


def build_volume_curve(intraday_df: pd.DataFrame, n_buckets: int = 5) -> list:
    volume = intraday_df["Volume"]
    grouped = volume.groupby(volume.index.date)

    bucket_totals = np.zeros(n_buckets)
    bucket_counts = np.zeros(n_buckets)

    for _, day_volume in grouped:
        chunks = np.array_split(day_volume.to_numpy(), n_buckets)
        for i, chunk in enumerate(chunks):
            bucket_totals[i] += chunk.sum()
            bucket_counts[i] += 1

    bucket_counts[bucket_counts == 0] = 1
    return (bucket_totals / bucket_counts).tolist()
