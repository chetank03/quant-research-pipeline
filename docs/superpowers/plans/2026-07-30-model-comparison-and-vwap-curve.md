# Model Comparison + Real VWAP Curve Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace two placeholder pieces of the existing pipeline: (1) GBRT is defined but never exercised — add a real Ridge-vs-GBRT walk-forward comparison and use the winning model per ticker; (2) the VWAP curve is a hardcoded literal — derive it from real 60-day intraday volume data.

**Architecture:** Both additions are pure extensions of existing modules (`train.py`, `ingest.py`) plus one new small module (`intraday.py`) for the curve-bucketing math; `run_pipeline.py` is updated to call the new functions instead of its placeholders. No existing interface changes.

**Tech Stack:** Same as the existing project — pandas, NumPy, scikit-learn, yfinance, pytest. No new dependencies (rank correlation is computed via pandas' own `.rank().corr()`, not scipy).

## Global Constraints

- Python 3.10+, Windows/PowerShell dev environment.
- All tests via plain `pytest`, no test framework beyond it.
- Commits: one logical change each, short imperative subject line, no body unless the why is non-obvious, no AI attribution / co-author trailers.
- `data/` is gitignored — nothing under it is ever committed.
- yfinance only serves 1-minute bars for the last 7 days; 60 days of intraday history requires 5-minute bars. Use `interval="5m", period="60d"` for the intraday cache — this is a real API constraint, not a design choice to relitigate.

---

### Task 8: Ridge vs. GBRT walk-forward comparison

**Files:**
- Modify: `src/research/train.py`
- Modify: `src/run_pipeline.py`
- Test: `tests/test_model_comparison.py`

**Interfaces:**
- Consumes: existing `train.MODELS`, `train.walk_forward_predict` (unchanged).
- Produces: `train.information_coefficient(preds: np.ndarray, actual: np.ndarray) -> float` (Spearman rank correlation between non-NaN predictions and actual values, via pandas' `.rank().corr()` — NaN if fewer than 2 valid pairs). `train.compare_models(X: np.ndarray, y: np.ndarray, train_size: int, test_size: int) -> dict[str, dict]` — one entry per key in `MODELS`, each `{"ic": float, "preds": np.ndarray}`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_model_comparison.py
import numpy as np
import pytest

from src.research import train


def test_information_coefficient_perfect_rank_correlation():
    preds = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    actual = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert train.information_coefficient(preds, actual) == pytest.approx(1.0)


def test_information_coefficient_ignores_nan_predictions():
    preds = np.array([np.nan, 2.0, 3.0, 4.0, 5.0])
    actual = np.array([100.0, 20.0, 30.0, 40.0, 50.0])
    assert train.information_coefficient(preds, actual) == pytest.approx(1.0)


def test_compare_models_returns_ic_and_predictions_for_each_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = rng.normal(size=80)

    results = train.compare_models(X, y, train_size=40, test_size=20)

    assert set(results.keys()) == {"ridge", "gbrt"}
    for name, r in results.items():
        assert "ic" in r and "preds" in r
        assert len(r["preds"]) == 80
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_model_comparison.py -v`
Expected: FAIL — `AttributeError: module 'src.research.train' has no attribute 'information_coefficient'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/research/train.py` (keep existing `MODELS`, `walk_forward_splits`, `walk_forward_predict` unchanged; add `import pandas as pd` at the top alongside the existing `import numpy as np`):

```python
def information_coefficient(preds, actual):
    predicted = pd.Series(preds)
    realized = pd.Series(actual)
    valid = predicted.notna() & realized.notna()
    if valid.sum() < 2:
        return np.nan
    return predicted[valid].rank().corr(realized[valid].rank())


def compare_models(X, y, train_size, test_size):
    results = {}
    for name in MODELS:
        preds = walk_forward_predict(X, y, name, train_size, test_size)
        results[name] = {"ic": information_coefficient(preds, y), "preds": preds}
    return results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_model_comparison.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Wire into `src/run_pipeline.py`**

Replace the existing single-model call:

```python
    preds = train.walk_forward_predict(X, y, "ridge", train_size=TRAIN_WINDOW, test_size=TEST_WINDOW)
```

with:

```python
    results = train.compare_models(X, y, TRAIN_WINDOW, TEST_WINDOW)
    scored = {name: r["ic"] for name, r in results.items()}
    best_model = max(scored, key=lambda name: scored[name] if not np.isnan(scored[name]) else -np.inf)
    preds = results[best_model]["preds"]
    print(f"{ticker} model comparison (IC): {scored} -> using {best_model}")
```

(`np` is already imported in `run_pipeline.py`.)

- [ ] **Step 6: Run the full suite and the real pipeline once**

Run: `pytest -v` (bare) — all tests pass, no regressions.
Run: `python -m src.run_pipeline` — confirm the printed output includes a line like `SPY model comparison (IC): {'ridge': 0.0123, 'gbrt': -0.004} -> using ridge` for each ticker.

- [ ] **Step 7: Commit**

```bash
git add src/research/train.py src/run_pipeline.py tests/test_model_comparison.py
git commit -m "feat: compare ridge vs gbrt by walk-forward IC, use the winner"
```

---

### Task 9: Real intraday volume curve for VWAP

**Files:**
- Modify: `src/research/ingest.py`
- Create: `src/research/intraday.py`
- Modify: `src/run_pipeline.py`
- Test: `tests/test_ingest.py` (extend), `tests/test_intraday.py` (new)

**Interfaces:**
- Produces: `ingest.fetch_intraday(ticker: str, period: str = "60d", interval: str = "5m") -> pd.DataFrame`, `ingest.cache_intraday(ticker, period="60d", interval="5m") -> Path`, `ingest.load_intraday(ticker) -> pd.DataFrame` (same column shape as `load_daily`). `intraday.build_volume_curve(intraday_df: pd.DataFrame, n_buckets: int = 5) -> list[float]` — averages each day's volume, split into `n_buckets` equal-sized positional chunks, across all days present in `intraday_df`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_intraday.py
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
```

Add to `tests/test_ingest.py` (same `FakeTicker`/`monkeypatch` pattern as the existing `test_cache_and_load_daily`):

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_intraday.py tests/test_ingest.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.research.intraday'` and `AttributeError: module 'src.research.ingest' has no attribute 'cache_intraday'`

- [ ] **Step 3: Write minimal implementation**

Refactor `src/research/ingest.py` to factor out the shared yfinance call, then add the intraday functions (keep `fetch_daily`, `cache_daily`, `load_daily` behavior identical — existing tests must keep passing unchanged):

```python
# src/research/ingest.py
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
```

```python
# src/research/intraday.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_intraday.py tests/test_ingest.py -v`
Expected: PASS (all tests, including the pre-existing `test_cache_and_load_daily`, unchanged)

- [ ] **Step 5: Wire into `src/run_pipeline.py`**

Add `from src.research import intraday` to the imports (alongside the existing `ingest, features, train` import). Replace:

```python
    intraday_curve = [30, 15, 10, 15, 30]
```

with a helper and its call:

```python
def build_intraday_curve(ticker):
    try:
        ingest.cache_intraday(ticker)
        intraday_df = ingest.load_intraday(ticker)
        if intraday_df.empty:
            raise ValueError("empty intraday data")
        return intraday.build_volume_curve(intraday_df, n_buckets=5)
    except Exception as exc:
        print(f"{ticker}: intraday fetch failed ({exc}), falling back to a flat curve")
        return [1.0] * 5
```

and in `run_for_ticker`, replace the hardcoded line with:

```python
    intraday_curve = build_intraday_curve(ticker)
```

- [ ] **Step 6: Run the full suite and the real pipeline once**

Run: `pytest -v` (bare) — all tests pass, no regressions.
Run: `python -m src.run_pipeline` — confirm no `intraday_curve = [30, 15, 10, 15, 30]` literal remains, and that the execution-comparison table's costs still differ across modes (proving a non-flat real curve was used, not the fallback).

- [ ] **Step 7: Commit**

```bash
git add src/research/ingest.py src/research/intraday.py src/run_pipeline.py tests/test_intraday.py tests/test_ingest.py
git commit -m "feat: derive the VWAP curve from real 60-day intraday volume"
```
