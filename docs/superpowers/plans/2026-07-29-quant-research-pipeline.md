# quant-research-pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the full quant research loop — data ingestion, feature engineering, walk-forward model training, a C++ execution simulator, execution-method comparison, a daily paper-trading loop, and a performance-attribution dashboard.

**Architecture:** Python does data/research/orchestration; a single pybind11 C++ extension (`alpha_engine`) does fill/cost simulation for both backtesting and paper trading, called from Python either over a full history (backtest) or one bar at a time (paper trading), carrying position state via an explicit `initial_position` argument.

**Tech Stack:** Python 3.10+, pandas, NumPy, yfinance, scikit-learn, pyarrow (Parquet), pybind11 + setuptools (C++ extension build), Streamlit, pytest.

## Global Constraints

- Python 3.10+, Windows/PowerShell dev environment.
- All tests via plain `pytest`, no test framework beyond it.
- Commits: one logical change each, short imperative subject line (e.g. `feat: add yfinance ingestion with parquet cache`), no body unless the why is non-obvious, no AI attribution / co-author trailers.
- `data/` is gitignored — nothing under it is ever committed.
- The C++ extension is built with `python setup.py build_ext --inplace` and imported as `alpha_engine`; built artifacts (`*.pyd`, `*.so`, `build/`) are gitignored.

---

### Task 1: Project setup + data ingestion

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `src/research/__init__.py`
- Create: `src/research/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Produces: `ingest.cache_daily(ticker: str, period: str = "5y") -> Path`, `ingest.load_daily(ticker: str) -> pd.DataFrame` (columns: `Open, High, Low, Close, Volume`, indexed by date). `ingest.DATA_DIR: Path`.

- [ ] **Step 1: Create setup files**

`requirements.txt`:
```
pandas
numpy
yfinance
scikit-learn
pyarrow
pybind11
setuptools
streamlit
pytest
```

`.gitignore`:
```
data/
__pycache__/
*.pyc
build/
*.pyd
*.so
*.egg-info/
.venv/
```

`src/research/__init__.py`: empty file.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_ingest.py
import pandas as pd
from src.research import ingest


def test_cache_and_load_daily(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "DATA_DIR", tmp_path)

    class FakeTicker:
        def __init__(self, ticker):
            pass

        def history(self, period, interval):
            idx = pd.date_range("2024-01-01", periods=3, freq="D")
            return pd.DataFrame(
                {
                    "Open": [1.0, 2.0, 3.0],
                    "High": [1.5, 2.5, 3.5],
                    "Low": [0.5, 1.5, 2.5],
                    "Close": [1.2, 2.2, 3.2],
                    "Volume": [100, 200, 300],
                    "Dividends": [0, 0, 0],
                },
                index=idx,
            )

    monkeypatch.setattr(ingest.yf, "Ticker", FakeTicker)

    path = ingest.cache_daily("TEST")
    assert path.exists()

    df = ingest.load_daily("TEST")
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(df) == 3
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_ingest.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.research.ingest'`

- [ ] **Step 4: Write minimal implementation**

```python
# src/research/ingest.py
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
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_ingest.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .gitignore src/research/__init__.py src/research/ingest.py tests/test_ingest.py
git commit -m "feat: add yfinance ingestion with parquet cache"
```

---

### Task 2: Feature engineering

**Files:**
- Create: `src/research/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: a DataFrame with `Close` and `Volume` columns (shape produced by `ingest.load_daily`).
- Produces: `features.build_features(df: pd.DataFrame) -> pd.DataFrame` with columns `mom_5, mom_20, mom_60, mean_reversion_z, realized_vol_20, dollar_volume`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_features.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_features.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.research.features'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/research/features.py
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
    feats["dollar_volume"] = close * volume

    return feats
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_features.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/research/features.py tests/test_features.py
git commit -m "feat: add lag-safe feature engineering"
```

---

### Task 3: Walk-forward splitting + model training

**Files:**
- Create: `src/research/train.py`
- Test: `tests/test_walkforward.py`

**Interfaces:**
- Produces: `train.walk_forward_splits(n_samples: int, train_size: int, test_size: int) -> Iterator[tuple[np.ndarray, np.ndarray]]`, `train.walk_forward_predict(X: np.ndarray, y: np.ndarray, model_name: str, train_size: int, test_size: int) -> np.ndarray`, `train.MODELS: dict[str, Callable]` with keys `"ridge"`, `"gbrt"`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_walkforward.py
import numpy as np

from src.research import train


def test_walk_forward_splits_never_leak_future():
    splits = list(train.walk_forward_splits(n_samples=50, train_size=20, test_size=10))
    assert len(splits) > 0
    for train_idx, test_idx in splits:
        assert train_idx.max() < test_idx.min()


def test_walk_forward_predict_fills_test_windows():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = rng.normal(size=50)
    preds = train.walk_forward_predict(X, y, "ridge", train_size=20, test_size=10)
    assert not np.isnan(preds[20:50]).any()
    assert np.isnan(preds[:20]).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_walkforward.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.research.train'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/research/train.py
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

MODELS = {
    "ridge": lambda: Ridge(alpha=1.0),
    "gbrt": lambda: GradientBoostingRegressor(random_state=0),
}


def walk_forward_splits(n_samples, train_size, test_size):
    start = 0
    while start + train_size + test_size <= n_samples:
        train_idx = np.arange(start, start + train_size)
        test_idx = np.arange(start + train_size, start + train_size + test_size)
        yield train_idx, test_idx
        start += test_size


def walk_forward_predict(X, y, model_name, train_size, test_size):
    preds = np.full(len(y), np.nan)
    for train_idx, test_idx in walk_forward_splits(len(y), train_size, test_size):
        model = MODELS[model_name]()
        model.fit(X[train_idx], y[train_idx])
        preds[test_idx] = model.predict(X[test_idx])
    return preds
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_walkforward.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/research/train.py tests/test_walkforward.py
git commit -m "feat: add walk-forward split and predict"
```

---

### Task 4: C++ execution engine (pybind11)

**Files:**
- Create: `cpp/engine.cpp`
- Create: `setup.py`
- Modify: `.gitignore` (already covers `*.pyd`, `*.so`, `build/`, `*.egg-info/` from Task 1 — no change needed)
- Test: `tests/test_engine.py`

**Interfaces:**
- Produces: `alpha_engine.simulate_fills(signal: list[float], prices: list[float], volumes: list[float], slice_weights: list[float], fee_bps: float, participation_rate: float, initial_position: float = 0.0) -> dict[str, list[float]]` with keys `position, pnl, cost`. `slice_weights=[]` means one immediate fill; a non-empty list of weights (summing to 1) splits each day's trade across that many slices — used for both TWAP (equal weights) and VWAP (volume-curve weights) by the caller.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_engine.py
import pytest

import alpha_engine


def test_simulate_fills_immediate_hand_computed():
    result = alpha_engine.simulate_fills(
        signal=[1.0],
        prices=[100.0],
        volumes=[1000.0],
        slice_weights=[],
        fee_bps=10.0,
        participation_rate=1.0,
    )
    assert result["position"][0] == pytest.approx(1.0)
    assert result["cost"][0] == pytest.approx(0.2)
    assert result["pnl"][0] == pytest.approx(-0.2)


def test_simulate_fills_carries_initial_position():
    result = alpha_engine.simulate_fills(
        signal=[0.5],
        prices=[100.0],
        volumes=[1000.0],
        slice_weights=[],
        fee_bps=0.0,
        participation_rate=0.0,
        initial_position=1.0,
    )
    assert result["position"][0] == pytest.approx(0.5)
```

Hand computation for the first test: `trade = 1.0 - 0.0 = 1.0`; one slice of weight `1.0` → `slice_trade = 1.0`; `participation = 1.0/1000.0 = 0.001`; `slippage_bps = 1.0 * 0.001 * 10000 = 10`; `fill_price = 100 * (1 + (10+10)/10000) = 100.2`; `cost = 1.0 * 1 * (100.2 - 100.0) = 0.2`; `pnl = prev_position(0) * price_change(0) - cost = -0.2`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_engine.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'alpha_engine'`

- [ ] **Step 3: Write the C++ engine and build script**

```cpp
// cpp/engine.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <vector>

namespace py = pybind11;

py::dict simulate_fills(
    const std::vector<double>& signal,
    const std::vector<double>& prices,
    const std::vector<double>& volumes,
    const std::vector<double>& slice_weights,
    double fee_bps,
    double participation_rate,
    double initial_position = 0.0
) {
    size_t n = signal.size();
    std::vector<double> weights = slice_weights.empty()
        ? std::vector<double>{1.0}
        : slice_weights;

    std::vector<double> position(n, 0.0);
    std::vector<double> pnl(n, 0.0);
    std::vector<double> cost(n, 0.0);

    double prev_position = initial_position;
    for (size_t i = 0; i < n; ++i) {
        double trade = signal[i] - prev_position;
        double total_cost = 0.0;

        for (double w : weights) {
            double slice_trade = trade * w;
            double participation = volumes[i] > 0.0
                ? std::abs(slice_trade) / volumes[i]
                : 0.0;
            double slippage_bps = participation_rate * participation * 10000.0;
            double sign = slice_trade >= 0.0 ? 1.0 : -1.0;
            double fill_price = prices[i] * (1.0 + sign * (fee_bps + slippage_bps) / 10000.0);
            total_cost += std::abs(slice_trade) * sign * (fill_price - prices[i]);
        }

        position[i] = signal[i];
        cost[i] = total_cost;
        double price_change = (i > 0) ? (prices[i] - prices[i - 1]) : 0.0;
        pnl[i] = prev_position * price_change - cost[i];

        prev_position = position[i];
    }

    py::dict result;
    result["position"] = position;
    result["pnl"] = pnl;
    result["cost"] = cost;
    return result;
}

PYBIND11_MODULE(alpha_engine, m) {
    m.def(
        "simulate_fills", &simulate_fills,
        py::arg("signal"), py::arg("prices"), py::arg("volumes"),
        py::arg("slice_weights"), py::arg("fee_bps"), py::arg("participation_rate"),
        py::arg("initial_position") = 0.0
    );
}
```

```python
# setup.py
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    name="alpha_engine",
    ext_modules=[Pybind11Extension("alpha_engine", ["cpp/engine.cpp"])],
    cmdclass={"build_ext": build_ext},
)
```

- [ ] **Step 4: Build the extension in place**

Run: `pip install pybind11 setuptools && python setup.py build_ext --inplace`
Expected: succeeds, produces `alpha_engine.<tag>.pyd` in the repo root (requires a C++ compiler — MSVC Build Tools on Windows).

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_engine.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add cpp/engine.cpp setup.py tests/test_engine.py
git commit -m "feat: add pybind11 fill/slippage simulator"
```

---

### Task 5: Execution mode comparison

**Files:**
- Create: `src/execution/__init__.py`
- Create: `src/execution/compare.py`
- Test: `tests/test_compare.py`

**Interfaces:**
- Consumes: `alpha_engine.simulate_fills` (Task 4).
- Produces: `compare.compare_execution_modes(signal, prices, volumes, intraday_volume_curve, fee_bps=5.0, participation_rate=1.0) -> pd.DataFrame` indexed by mode (`immediate, twap, vwap`) with columns `total_cost, total_pnl`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_compare.py
from src.execution import compare


def test_immediate_costs_more_than_twap_slicing():
    signal = [1.0]
    prices = [100.0]
    volumes = [1000.0]
    intraday_curve = [1, 1, 1, 1, 1]

    result = compare.compare_execution_modes(
        signal, prices, volumes, intraday_curve, fee_bps=0.0, participation_rate=1.0
    )

    assert result.loc["immediate", "total_cost"] > result.loc["twap", "total_cost"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_compare.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.execution.compare'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/execution/__init__.py
```
(empty file)

```python
# src/execution/compare.py
import pandas as pd

import alpha_engine


def _twap_weights(n_slices=5):
    return [1.0 / n_slices] * n_slices


def _vwap_weights(intraday_volume_curve):
    total = sum(intraday_volume_curve)
    return [v / total for v in intraday_volume_curve]


def compare_execution_modes(
    signal, prices, volumes, intraday_volume_curve, fee_bps=5.0, participation_rate=1.0
):
    modes = {
        "immediate": [],
        "twap": _twap_weights(),
        "vwap": _vwap_weights(intraday_volume_curve),
    }

    rows = []
    for name, weights in modes.items():
        result = alpha_engine.simulate_fills(
            signal=list(signal),
            prices=list(prices),
            volumes=list(volumes),
            slice_weights=weights,
            fee_bps=fee_bps,
            participation_rate=participation_rate,
        )
        rows.append(
            {
                "mode": name,
                "total_cost": sum(result["cost"]),
                "total_pnl": sum(result["pnl"]),
            }
        )

    return pd.DataFrame(rows).set_index("mode")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_compare.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/execution/__init__.py src/execution/compare.py tests/test_compare.py
git commit -m "feat: add immediate/twap/vwap execution comparison"
```

---

### Task 6: Daily paper-trading loop

**Files:**
- Create: `src/paper_trading/__init__.py`
- Create: `src/paper_trading/run_daily.py`
- Test: `tests/test_run_daily.py`

**Interfaces:**
- Consumes: `alpha_engine.simulate_fills` (Task 4).
- Produces: `run_daily.score_to_signal(predicted_return: float, threshold: float = 0.0) -> float`, `run_daily.log_paper_trade(ticker, date, predicted_return, price, volume, log_path, fee_bps=5.0, participation_rate=1.0) -> dict` — appends one row to the CSV at `log_path` (creating it with a header if absent) and returns that row; reads the prior row's `position` from the same CSV as the next call's `initial_position`, so position carries across days.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_run_daily.py
import csv

from src.paper_trading import run_daily


def test_log_paper_trade_appends_row_and_carries_position(tmp_path):
    log_path = tmp_path / "paper_log.csv"

    first = run_daily.log_paper_trade(
        "TEST", "2024-01-01", predicted_return=0.01, price=100.0, volume=1000.0, log_path=log_path
    )
    assert first["position"] == 1.0

    second = run_daily.log_paper_trade(
        "TEST", "2024-01-02", predicted_return=-0.01, price=101.0, volume=1000.0, log_path=log_path
    )
    assert second["position"] == -1.0

    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_run_daily.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.paper_trading.run_daily'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/paper_trading/__init__.py
```
(empty file)

```python
# src/paper_trading/run_daily.py
import csv
from pathlib import Path

import alpha_engine


def score_to_signal(predicted_return, threshold=0.0):
    if predicted_return > threshold:
        return 1.0
    if predicted_return < -threshold:
        return -1.0
    return 0.0


def _read_last_position(log_path):
    log_path = Path(log_path)
    if not log_path.exists():
        return 0.0
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return float(rows[-1]["position"]) if rows else 0.0


def log_paper_trade(
    ticker, date, predicted_return, price, volume, log_path, fee_bps=5.0, participation_rate=1.0
):
    prev_position = _read_last_position(log_path)
    signal = score_to_signal(predicted_return)
    result = alpha_engine.simulate_fills(
        signal=[signal],
        prices=[price],
        volumes=[volume],
        slice_weights=[],
        fee_bps=fee_bps,
        participation_rate=participation_rate,
        initial_position=prev_position,
    )

    row = {
        "date": date,
        "ticker": ticker,
        "predicted_return": predicted_return,
        "position": result["position"][0],
        "pnl": result["pnl"][0],
        "cost": result["cost"][0],
    }

    log_path = Path(log_path)
    write_header = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return row
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_run_daily.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/paper_trading/__init__.py src/paper_trading/run_daily.py tests/test_run_daily.py
git commit -m "feat: add daily paper-trading logger with position carry"
```

---

### Task 7: Performance attribution + dashboard

**Files:**
- Create: `src/research/attribution.py`
- Create: `dashboard/app.py`
- Test: `tests/test_attribution.py`

**Interfaces:**
- Produces: `attribution.cumulative_pnl(pnl: pd.Series) -> pd.Series`, `attribution.rolling_sharpe(pnl: pd.Series, window: int = 20) -> pd.Series`, `attribution.max_drawdown(cumulative: pd.Series) -> pd.Series`, `attribution.signal_decay(predicted: pd.Series, realized: pd.Series, window: int = 20) -> pd.Series`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_attribution.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_attribution.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.research.attribution'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/research/attribution.py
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
```

```python
# dashboard/app.py
from pathlib import Path

import pandas as pd
import streamlit as st

from src.research import attribution

LOG_PATH = Path(__file__).resolve().parents[1] / "data" / "paper_log.csv"

st.title("Signal Performance Attribution")

if not LOG_PATH.exists():
    st.warning("No paper trading log yet. Run src/paper_trading/run_daily.py first.")
else:
    df = pd.read_csv(LOG_PATH, parse_dates=["date"]).set_index("date")
    cumulative = attribution.cumulative_pnl(df["pnl"])

    st.subheader("Cumulative P&L")
    st.line_chart(cumulative)

    st.subheader("Rolling Sharpe (20d)")
    st.line_chart(attribution.rolling_sharpe(df["pnl"], window=20))

    st.subheader("Drawdown")
    st.line_chart(attribution.max_drawdown(cumulative))

    st.subheader("Signal Decay (predicted vs realized correlation)")
    df["realized_return"] = df["pnl"] / df["position"].replace(0, pd.NA)
    st.line_chart(
        attribution.signal_decay(df["predicted_return"], df["realized_return"], window=20)
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_attribution.py -v`
Expected: PASS

- [ ] **Step 5: Smoke-test the dashboard**

Run: `streamlit run dashboard/app.py` and confirm it opens in a browser without exceptions (no automated test — this file is thin plotting glue over already-tested `attribution.py`; the warning-state path is easy to eyeball with no log file present yet).

- [ ] **Step 6: Commit**

```bash
git add src/research/attribution.py dashboard/app.py tests/test_attribution.py
git commit -m "feat: add performance attribution dashboard"
```
