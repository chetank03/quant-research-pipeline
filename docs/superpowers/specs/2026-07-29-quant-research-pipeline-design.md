# quant-research-pipeline — Design

## Purpose

Portfolio project demonstrating the full quant research loop for an algo-developer
application (HRT): mine market data for predictive signals, train models with
walk-forward validation, backtest through a C++ execution simulator, then run
live paper trading with daily performance attribution.

## Scope

Full pipeline, all 7 stages, each built as thin as possible. Deepen a specific
stage later only if an interview conversation calls for it. Explicitly out of
scope: real order-book/microstructure simulation, multi-asset portfolio
construction, a database (Parquet files are the store), cloud deployment,
hyperparameter search infra.

## Universe & data source

Small fixed list of liquid US names: SPY, QQQ, AAPL, MSFT, plus 3-4 more
large-caps. Data via `yfinance` (free, no API key): daily OHLCV history, plus
a rolling 60-day 1-minute cache used only to build the VWAP intraday volume
curve.

## Components

### 1. Data layer — `src/research/ingest.py`
yfinance → Parquet cache: `data/daily/{ticker}.parquet`,
`data/intraday/{ticker}.parquet`. Idempotent overwrite on re-run; no dedup
logic needed since refetching is cheap.

### 2. Features — `src/research/features.py`
Momentum (5/20/60-day return), mean-reversion (z-scored distance from 20-day
MA), realized volatility (20-day rolling std of returns), volume /
dollar-volume. Pure pandas functions, one per family. Every feature at date
`t` is lag-shifted to only use data through `t`.

### 3. Model + walk-forward — `src/research/train.py`
Ridge regression and a gradient-boosted tree (scikit-learn) predicting
next-day return. Walk-forward split: expanding-window train, fixed-size
forward test window, slide forward. Invariant: for every split,
`max(train_idx) < min(test_idx)`.

### 4. C++ execution engine — `cpp/engine.cpp` (pybind11)
Single entry point: `simulate_fills(signal, prices, volumes, mode, fee_bps,
participation_rate) -> fills/pnl`. Slippage: linear in participation rate
(order size ÷ bar volume) — the standard simple model. `mode` selects
immediate / TWAP / VWAP slicing. Built via CMake + pybind11, imported as
`alpha_engine` from Python.

### 5. Execution comparison — `src/execution/compare.py`
Runs the same signal through `simulate_fills` in all three modes, tabulates
realized cost per method.

### 6. Paper trading loop — `src/paper_trading/run_daily.py`
Run once a day (manually, or later via Task Scheduler): fetch today's bar,
score the trained model, place the paper order through the same C++ engine
(immediate mode), append predicted-vs-realized to `data/paper_log.csv`. No
broker integration — paper by construction.

### 7. Dashboard — `dashboard/app.py` (Streamlit)
Reads `paper_log.csv` + backtest output. Plots cumulative P&L, rolling
Sharpe, drawdown, and signal decay (rolling correlation of predicted vs.
realized return over the trailing N days).

## Testing

- `tests/test_walkforward.py` — assert-based check of the
  `max(train_idx) < min(test_idx)` invariant across generated splits.
- `tests/test_engine.py` (pytest calling the pybind11 module directly) — fee
  and slippage arithmetic checked against a hand-computed example.
- `tests/test_features.py` — no feature at time `t` depends on data after
  `t` (lag-shift sanity check).

## Repo layout

```
quant-research-pipeline/
  data/                  (gitignored)
  src/research/          ingest.py, features.py, train.py
  src/execution/         compare.py
  src/paper_trading/     run_daily.py
  cpp/                   engine.cpp, CMakeLists.txt
  dashboard/             app.py
  tests/
  docs/superpowers/specs/
```
