# quant-research-pipeline

[![CI](https://github.com/chetank03/quant-research-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/chetank03/quant-research-pipeline/actions/workflows/ci.yml)

A quant research pipeline covering data ingestion, feature engineering,
walk-forward-validated model training, a C++/pybind11 execution simulator,
execution-method comparison (immediate/TWAP/VWAP), a daily paper-trading
loop, and a performance-attribution dashboard.

## Tech stack

- Python (pandas, numpy, scikit-learn, yfinance)
- C++ execution simulator exposed to Python via pybind11 (`alpha_engine`)
- Streamlit for the attribution dashboard
- pytest for tests

## Setup

```
pip install -r requirements.txt
python setup.py build_ext --inplace
```

The C++ extension requires Python 3.10+. A pybind11/scikit-learn ABI conflict
has been observed on Python 3.9 on this machine: importing `sklearn` before
importing the built `alpha_engine` extension in the same process segfaults
the interpreter. `python_requires=">=3.10"` in `setup.py` documents this for
`pip install`, but it does not stop someone from invoking
`python3.9 setup.py build_ext --inplace` directly, nor does it reorder
imports for you elsewhere - if you add new entry points, import anything
that pulls in `alpha_engine` (`src.execution.compare`,
`src.paper_trading.run_daily`) before anything that pulls in `sklearn`
(`src.research.train`).

## Tests

```
pytest
```

## Running the full pipeline

```
python -m src.run_pipeline
```

This ingests daily data for a fixed ticker list, builds features, compares
Ridge and GBRT via walk-forward Information Coefficient and uses the
better model per ticker, compares execution modes, and appends a paper
trade to `data/paper_log.csv`. Each ticker's daily bars are fetched from
yfinance once and cached to `data/daily/<ticker>.parquet`; subsequent runs
reuse that cached snapshot rather than re-fetching, so reported IC and
p-values stay reproducible across runs. Delete a ticker's parquet file to
force a fresh fetch.

Each ticker's history is split in half: Ridge's and GBRT's hyperparameters
are selected by walk-forward IC on the first (tuning) half, and the IC
and permutation-test p-value reported for the winning model are computed
only on the second (evaluation) half, which also drives the trading
signal used for the paper trade. The execution-comparison table caps how
much of a day's volume an immediate single-clip trade can realistically
access, instead of assuming it can absorb an arbitrarily large clip at
one price.

## Dashboard

```
streamlit run dashboard/app.py
```

Reads `data/paper_log.csv` and shows cumulative P&L, rolling Sharpe,
drawdown, and signal decay.
