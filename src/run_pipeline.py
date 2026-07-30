from pathlib import Path

import numpy as np

# alpha_engine (via compare/run_daily) must be imported before sklearn (via
# train) - on this machine's Python 3.9 build, loading sklearn first and then
# importing the alpha_engine pybind11 extension segfaults the interpreter
# (reproducible ABI/DLL-load-order conflict, not fixed by python_requires
# alone since that only guards `pip install`, not direct interpreter use).
from src.execution import compare
from src.paper_trading import run_daily
from src.research import ingest, features, train, intraday

TICKERS = ["SPY", "QQQ", "AAPL", "MSFT"]
LOG_PATH = Path(__file__).resolve().parents[1] / "data" / "paper_log.csv"


def build_dataset(ticker):
    ingest.cache_daily(ticker)
    prices = ingest.load_daily(ticker)
    feats = features.build_features(prices)
    target = prices["Close"].pct_change().shift(-1).rename("target")

    combined = feats.join(target).dropna()
    X = combined.drop(columns=["target"]).to_numpy()
    y = combined["target"].to_numpy()
    return prices, combined, X, y


TRAIN_WINDOW = 252
TEST_WINDOW = 20
ORDER_PCT_OF_VOLUME = 0.02


def build_intraday_curve(ticker):
    try:
        ingest.cache_intraday(ticker)
        intraday_df = ingest.load_intraday(ticker)
        if intraday_df.empty or not intraday_df["Volume"].sum():
            raise ValueError("empty or all-zero intraday volume")
        return intraday.build_volume_curve(intraday_df, n_buckets=5)
    except Exception as exc:
        print(f"{ticker}: intraday fetch failed ({exc}), falling back to a U-shaped curve")
        return [30, 15, 10, 15, 30]


def run_for_ticker(ticker):
    prices, combined, X, y = build_dataset(ticker)
    if len(y) < TRAIN_WINDOW + TEST_WINDOW:
        print(f"{ticker}: not enough history, skipping")
        return

    results = train.compare_models(X, y, TRAIN_WINDOW, TEST_WINDOW)
    scored = {name: r["ic"] for name, r in results.items()}
    best_model = max(scored, key=lambda name: scored[name] if not np.isnan(scored[name]) else -np.inf)
    preds = results[best_model]["preds"]
    rounded_scores = {name: round(ic, 4) for name, ic in scored.items()}
    print(f"{ticker} model comparison (IC): {rounded_scores} -> using {best_model}")

    window = combined.index[-20:]
    sample_prices = prices.loc[window, "Close"].tolist()
    sample_volumes = prices.loc[window, "Volume"].tolist()
    sample_signal = (np.sign(preds[-20:]) * np.array(sample_volumes) * ORDER_PCT_OF_VOLUME).tolist()
    intraday_curve = build_intraday_curve(ticker)

    comparison = compare.compare_execution_modes(
        sample_signal, sample_prices, sample_volumes, intraday_curve
    )
    print(f"\n{ticker} execution comparison:\n{comparison}")

    last_date = combined.index[-1]
    last_price = float(prices.loc[last_date, "Close"])
    last_volume = float(prices.loc[last_date, "Volume"])
    last_prediction = float(preds[-1])

    row = run_daily.log_paper_trade(
        ticker, str(last_date.date()), last_prediction, last_price, last_volume, LOG_PATH
    )
    print(f"{ticker} paper trade logged: {row}")


def main():
    for ticker in TICKERS:
        run_for_ticker(ticker)


if __name__ == "__main__":
    main()
