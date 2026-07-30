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
    daily_path = ingest.DATA_DIR / "daily" / f"{ticker}.parquet"
    if not daily_path.exists():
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
MIN_ROWS = 2 * (TRAIN_WINDOW + TEST_WINDOW)
ORDER_PCT_OF_VOLUME = 0.001


def build_intraday_curve(ticker):
    try:
        intraday_path = ingest.DATA_DIR / "intraday" / f"{ticker}.parquet"
        if not intraday_path.exists():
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
    if len(y) < MIN_ROWS:
        print(f"{ticker}: not enough history, skipping")
        return

    split_point = len(y) // 2
    X_tune, y_tune = X[:split_point], y[:split_point]
    X_eval, y_eval = X[split_point:], y[split_point:]

    best_params = {
        name: train.select_hyperparameters(X_tune, y_tune, name, TRAIN_WINDOW, TEST_WINDOW)
        for name in train.MODELS
    }

    eval_results = {}
    for name in train.MODELS:
        preds = train.walk_forward_predict(
            X_eval, y_eval, name, TRAIN_WINDOW, TEST_WINDOW, **best_params[name]
        )
        sig = train.ic_significance(preds, y_eval)
        eval_results[name] = {
            "ic": sig["ic"],
            "p_value": sig["p_value"],
            "preds": preds,
            "params": best_params[name],
        }

    scored = {name: r["ic"] for name, r in eval_results.items()}
    best_model = max(scored, key=lambda name: scored[name] if not np.isnan(scored[name]) else -np.inf)
    preds = eval_results[best_model]["preds"]

    summary = {
        name: {
            "ic": round(r["ic"], 4) if not np.isnan(r["ic"]) else r["ic"],
            "p": round(r["p_value"], 3) if not np.isnan(r["p_value"]) else r["p_value"],
            "params": r["params"],
        }
        for name, r in eval_results.items()
    }
    print(f"{ticker} model comparison: {summary} -> using {best_model}")
    best_p = eval_results[best_model]["p_value"]
    best_ic = eval_results[best_model]["ic"]
    if np.isnan(best_p) or best_p > 0.05:
        print(f"{ticker}: selected model's IC is not statistically significant at p<0.05")
    elif best_ic < 0:
        print(f"{ticker}: selected model's IC is significantly NEGATIVE - the signal is anti-predictive, not tradable as-is")

    window = combined.index[split_point:][-20:]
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
