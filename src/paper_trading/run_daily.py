import csv
from pathlib import Path

import alpha_engine


def score_to_signal(predicted_return, threshold=0.0):
    if predicted_return > threshold:
        return 1.0
    if predicted_return < -threshold:
        return -1.0
    return 0.0


def _read_last_state(log_path, ticker):
    log_path = Path(log_path)
    if not log_path.exists() or log_path.stat().st_size == 0:
        return None
    with open(log_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["ticker"] == ticker]
    if not rows:
        return None
    last = rows[-1]
    return float(last["position"]), float(last["price"])


def log_paper_trade(
    ticker, date, predicted_return, price, volume, log_path, fee_bps=5.0, participation_rate=1.0
):
    prior = _read_last_state(log_path, ticker)
    prev_position, prev_price = prior if prior is not None else (0.0, price)

    signal = score_to_signal(predicted_return)
    result = alpha_engine.simulate_fills(
        signal=[signal],
        prices=[price],
        volumes=[volume],
        slice_weights=[],
        curve_shares=[],
        fee_bps=fee_bps,
        participation_rate=participation_rate,
        initial_position=prev_position,
        initial_price=prev_price,
    )

    row = {
        "date": date,
        "ticker": ticker,
        "predicted_return": predicted_return,
        "price": price,
        "position": result["position"][0],
        "pnl": result["pnl"][0],
        "cost": result["cost"][0],
    }

    log_path = Path(log_path)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return row
