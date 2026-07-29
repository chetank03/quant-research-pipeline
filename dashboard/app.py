import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src.research import attribution

LOG_PATH = Path(__file__).resolve().parents[1] / "data" / "paper_log.csv"

st.title("Signal Performance Attribution")

if not LOG_PATH.exists():
    st.warning("No paper trading log yet. Run src/paper_trading/run_daily.py first.")
else:
    df = pd.read_csv(LOG_PATH, parse_dates=["date"]).set_index("date")

    if "price" not in df.columns:
        st.error("Log file is from an older schema (missing 'price' column) — delete data/paper_log.csv and re-run the pipeline.")
        st.stop()

    tickers = sorted(df["ticker"].unique())
    selected = st.selectbox("Ticker", tickers) if len(tickers) > 1 else tickers[0]
    df = df[df["ticker"] == selected]

    cumulative = attribution.cumulative_pnl(df["pnl"])

    st.subheader("Cumulative P&L")
    st.line_chart(cumulative)

    st.subheader("Rolling Sharpe (20d)")
    st.line_chart(attribution.rolling_sharpe(df["pnl"], window=20))

    st.subheader("Drawdown")
    st.line_chart(attribution.max_drawdown(cumulative))

    st.subheader("Signal Decay (predicted vs realized correlation)")
    realized_return = df["price"].pct_change().shift(-1)
    st.line_chart(attribution.signal_decay(df["predicted_return"], realized_return, window=20))
