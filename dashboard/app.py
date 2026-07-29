from pathlib import Path

import numpy as np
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
    df["realized_return"] = df["pnl"] / df["position"].replace(0, np.nan)
    st.line_chart(
        attribution.signal_decay(df["predicted_return"], df["realized_return"], window=20)
    )
