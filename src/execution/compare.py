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
