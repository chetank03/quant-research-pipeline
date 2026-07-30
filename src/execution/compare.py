import pandas as pd

import alpha_engine


def _twap_weights(n_slices=5):
    return [1.0 / n_slices] * n_slices


def _vwap_weights(intraday_volume_curve):
    total = sum(intraday_volume_curve)
    return [v / total for v in intraday_volume_curve]


IMMEDIATE_LIQUIDITY_FRACTION = 0.05


def compare_execution_modes(
    signal, prices, volumes, intraday_volume_curve, fee_bps=5.0, participation_rate=1.0
):
    real_curve_shares = _vwap_weights(intraday_volume_curve)
    scaled_immediate_volumes = [v * IMMEDIATE_LIQUIDITY_FRACTION for v in volumes]

    modes = {
        "immediate": ([], [], scaled_immediate_volumes),
        "twap": (_twap_weights(), real_curve_shares, list(volumes)),
        "vwap": (real_curve_shares, real_curve_shares, list(volumes)),
    }

    rows = []
    for name, (weights, shares, mode_volumes) in modes.items():
        result = alpha_engine.simulate_fills(
            signal=list(signal),
            prices=list(prices),
            volumes=mode_volumes,
            slice_weights=weights,
            curve_shares=shares,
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
