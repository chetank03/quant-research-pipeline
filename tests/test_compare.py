from src.execution import compare


def test_immediate_costs_more_than_twap_which_costs_more_than_vwap():
    signal = [1.0]
    prices = [100.0]
    volumes = [1000.0]
    intraday_curve = [30, 15, 10, 15, 30]

    result = compare.compare_execution_modes(
        signal, prices, volumes, intraday_curve, fee_bps=0.0, participation_rate=1.0
    )

    assert result.loc["immediate", "total_cost"] > result.loc["twap", "total_cost"]
    assert result.loc["twap", "total_cost"] > result.loc["vwap", "total_cost"]
