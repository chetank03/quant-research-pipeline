import pytest

from src.execution import compare


def test_vwap_matches_immediate_floor_and_beats_mismatched_twap():
    signal = [1.0]
    prices = [100.0]
    volumes = [1000.0]
    intraday_curve = [30, 15, 10, 15, 30]

    result = compare.compare_execution_modes(
        signal, prices, volumes, intraday_curve, fee_bps=0.0, participation_rate=1.0
    )

    # Cost per slice is participation_rate * price * trade^2 * weight^2 / (volume * share),
    # so total cost = floor * sum(weight^2 / share), where floor = participation_rate * price
    # * trade^2 / volume. By Cauchy-Schwarz that sum is >= 1, with equality iff weight == share.
    # That holds for both "immediate" (one slice, weight=share=1) and "vwap" (weight=share=curve),
    # so they tie at the floor; "twap" (uniform weights against this skewed curve) exceeds it.
    assert result.loc["twap", "total_cost"] > result.loc["vwap", "total_cost"]
    assert result.loc["twap", "total_cost"] > result.loc["immediate", "total_cost"]
    assert result.loc["vwap", "total_cost"] == pytest.approx(result.loc["immediate", "total_cost"])
