import pytest

import alpha_engine


def test_simulate_fills_immediate_hand_computed():
    result = alpha_engine.simulate_fills(
        signal=[1.0],
        prices=[100.0],
        volumes=[1000.0],
        slice_weights=[],
        curve_shares=[],
        fee_bps=10.0,
        participation_rate=1.0,
    )
    assert result["position"][0] == pytest.approx(1.0)
    assert result["cost"][0] == pytest.approx(0.2)
    assert result["pnl"][0] == pytest.approx(-0.2)


def test_simulate_fills_carries_initial_position():
    result = alpha_engine.simulate_fills(
        signal=[0.5],
        prices=[100.0],
        volumes=[1000.0],
        slice_weights=[],
        curve_shares=[],
        fee_bps=0.0,
        participation_rate=0.0,
        initial_position=1.0,
    )
    assert result["position"][0] == pytest.approx(0.5)


def test_simulate_fills_marks_to_market_against_initial_price():
    result = alpha_engine.simulate_fills(
        signal=[1.0],
        prices=[110.0],
        volumes=[1000.0],
        slice_weights=[],
        curve_shares=[],
        fee_bps=0.0,
        participation_rate=0.0,
        initial_position=1.0,
        initial_price=100.0,
    )
    assert result["cost"][0] == pytest.approx(0.0)
    assert result["pnl"][0] == pytest.approx(10.0)


def test_simulate_fills_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        alpha_engine.simulate_fills(
            signal=[1.0, -1.0],
            prices=[100.0],
            volumes=[1000.0],
            slice_weights=[],
            curve_shares=[],
            fee_bps=0.0,
            participation_rate=0.0,
        )


def test_simulate_fills_handles_empty_input():
    result = alpha_engine.simulate_fills(
        signal=[], prices=[], volumes=[], slice_weights=[], curve_shares=[],
        fee_bps=5.0, participation_rate=1.0,
    )
    assert result["position"] == []
    assert result["pnl"] == []
    assert result["cost"] == []
