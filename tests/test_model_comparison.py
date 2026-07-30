import numpy as np
import pytest

from src.research import train


def test_information_coefficient_perfect_rank_correlation():
    preds = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    actual = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert train.information_coefficient(preds, actual) == pytest.approx(1.0)


def test_information_coefficient_ignores_nan_predictions():
    preds = np.array([np.nan, 2.0, 3.0, 4.0, 5.0])
    actual = np.array([100.0, 20.0, 30.0, 40.0, 50.0])
    assert train.information_coefficient(preds, actual) == pytest.approx(1.0)


def test_compare_models_returns_ic_and_predictions_for_each_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = rng.normal(size=80)

    results = train.compare_models(X, y, train_size=40, test_size=20)

    assert set(results.keys()) == {"ridge", "gbrt"}
    for name, r in results.items():
        assert "ic" in r and "preds" in r
        assert len(r["preds"]) == 80


def test_ic_significance_is_low_p_for_strong_rank_correlation():
    rng = np.random.default_rng(0)
    actual = rng.normal(size=200)
    preds = actual + rng.normal(scale=0.01, size=200)

    result = train.ic_significance(preds, actual, n_permutations=200, seed=1)

    assert result["ic"] > 0.9
    assert result["p_value"] < 0.05


def test_ic_significance_reports_high_p_for_unrelated_series():
    rng = np.random.default_rng(2)
    actual = rng.normal(size=200)
    preds = rng.normal(size=200)

    result = train.ic_significance(preds, actual, n_permutations=200, seed=3)

    assert result["p_value"] > 0.1
