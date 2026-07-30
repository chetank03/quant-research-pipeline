import numpy as np

from src.research import train


def test_select_hyperparameters_picks_the_best_candidate():
    rng = np.random.default_rng(0)
    true_coef = np.array([5.0, -5.0, 0.0])
    X = rng.normal(size=(120, 3))
    y = X @ true_coef + rng.normal(scale=0.1, size=120)

    best = train.select_hyperparameters(X, y, "ridge", train_size=60, test_size=20)

    assert best == {"alpha": 0.1}


def test_ridge_model_includes_a_standard_scaler():
    model = train.MODELS["ridge"]()
    assert "standardscaler" in model.named_steps
