import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

MODELS = {
    "ridge": lambda: Ridge(alpha=1.0),
    "gbrt": lambda: GradientBoostingRegressor(random_state=0),
}


def walk_forward_splits(n_samples, train_size, test_size):
    start = 0
    covered_to = 0
    while start + train_size + test_size <= n_samples:
        train_idx = np.arange(start, start + train_size)
        test_idx = np.arange(start + train_size, start + train_size + test_size)
        covered_to = test_idx[-1] + 1
        yield train_idx, test_idx
        start += test_size

    # If test_size doesn't evenly divide (n_samples - train_size), the fixed-step
    # loop above leaves the most recent rows uncovered. Anchor one final fold to
    # the end so the latest window (what callers need for "today's" prediction)
    # always gets a prediction.
    if 0 < covered_to < n_samples:
        test_idx = np.arange(n_samples - test_size, n_samples)
        train_idx = np.arange(n_samples - test_size - train_size, n_samples - test_size)
        yield train_idx, test_idx


def walk_forward_predict(X, y, model_name, train_size, test_size):
    preds = np.full(len(y), np.nan)
    for train_idx, test_idx in walk_forward_splits(len(y), train_size, test_size):
        model = MODELS[model_name]()
        model.fit(X[train_idx], y[train_idx])
        preds[test_idx] = model.predict(X[test_idx])
    return preds


def information_coefficient(preds, actual):
    predicted = pd.Series(preds)
    realized = pd.Series(actual)
    valid = predicted.notna() & realized.notna()
    if valid.sum() < 2:
        return np.nan
    return predicted[valid].rank().corr(realized[valid].rank())


def ic_significance(preds, actual, n_permutations=1000, seed=0):
    predicted = pd.Series(preds)
    realized = pd.Series(actual)
    valid = predicted.notna() & realized.notna()
    if valid.sum() < 2:
        return {"ic": np.nan, "p_value": np.nan}

    predicted_ranks = predicted[valid].rank().to_numpy()
    realized_values = realized[valid].to_numpy()
    observed_ic = pd.Series(predicted_ranks).corr(pd.Series(realized_values).rank())

    rng = np.random.default_rng(seed)
    extreme_count = 0
    for _ in range(n_permutations):
        shuffled = rng.permutation(realized_values)
        permuted_ic = pd.Series(predicted_ranks).corr(pd.Series(shuffled).rank())
        if abs(permuted_ic) >= abs(observed_ic):
            extreme_count += 1

    return {"ic": observed_ic, "p_value": extreme_count / n_permutations}


def compare_models(X, y, train_size, test_size):
    results = {}
    for name in MODELS:
        preds = walk_forward_predict(X, y, name, train_size, test_size)
        results[name] = {"ic": information_coefficient(preds, y), "preds": preds}
    return results
