import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

MODELS = {
    "ridge": lambda: Ridge(alpha=1.0),
    "gbrt": lambda: GradientBoostingRegressor(random_state=0),
}


def walk_forward_splits(n_samples, train_size, test_size):
    start = 0
    while start + train_size + test_size <= n_samples:
        train_idx = np.arange(start, start + train_size)
        test_idx = np.arange(start + train_size, start + train_size + test_size)
        yield train_idx, test_idx
        start += test_size


def walk_forward_predict(X, y, model_name, train_size, test_size):
    preds = np.full(len(y), np.nan)
    for train_idx, test_idx in walk_forward_splits(len(y), train_size, test_size):
        model = MODELS[model_name]()
        model.fit(X[train_idx], y[train_idx])
        preds[test_idx] = model.predict(X[test_idx])
    return preds
