import numpy as np

from src.research import train


def test_walk_forward_splits_never_leak_future():
    splits = list(train.walk_forward_splits(n_samples=50, train_size=20, test_size=10))
    assert len(splits) > 0
    for train_idx, test_idx in splits:
        assert train_idx.max() < test_idx.min()


def test_walk_forward_predict_fills_test_windows():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = rng.normal(size=50)
    preds = train.walk_forward_predict(X, y, "ridge", train_size=20, test_size=10)
    assert not np.isnan(preds[20:50]).any()
    assert np.isnan(preds[:20]).all()
