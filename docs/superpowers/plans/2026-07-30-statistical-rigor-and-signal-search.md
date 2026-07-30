# Statistical Rigor + Bounded Signal Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add statistical significance testing for model comparison, fix the VWAP/immediate execution-cost tie with a realistic liquidity assumption, add walk-forward hyperparameter selection with a correct tune/eval split, and add one new feature (RSI) as a bounded, honest signal-search attempt.

**Architecture:** Four independently-buildable capabilities (Tasks 10-13), each extending an existing module with no interface removal, followed by one integration task (Task 14) that wires all of them into `run_pipeline.py` and updates the README.

**Tech Stack:** Same as the existing project — pandas, NumPy, scikit-learn, pytest. No new dependencies.

## Global Constraints

- Python 3.10+, Windows/PowerShell dev environment.
- All tests via plain `pytest`, no test framework beyond it.
- Commits: one logical change each, short imperative subject line, no body unless the why is non-obvious, no AI attribution / co-author trailers.
- `data/` is gitignored — nothing under it is ever committed.
- `alpha_engine.simulate_fills`'s `curve_shares` argument (when non-empty) must sum to 1.0 — this is enforced by the C++ engine and must not be worked around; the immediate-liquidity fix in Task 11 achieves its effect by scaling the `volumes` argument instead, not by violating this constraint.
- Any hand-computed expected value in a test must be verified by actually running the code before trusting it — this project's history has repeatedly found hand-derived numbers in plan/brief text to be wrong; the plan text here is a starting point, not ground truth.

---

### Task 10: IC statistical significance (permutation test)

**Files:**
- Modify: `src/research/train.py`
- Test: `tests/test_model_comparison.py` (extend the existing file)

**Interfaces:**
- Consumes: existing `information_coefficient` is NOT reused internally (this function computes its own observed IC the same way, to keep it self-contained) — no change to `information_coefficient`'s existing signature or behavior.
- Produces: `train.ic_significance(preds: np.ndarray, actual: np.ndarray, n_permutations: int = 1000, seed: int = 0) -> dict` with keys `"ic"` (float, NaN if fewer than 2 valid pairs) and `"p_value"` (float, fraction of `n_permutations` random shuffles of `actual` whose rank-correlation magnitude with `preds` meets or exceeds the observed IC's magnitude — two-sided, seeded for reproducibility).

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_model_comparison.py`:

```python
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
```

The second test's exact p-value depends on the specific seeds (two independent noise series will usually, but not with 100% certainty, be non-significant). Before trusting this test, run it once with these seeds; if it happens to fail because this particular seed pair produced a spuriously low p-value, try adjacent seed values (e.g. `seed=4`, `seed=5` for the RNG, or a different `seed=` for `ic_significance`) until you have a combination that passes reliably, then lock those seeds in. Do not loosen the `0.1` threshold to force a pass — fix the seed choice instead.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_model_comparison.py -v`
Expected: FAIL — `AttributeError: module 'src.research.train' has no attribute 'ic_significance'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/research/train.py` (do not modify `information_coefficient`, `MODELS`, `walk_forward_splits`, `walk_forward_predict`, or `compare_models` in this task):

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_model_comparison.py -v`
Expected: PASS (all tests in the file, including the pre-existing `information_coefficient`/`compare_models` tests, unchanged)

- [ ] **Step 5: Commit**

```bash
git add src/research/train.py tests/test_model_comparison.py
git commit -m "feat: add permutation-test significance for walk-forward IC"
```

---

### Task 11: Fix the VWAP/immediate execution-cost tie

**Files:**
- Modify: `src/execution/compare.py`
- Test: `tests/test_compare.py` (replace the existing test's assertions)

**Interfaces:**
- No change to `compare_execution_modes`'s public signature. Internally, "immediate" mode now scales the `volumes` array it passes to `alpha_engine.simulate_fills` by a new module constant `IMMEDIATE_LIQUIDITY_FRACTION = 0.05`, instead of changing `curve_shares` (which must sum to 1.0 per the engine's existing validation — do not attempt to make "immediate" use a non-unit-sum `curve_shares`, it will raise `ValueError`).

- [ ] **Step 1: Write the failing test**

Replace the existing test in `tests/test_compare.py` (the current `test_vwap_matches_immediate_floor_and_beats_mismatched_twap`, which asserted `vwap == immediate`, is being deliberately superseded — this task changes that exact behavior) with:

```python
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
```

This ordering (`immediate > twap > vwap`) is the intended real-world-realistic result of capping immediate's available liquidity to a small fraction of the day's volume. Run this test against your Step 3 implementation before trusting it — if the ordering doesn't hold for this specific curve, recompute by hand from the cost formula (`cost_total = participation_rate * price * trade^2 * sum(weight_s^2 / share_s)` per slice, summed) before changing the assertion, the same way prior deviations in this project were investigated rather than papered over.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_compare.py -v`
Expected: FAIL — with the *old* code, `immediate == vwap`, so `result.loc["immediate", "total_cost"] > result.loc["twap", "total_cost"]` is false (immediate is currently at the same floor as vwap, below twap).

- [ ] **Step 3: Write minimal implementation**

Replace `src/execution/compare.py`'s `compare_execution_modes` function (keep `_twap_weights` and `_vwap_weights` unchanged):

```python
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
```

Note `"immediate"` keeps `curve_shares=[]` (valid — the engine falls back to `shares = weights = {1.0}`, which sums to 1.0) and instead gets its realism fix through the pre-scaled `volumes` list, so no engine-side validation is touched.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_compare.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/execution/compare.py tests/test_compare.py
git commit -m "fix: cap immediate execution to a realistic slice of daily liquidity"
```

---

### Task 12: New feature — 14-day RSI

**Files:**
- Modify: `src/research/features.py`
- Test: `tests/test_features.py` (no new test needed — see Step 4)

**Interfaces:**
- `features.build_features` gains one more output column, `rsi_14`, alongside the existing six. No signature change.

- [ ] **Step 1: Write the implementation**

Add to `src/research/features.py` (a helper plus one new line in `build_features`; keep every existing line unchanged):

```python
def _rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))
```

Then add `feats["rsi_14"] = _rsi(close, window=14)` as the last line of `build_features`, before the `return feats`.

- [ ] **Step 2: Run the existing lookahead test — it must still pass unmodified**

Run: `pytest tests/test_features.py -v`
Expected: PASS. `test_features_no_lookahead` compares `full.loc[cutoff]` against `truncated.loc[cutoff]` generically across whatever columns `build_features` returns (it does not hardcode column names), so it automatically covers `rsi_14` for free. If it fails, `_rsi`'s use of `.diff()`/`.ewm()` is not purely backward-looking as written — do not proceed until this passes; there should be no need to change the formula above if copied exactly.

- [ ] **Step 3: Sanity-check the RSI values manually (no test file needed for this)**

Run a quick manual check that `rsi_14` values fall in `[0, 100]` and are `NaN` for the first ~14 rows of any series (expected, matches the existing `mom_60` warm-up pattern) — e.g. `python -c "from src.research import features; import pandas as pd, numpy as np; idx=pd.date_range('2024-01-01', periods=60); close=pd.Series(100+np.random.default_rng(0).normal(size=60).cumsum(), index=idx); df=pd.DataFrame({'Close': close, 'Volume': 1000}); f=features.build_features(df); print(f['rsi_14'].describe())"`. Report the min/max in your report to confirm they're within `[0, 100]`.

- [ ] **Step 4: Commit**

```bash
git add src/research/features.py
git commit -m "feat: add 14-day RSI feature"
```

---

### Task 13: Parameterized models + walk-forward hyperparameter selection

**Files:**
- Modify: `src/research/train.py`
- Test: `tests/test_hyperparameter_selection.py` (new file)

**Interfaces:**
- Consumes: existing `walk_forward_splits`, `information_coefficient` (unchanged).
- Modifies: `MODELS`'s factory lambdas now accept keyword parameters (`Ridge`'s `alpha`, `GradientBoostingRegressor`'s `max_depth`) with the SAME defaults as today (`alpha=1.0`, `max_depth=3` — sklearn's own default for `GradientBoostingRegressor`, so behavior is unchanged when called with no extra kwargs). `walk_forward_predict` gains `**model_params`, forwarded to the model factory — existing callers that pass no extra kwargs are unaffected.
- Produces: `train.PARAM_GRIDS: dict[str, list[dict]]` (candidate parameter sets per model name) and `train.select_hyperparameters(X: np.ndarray, y: np.ndarray, model_name: str, train_size: int, test_size: int) -> dict` (the candidate from `PARAM_GRIDS[model_name]` with the highest walk-forward `information_coefficient`; ties broken by grid order).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_hyperparameter_selection.py
import numpy as np

from src.research import train


def test_select_hyperparameters_picks_the_best_candidate():
    rng = np.random.default_rng(0)
    true_coef = np.array([5.0, -5.0, 0.0])
    X = rng.normal(size=(120, 3))
    y = X @ true_coef + rng.normal(scale=0.1, size=120)

    best = train.select_hyperparameters(X, y, "ridge", train_size=60, test_size=20)

    assert best in train.PARAM_GRIDS["ridge"]
```

This constructs a strong, low-noise linear relationship where you should verify (by running `train.compare_models`-style walk-forward IC for each candidate `alpha` in `PARAM_GRIDS["ridge"]` against this exact `X`/`y`) which specific `alpha` actually wins, then tighten the assertion to `assert best == {"alpha": <the value you observed winning>}` instead of the weaker `in` check — the weaker check only confirms the function returns *some* valid candidate, not that it's actually selecting correctly. Do this before moving to Step 4.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_hyperparameter_selection.py -v`
Expected: FAIL — `AttributeError: module 'src.research.train' has no attribute 'select_hyperparameters'`

- [ ] **Step 3: Write minimal implementation**

Replace the existing `MODELS` dict and `walk_forward_predict` function in `src/research/train.py`, and add `PARAM_GRIDS`/`select_hyperparameters` (keep `walk_forward_splits`, `information_coefficient`, `ic_significance`, `compare_models` unchanged — `compare_models` still calls `walk_forward_predict(X, y, name, train_size, test_size)` with no extra kwargs, which continues to work since the new `**model_params` defaults to empty):

```python
MODELS = {
    "ridge": lambda alpha=1.0: Ridge(alpha=alpha),
    "gbrt": lambda max_depth=3: GradientBoostingRegressor(max_depth=max_depth, random_state=0),
}

PARAM_GRIDS = {
    "ridge": [{"alpha": a} for a in [0.1, 1.0, 10.0]],
    "gbrt": [{"max_depth": d} for d in [2, 3, 4]],
}


def walk_forward_predict(X, y, model_name, train_size, test_size, **model_params):
    preds = np.full(len(y), np.nan)
    for train_idx, test_idx in walk_forward_splits(len(y), train_size, test_size):
        model = MODELS[model_name](**model_params)
        model.fit(X[train_idx], y[train_idx])
        preds[test_idx] = model.predict(X[test_idx])
    return preds


def select_hyperparameters(X, y, model_name, train_size, test_size):
    best_params, best_ic = PARAM_GRIDS[model_name][0], -np.inf
    for params in PARAM_GRIDS[model_name]:
        preds = walk_forward_predict(X, y, model_name, train_size, test_size, **params)
        ic = information_coefficient(preds, y)
        if not np.isnan(ic) and ic > best_ic:
            best_ic, best_params = ic, params
    return best_params
```

- [ ] **Step 4: Run test to verify it passes, and run the full existing suite**

Run: `pytest tests/test_hyperparameter_selection.py -v` — PASS.
Run: `pytest -v` (bare, full suite) — all existing tests (including `tests/test_walkforward.py` and `tests/test_model_comparison.py`) must still pass unchanged, confirming `walk_forward_predict`'s new `**model_params` parameter didn't break any existing no-kwargs caller.

- [ ] **Step 5: Commit**

```bash
git add src/research/train.py tests/test_hyperparameter_selection.py
git commit -m "feat: add walk-forward hyperparameter selection over a small grid"
```

---

### Task 14: Wire significance testing, the tune/eval split, and hyperparameter selection into the driver

**Files:**
- Modify: `src/run_pipeline.py`
- Modify: `tests/test_run_pipeline.py` (the existing synthetic fixture needs more rows — see Step 1)
- Modify: `README.md`

**Interfaces:**
- Consumes: `train.select_hyperparameters`, `train.walk_forward_predict` (with `**params`), `train.ic_significance`, `train.MODELS` (Tasks 10 & 13). No change to `execution.compare.compare_execution_modes`'s call signature (Task 11's fix is internal to that function). `features.build_features`'s extra `rsi_14` column (Task 12) flows through automatically since `run_pipeline.py` already consumes whatever columns `build_features` returns.

- [ ] **Step 1: Update the existing pipeline test's fixture size**

The tune/eval split below requires each half of a ticker's history to independently clear `TRAIN_WINDOW + TEST_WINDOW = 272` rows, so the full guard becomes `len(y) < 2 * (TRAIN_WINDOW + TEST_WINDOW) = 544`. `tests/test_run_pipeline.py`'s existing synthetic fixture (currently sized to clear the old `272`-row guard from a prior round) needs to grow again. Increase the fixture's period count (check the current value in the test file, then increase it — e.g. to 700 calendar days) until `len(y) >= 544` after `build_features`'s warm-up and the 1-row target shift are accounted for (the same `N - 61` arithmetic used in prior rounds: `mom_60`'s 60-row lookback plus the 1-row `shift(-1)` target). Verify the exact resulting `len(y)` by computation before finalizing the fixture size, don't guess.

- [ ] **Step 2: Rewrite `run_for_ticker`**

Replace the existing `run_for_ticker` function in `src/run_pipeline.py` with:

```python
TRAIN_WINDOW = 252
TEST_WINDOW = 20
MIN_ROWS = 2 * (TRAIN_WINDOW + TEST_WINDOW)


def run_for_ticker(ticker):
    prices, combined, X, y = build_dataset(ticker)
    if len(y) < MIN_ROWS:
        print(f"{ticker}: not enough history, skipping")
        return

    split_point = len(y) // 2
    X_tune, y_tune = X[:split_point], y[:split_point]
    X_eval, y_eval = X[split_point:], y[split_point:]

    best_params = {
        name: train.select_hyperparameters(X_tune, y_tune, name, TRAIN_WINDOW, TEST_WINDOW)
        for name in train.MODELS
    }

    eval_results = {}
    for name in train.MODELS:
        preds = train.walk_forward_predict(
            X_eval, y_eval, name, TRAIN_WINDOW, TEST_WINDOW, **best_params[name]
        )
        sig = train.ic_significance(preds, y_eval)
        eval_results[name] = {
            "ic": sig["ic"],
            "p_value": sig["p_value"],
            "preds": preds,
            "params": best_params[name],
        }

    scored = {name: r["ic"] for name, r in eval_results.items()}
    best_model = max(scored, key=lambda name: scored[name] if not np.isnan(scored[name]) else -np.inf)
    preds = eval_results[best_model]["preds"]

    summary = {
        name: {
            "ic": round(r["ic"], 4) if not np.isnan(r["ic"]) else r["ic"],
            "p": round(r["p_value"], 3) if not np.isnan(r["p_value"]) else r["p_value"],
            "params": r["params"],
        }
        for name, r in eval_results.items()
    }
    print(f"{ticker} model comparison: {summary} -> using {best_model}")
    best_p = eval_results[best_model]["p_value"]
    if np.isnan(best_p) or best_p > 0.05:
        print(f"{ticker}: selected model's IC is not statistically significant at p<0.05")

    window = combined.index[split_point:][-20:]
    sample_prices = prices.loc[window, "Close"].tolist()
    sample_volumes = prices.loc[window, "Volume"].tolist()
    sample_signal = (np.sign(preds[-20:]) * np.array(sample_volumes) * ORDER_PCT_OF_VOLUME).tolist()
    intraday_curve = build_intraday_curve(ticker)

    comparison = compare.compare_execution_modes(
        sample_signal, sample_prices, sample_volumes, intraday_curve
    )
    print(f"\n{ticker} execution comparison:\n{comparison}")

    last_date = combined.index[-1]
    last_price = float(prices.loc[last_date, "Close"])
    last_volume = float(prices.loc[last_date, "Volume"])
    last_prediction = float(preds[-1])

    row = run_daily.log_paper_trade(
        ticker, str(last_date.date()), last_prediction, last_price, last_volume, LOG_PATH
    )
    print(f"{ticker} paper trade logged: {row}")
```

Check that `ORDER_PCT_OF_VOLUME` and `build_intraday_curve` (from prior rounds) are still defined elsewhere in the file unchanged — this rewrite only replaces `run_for_ticker`'s body, not the rest of the module. `np` and `train`/`compare`/`run_daily` are already imported.

- [ ] **Step 3: Run the full suite and the real pipeline once**

Run: `pytest -v` (bare) — all tests pass, no regressions.
Run: `python -m src.run_pipeline` — confirm the printed output for each ticker shows a `model comparison: {...}` line with per-model `ic`/`p`/`params`, and (for whichever tickers don't clear conventional significance) the "not statistically significant" line. Report the actual printed lines in your report — do not paraphrase them.

- [ ] **Step 4: Update README**

Add a short paragraph (a few sentences, not a rewrite) to the README's description of the training/comparison step: mention that Ridge and GBRT hyperparameters are now selected via walk-forward IC on a held-out tuning half of each ticker's history, with the final reported IC and its permutation-test p-value computed only on the other (evaluation) half, and that the execution-comparison table now reflects a more realistic assumption about how much daily liquidity an immediate single-clip trade can access.

- [ ] **Step 5: Commit**

```bash
git add src/run_pipeline.py tests/test_run_pipeline.py README.md
git commit -m "feat: wire hyperparameter selection and IC significance into the driver"
```
