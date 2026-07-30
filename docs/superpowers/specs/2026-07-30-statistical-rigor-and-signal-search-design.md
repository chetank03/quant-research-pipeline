# Statistical Rigor + Bounded Signal Search — Design

## Purpose

Close the two remaining gaps identified in a review of the merged pipeline:
(1) walk-forward Information Coefficient is reported as a bare number with
no test of whether it's distinguishable from noise, and (2) the VWAP
execution mode always ties "immediate" at the same cost floor by
construction, which is the first thing a technical interviewer would probe.
This increment adds statistical rigor to the model-comparison step, fixes
the execution-cost ordering with a realistic (not arbitrary) assumption,
adds walk-forward hyperparameter selection done correctly (no leakage into
the reported evaluation window), and makes one bounded, honest attempt at a
new signal feature.

## Scope

Four additions, all extending the existing merged pipeline in place — no
existing public interface is removed, only extended:

1. IC permutation-test significance (`train.py`)
2. Realistic immediate-execution liquidity cap, fixing the VWAP/immediate
   tie (`compare.py`, no C++ changes)
3. Walk-forward hyperparameter selection with a real tune/eval split
   (`train.py`, `run_pipeline.py`)
4. One new feature, 14-day RSI (`features.py`)

Explicitly out of scope: changing the C++ engine's cost law (linear
participation stays; the VWAP/immediate fix is a liquidity-access
assumption, not an impact-law change), expanding the ticker universe,
ensembling Ridge+GBRT, and any guarantee of a positive result from the new
feature — the point of item 1 is to report whatever the true result is.

## Design

### 1. IC significance (permutation test)

`train.information_coefficient` (existing) computes the observed IC. New
`train.ic_significance(preds, actual, n_permutations=1000, seed=0) ->
{"ic": float, "p_value": float}`: shuffles the realized-return series
`n_permutations` times with a seeded RNG (reproducible across runs),
recomputes IC against each shuffle, and reports the two-sided fraction of
shuffled ICs whose magnitude meets or exceeds the observed IC's magnitude.
`compare_models` (existing) is extended to also report `p_value` per model.
`run_pipeline.py`'s printed comparison line states plainly when a result
isn't significant at a conventional threshold (p > 0.05) rather than
implying the IC is meaningful just because it's reported.

### 2. VWAP/immediate tie fix

Root cause: `compare_execution_modes`'s "immediate" mode passes `curve_shares
= []`, which the C++ engine already interprets as "this slice's available
volume equals the full day's volume" — an unrealistically generous
assumption for a single-clip trade. Fix: give "immediate" a fixed
`IMMEDIATE_LIQUIDITY_FRACTION = 0.05` (5% of the day's volume — a standard,
citable assumption for how much liquidity an aggressive single clip can tap
without moving the price further than the model accounts for) as its
`curve_shares`, instead of the empty-list fallback. No C++ engine change is
needed — the engine already supports "curve_shares != slice_weights" for
exactly this kind of scenario (that's what made VWAP's own fix in the prior
increment possible). Verified by hand: this changes the cost ordering from
today's `immediate == vwap < twap` to `vwap < twap < immediate` (roughly a
20x-floor vs 1.1x-floor vs 1x-floor relationship for realistic curves),
matching real-world intuition.

### 3. Walk-forward hyperparameter selection (tune/eval split)

`train.MODELS`'s factories become parameterized: `Ridge(alpha=...)`,
`GradientBoostingRegressor(max_depth=...)`. A small grid per model
(`PARAM_GRIDS`) is defined. New `train.select_hyperparameters(X, y,
model_name, train_size, test_size) -> dict` runs the existing walk-forward
machinery once per grid candidate and returns the candidate with the best
IC. Critically, this must run on data disjoint from the data used to report
the final evaluation IC, or the "IC is real, not luck" story from item 1 is
undermined by a subtler form of the same leakage. `run_pipeline.py` splits
each ticker's usable history in half: the first half is the tuning window
(hyperparameters selected there via `select_hyperparameters`), the second
half is the evaluation window (final walk-forward predictions, IC, and
significance test all computed only on this held-out half, using the
hyperparameters chosen from the other half). This roughly halves the number
of walk-forward folds contributing to the final reported numbers compared
to the current single-window approach — a disclosed, deliberate trade-off
for correctness, not a regression.

### 4. New feature: 14-day RSI

`features.build_features` gains one more column, `rsi_14`, using the
standard Wilder RSI formula over a 14-day window. Chosen because it's a
bounded oscillator (0-100) carrying different information than the existing
momentum/mean-reversion-z/volatility features, giving the walk-forward
comparison genuinely new information to evaluate rather than another
momentum lookback that's highly correlated with what's already there.

## Testing

- `tests/test_model_comparison.py` (extend) — `ic_significance` gives a low
  p-value for a strongly rank-correlated synthetic pair, and a specific,
  reproducible (seeded) p-value for an unrelated pair.
- `tests/test_compare.py` (extend) — the updated mode ordering
  (`vwap < twap < immediate`) is asserted for a realistic skewed curve.
- `tests/test_walkforward.py` or a new `tests/test_hyperparameter_selection.py`
  — `select_hyperparameters` picks the correct candidate on a synthetic
  case constructed so one param setting is clearly better.
- `tests/test_features.py` — extend the existing no-lookahead check to cover
  `rsi_14` (it already checks generically across all columns, so this should
  need no new test, only confirmation the existing test still passes).

## Repo impact

No new files except test files. Modified: `src/research/train.py`,
`src/research/features.py`, `src/execution/compare.py`, `src/run_pipeline.py`,
and their corresponding tests. README gets a short update describing the
significance testing and the tune/eval split.
