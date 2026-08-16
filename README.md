# AR-MIDAS Change-Point Detection

Eight related scripts around the same core idea: fit an autoregressive
regression — with or without a **Beta-lag weighted** high-frequency
covariate — and use the **Cross-Entropy (CE) method** to search for a
single structural break.

- **`ar_midas_rolling_change_point.py`** ("Test 1") — runs the AR-MIDAS
  detector on real data, in a rolling window across the full sample.
- **`ar_midas_mean_shift_power_study.py`** ("Test 2") — a Monte Carlo
  simulation study that checks how reliably the same detector recovers a
  *known, simulated* break of varying size, sweeping the size of a change
  in the **mean** of the response series.
- **`ar_midas_ar_coef_shift_power_study.py`** ("Test 3") — the same kind
  of Monte Carlo study, but sweeping the size of a change in the **AR(1)
  coefficient** ("lambda") of the response series instead.
- **`ar_midas_sigma_shift_power_study.py`** ("Test 4") — sweeps an
  *assumed* change in the **innovation standard deviation** ("sigma") used
  by the detector's scoring function. Unlike Tests 2 and 3, this one does
  **not** re-simulate the data at each swept value — see its section below,
  this is an important distinction.
- **`ar_rolling_change_point.py`** ("Test 5") — the same rolling-window
  idea as Test 1, but on a **plain AR(1) model with no MIDAS covariate**.
  Simpler, and fits each window via closed-form OLS instead of numerical
  optimization.
- **`ar_alpha_shift_quantile_study.py`** ("Test 6") — a hybrid of Test 5
  and Test 2: runs the plain-AR(1) rolling-window detector on **real
  data**, with an *assumed* shift in alpha (the intercept) sized to
  percentiles of the data's **own empirical return distribution**, rather
  than a simulated break or an arbitrary grid.
- **`ar_beta_shift_study.py`** ("Test 7") — the same design as Test 6,
  but sweeping an assumed shift in **beta** (the AR coefficient) instead
  of alpha, over a fixed grid of offsets rather than data-derived
  quantiles.
- **`ar_sigma_shift_true_range_study.py`** ("Test 8") — combines Test
  4's sigma-shift scoring mechanism with Test 6's "derive the grid from
  the data" approach: sweeps an assumed shift in **sigma**, sized to
  percentiles of a **True-Range-based realized volatility** estimate of
  the response series' own high/low/close history.

All three power studies (Test 2, 3, 4) and Test 1 share the same
underlying AR-MIDAS model, CE search, and simulation/reporting pipeline —
see the sections below for what's specific to each. Tests 5-8 use a
reduced version of the same CE search with no MIDAS term, on real data.

## Test 1 — `ar_midas_rolling_change_point.py`

A rolling-window implementation of a mixed-frequency (MIDAS) structural
break detector. In each window, an AR(1)–U-MIDAS regression is fit to a
low-frequency response series (e.g. weekly returns) using a Beta-lag
weighted combination of a high-frequency covariate (e.g. daily returns) as
a predictor, and a **Cross-Entropy (CE) optimization method** searches for
the single most likely change-point location in the regression
coefficients within that window.

## Model

For each rolling window of length `w_l`:

```
y[t] = b0 + b1 * y[t-1] + b2 * Σ_j w(j; θ0, θ1) * x[t-j] + e[t]
```

where `w(.; θ0, θ1)` is a **Beta-distribution lag weighting scheme**
(a "Beta lag", the MIDAS weighting function of Ghysels et al.) applied to
`n_lag` high-frequency lags of the covariate `x`.

Two versions of the model are fit per window:

1. **No change point** — a single regime over the whole window.
2. **One change point** — the window is split at candidate location `τ`
   into a "before" and "after" regime, each with its own
   `(b0, b1, b2, θ0, θ1)`.

The change-point location is not searched exhaustively; instead the
**Cross-Entropy method** is used:

1. Draw `M` candidate locations from a `Normal(μ, σ²)` proposal
   distribution (clipped to a valid range).
2. Fit the before/after model at each candidate and score it with a
   penalized log-likelihood (an mBIC-style penalty).
3. Keep the top `M_elite` ("elite") candidates and use them to update
   `(μ, σ²)` with an exponential-smoothing rule.
4. Repeat until the update to `(μ, σ²)` falls below `epsilon`.

Whichever of the two models (no-change vs. one-change) scores better is
kept for that window, and its coefficients, Beta-lag weight shapes, and
information criteria (AIC / AICc / BIC) are recorded. The window then
slides forward by `slide_amount` observations and the process repeats
across the full sample.

## Output

Running the script produces:

- `<run-name>.xlsx` — a workbook with one sheet per output type: detected
  change-point frequencies and locations, fitted values for every window,
  Beta-lag weight curves before/after each detected break, the before/after
  regression coefficients (`Beta_0`, `Beta_1`, `Beta_2`), residual standard
  deviations, the raw objective + penalty values, and AIC/AICc/BIC.
- `<run-name>_overview.png` — a plot of the full (standardized) response
  series for a quick visual check.

### Data format

Point `--data-dir` at a folder containing two CSV files:

- `<covariate>.csv` — must have a `close` column (high-frequency price/level).
- `<response>.csv` — must have `close` and `time` columns (low-frequency
  price/level and its timestamp).

The script computes simple returns from the `close` columns internally, so
raw price/level data should be supplied, not pre-computed returns.

### Usage

```bash
python ar_midas_rolling_change_point.py \
    --data-dir ./data \
    --covariate "NYMEX_DL_RB1!, 1D_Final_30" \
    --response "NYMEX_DL_CL1!, 1W" \
    --output-dir ./outputs \
    --run-name my_run
```

Run `python ar_midas_rolling_change_point.py --help` for the full list of
tunable parameters (window length, slide amount, lag structure, and
Cross-Entropy hyperparameters `M`, `epsilon`, and the smoothing `weight`).

## Test 2 — `ar_midas_mean_shift_power_study.py`

A Monte Carlo power study for the same change-point detector, run on
*simulated* rather than real data. For each replication, it generates an
AR(1)-U-MIDAS series with a known single break at a chosen location
`tau`, then fits the model (no-change vs. one-change, via the same CE
search) and checks whether the break is correctly located.

**The parameter being swept is `Delta`** — the size of the jump applied to
the intercept (mean) of the response series at `tau`. By default it tests
`Delta ∈ {0, 0.5, 1, 1.5, 2}` while holding the AR coefficient, MIDAS
slope, innovation variance, and Beta-lag shape fixed. `Delta = 0` is a
false-positive-rate / size check (there is no real break); larger Delta
values turn it into a statistical power study — how does detection
accuracy improve as the break gets bigger?

For each Delta value and replication, the script also runs three residual
diagnostics on the fitted model — a **Variance Ratio test**, a
**Box-Pierce portmanteau test**, and a **Ljung-Box portmanteau test** —
and reports their null-rejection rates.

### Output

For each Delta value, the script writes:

- `<run-prefix><Delta>.xlsx` — detected locations, simulated vs. fitted
  series for every replication, Beta-lag weight shapes, regression
  coefficients, and objective/penalty values.
- `<run-prefix><Delta>_fit.png` — simulated vs. fitted series for the last
  replication of that Delta.
- `<run-prefix><Delta>_detected_locations.png` — histogram of detected
  change-point locations across replications, with the true `tau` marked.
- `<run-prefix><Delta>_ce_importance_sampling.png` — box plot of the CE
  proposal distribution's objective values across CE iterations.

It also prints a Monte Carlo summary to the console per Delta value:
mean temporal/overall signal-to-noise ratio, the count of correct vs.
incorrect vs. no-detection outcomes, and the rejection rates of the three
residual diagnostic tests.

### Usage

```bash
python ar_midas_mean_shift_power_study.py \
    --output-dir ./outputs \
    --deltas 0 0.5 1 1.5 2 \
    --num-replications 200
```

The original script used `--num-replications 3`, which is enough to
smoke-test the pipeline but far too few for a real Monte Carlo power
estimate — bump this up (e.g. 200–1000) for results you'd actually report.

Run `python ar_midas_mean_shift_power_study.py --help` for the full list
of tunable DGP parameters (AR coefficient, MIDAS slope, innovation
variance, covariate mean/variance, Beta-lag shape, series length, true
change location) and CE hyperparameters.

## Test 3 — `ar_midas_ar_coef_shift_power_study.py`

The sibling of Test 2: the same Monte Carlo power-study pipeline, but
**the parameter being swept is a change in the AR(1) coefficient**
("lambda", the persistence parameter) instead of the mean. Everything
else — the DGP structure, CE search, diagnostic tests, and outputs — is
the same shape as Test 2; see that section above for the general
mechanics.

By default it tests `Delta ∈ {-0.3, 0.1, 0.5, 0.9, 1.3}` added on top of a
base "before" AR coefficient of 0.3, giving after-break coefficients of
0.0, 0.4, 0.8, 1.2, and 1.6. Note that the last two of those are outside
the region where an AR(1) process is stationary (|coefficient| < 1) —
this is inherited from the original experiment design and may be
intentional (testing detector behavior near/past a unit root), but it's
worth knowing when interpreting results at the upper end of the default
grid. Pass your own `--deltas` to test a different, stationarity-safe
range if that's not what you want.

### Usage

```bash
python ar_midas_ar_coef_shift_power_study.py \
    --output-dir ./outputs \
    --deltas -0.3 0.1 0.5 \
    --num-replications 200
```

As with Test 2, the original script used `--num-replications 1`, which
only smoke-tests the pipeline. Increase this substantially for a result
you'd actually report.

Run `python ar_midas_ar_coef_shift_power_study.py --help` for the full
parameter list.

## Test 4 — `ar_midas_sigma_shift_power_study.py`

The third sibling in the power-study family, sweeping a change in the
**innovation standard deviation** ("sigma", a volatility change) instead
of the mean or the AR coefficient.

**This one works differently from Tests 2 and 3, and it's worth reading
carefully before comparing results across the three studies.** In Tests 2
and 3, the swept `Delta` is injected directly into the *fitted mean
function* for the after-break regime (e.g. the after-regime AR
coefficient is set to `before_coef + Delta` instead of being freely
re-estimated). Sigma parameterizes noise *variance*, not the mean
function, so here `Delta` is instead injected into the **objective
function's assumed after-regime standard deviation** used when scoring
candidate change points — the fitted mean function itself is untouched by
Delta. More importantly: **the actual simulated data's true sigma shift
is fixed** (default: 0.5 before, 0.8 after) and does not change as
`--deltas` sweeps. The default grid (-0.5, -0.1, 0.3, 0.7, 1.1) is chosen
so `Delta=0.3` exactly reproduces the true shift (0.5+0.3=0.8); other
Delta values test how the detector's scoring behaves under an *assumed*
sigma shift that doesn't match the data. That makes this closer to a
sensitivity/misspecification check than a pure power study, unlike Tests
2 and 3.

### A likely bug in the original script, preserved as-is

The original script contains this line, which appears to be a copy-paste
artifact carried over from the AR-coefficient version (Test 3):

```python
Beta_1_excel[1, i1-1] = result_bef_1.x[1] + Delta_change
```

This adds the sigma Delta to the *recorded* after-regime AR coefficient
in the output workbook whenever a change point is detected. It does
**not** affect the model fit, the change-point search, or any other
output — it only corrupts the `Beta_1` sheet's "after" row in the
`<run>.xlsx` output. This is preserved exactly as in the original rather
than silently fixed, since changing it would mean guessing at what the
correct behavior should have been. If you use this script's output,
treat the `Beta_1` sheet's after-regime values with caution (the `before`
row is unaffected), or recompute them yourself by subtracting `Delta` from
the "after" value where a change was detected.

### Usage

```bash
python ar_midas_sigma_shift_power_study.py \
    --output-dir ./outputs \
    --deltas -0.5 -0.1 0.3 \
    --num-replications 200
```

As with Tests 2 and 3, the original script used `--num-replications 2`,
enough only to smoke-test the pipeline. Increase this substantially for a
result you'd actually report.

Run `python ar_midas_sigma_shift_power_study.py --help` for the full
parameter list.

## Test 5 — `ar_rolling_change_point.py`

The same rolling-window idea as Test 1, but stripped down to a **plain
AR(1) model with no MIDAS covariate**. The original research script this
is based on still contained the covariate/MIDAS code from Test 1's
lineage, but entirely commented out — this version keeps only what's
live: fit `y[t] = alpha + beta * y[t-1] + e[t]` in a sliding window,
searching for a single change point via the same Cross-Entropy method as
the other scripts.

Because there's no MIDAS term to jointly estimate, each window's fit is a
plain OLS regression (`statsmodels.api.OLS`) rather than the numerical
optimizer (`scipy.optimize.minimize`) that Test 1 needs — there's a
closed-form solution here, so no optimizer is required.

### Output

Similar to Test 1's, minus the MIDAS-specific sheets:

- `<run-name>.xlsx` — detected change-point frequencies and locations,
  fitted values for every window, the regression coefficients (`alpha`,
  `beta`), residual standard deviations, objective/penalty values, and
  AIC/AICc/BIC. (No `Beta_2`, `Almon_before`/`Almon_after` sheets — there's
  no MIDAS term here to produce them.)
- `<run-name>_overview.png` — a plot of the full (standardized) response
  series for a quick visual check.

### Data format

Point `--data-dir` at a folder containing one CSV file, given by
`--response-file` (default: `"NYMEX_DL_CL1!, 1W.csv"`), with `close` and
`time` columns. As with Test 1, the script computes simple returns from
`close` internally, so supply raw price/level data, not pre-computed
returns.

### Usage

```bash
python ar_rolling_change_point.py \
    --data-dir ./data \
    --response-file "NYMEX_DL_CL1!, 1W.csv" \
    --output-dir ./outputs \
    --run-name my_run
```

Run `python ar_rolling_change_point.py --help` for the full parameter
list (window length, slide amount, and the Cross-Entropy hyperparameters
`M`, `epsilon`, and the smoothing `weight`).

## Test 6 — `ar_alpha_shift_quantile_study.py`

A hybrid of Test 5 (plain AR(1), real data, rolling window) and Test 2's
assumed-shift design — but with the swept break size **derived from the
data itself** rather than an arbitrary grid or a simulated DGP.

Like Test 5, this fits `y[t] = alpha + beta * y[t-1] + e[t]` via OLS in a
sliding window over real data. But when scoring a candidate change point,
instead of freely re-estimating `(alpha, beta)` for the after-regime, it
**holds beta fixed** at the before-regime's OLS-fitted value and assumes
`alpha` shifts by a fixed `Delta`:

```
after-regime alpha = before-regime alpha (OLS-fitted) + Delta
after-regime beta  = before-regime beta  (OLS-fitted), unchanged
```

**The swept `Delta` values are percentiles of the response series' own
standardized return distribution** (default: Q5, Q10, ..., Q95). Q5, for
example, asks "how does the detector behave if we assume the break was as
large as a historical 1-in-20 downside move?" — grounding the assumed
break size in what actually happens in this series, rather than a value
picked arbitrarily. For each Delta value (quantile), the **full
rolling-window scan of the real data is re-run** — the underlying data
never changes, only the assumed after-regime alpha does — and results go
to a separate workbook per quantile.

This makes Test 6 conceptually closer to a **sensitivity/robustness
check** than a detection-power study: unlike Tests 2-4, which simulate
fresh synthetic data with a *known, injected* break at every swept value,
Test 6 never perturbs the actual data — it only changes what break size
the scoring function is willing to assume when evaluating candidates on
data you already have.

### Output

Same shape as Test 5's, one workbook per quantile:

- `<run-prefix><quantile>.xlsx` (e.g. `AR_alpha_shift_Q5.xlsx`) —
  detected change-point frequencies and locations, fitted values for
  every window, the regression coefficients (`alpha`, `beta`), residual
  standard deviations, objective/penalty values, and AIC/AICc/BIC.
- `<run-prefix><quantile>_overview.png` — a plot of the full
  (standardized) response series for a quick visual check.

### Usage

```bash
python ar_alpha_shift_quantile_study.py \
    --data-dir ./data \
    --response-file "NYMEX_DL_CL1!, 1W.csv" \
    --output-dir ./outputs \
    --quantiles 5 25 50 75 95
```

Run `python ar_alpha_shift_quantile_study.py --help` for the full
parameter list.

## Test 7 — `ar_beta_shift_study.py`

The sibling of Test 6: same design, same real-data rolling-window AR(1)
detector, but sweeping an assumed shift in **beta** (the AR coefficient)
instead of alpha:

```
after-regime alpha = before-regime alpha (OLS-fitted), unchanged
after-regime beta  = before-regime beta  (OLS-fitted) + Delta
```

Unlike Test 6, **the swept Delta grid here is a fixed, arbitrary set of
offsets** (default: -0.9, -0.8, ..., -0.1, 0.1, ..., 0.9), not derived
from the data's own quantiles. As with Test 6, the underlying real data
never changes across the sweep — only the assumed after-regime beta does
— so this is a sensitivity/robustness check, not a detection-power study.

### A dead computation in the original script, removed here

The original script computed a full set of empirical return-percentiles
(Q5 through Q95) using the exact same code as Test 6 — but never used the
result. The actual swept `Delta_change_vec` was a separate, hardcoded
fixed grid, unrelated to the quantile computation sitting right above it
in the source. This looks like a leftover from copy-pasting Test 6 and
not finishing the edit. Unlike Test 4's `Beta_1` bug (which *does* affect
output), this one has **zero effect on results** — the percentiles were
computed and immediately discarded — so it was safe to simply remove the
dead computation rather than preserve it; nothing about this script's
numerical output changes.

### Usage

```bash
python ar_beta_shift_study.py \
    --data-dir ./data \
    --response-file "NYMEX_DL_CL1!, 1W.csv" \
    --output-dir ./outputs \
    --deltas -0.5 -0.3 0.3 0.5
```

Run `python ar_beta_shift_study.py --help` for the full parameter list.

## Test 8 — `ar_sigma_shift_true_range_study.py`

Combines Test 4's sigma-shift scoring mechanism (the fitted mean function
is untouched; only the assumed after-regime standard deviation used for
scoring changes) with Test 6's "derive the Delta grid from the data
itself" approach.

```
after-regime alpha = before-regime alpha (OLS-fitted), unchanged
after-regime beta  = before-regime beta  (OLS-fitted), unchanged
assumed after-regime std (scoring only) = before-regime std + Delta
```

**The swept Delta values are percentiles of a True Range (TR) based
realized-volatility estimate** computed from the response series' own
high/low/close history — the largest of `(high-low)`,
`|high-previous_close|`, and `|low-previous_close|`, averaged over a
rolling window (default 4 observations). Q5 asks "how does the detector
behave if we assume volatility rose to a historically low level"; Q95
asks the same for a historically extreme one. As with Tests 6 and 7, the
real data is re-scanned in full for each Delta value, and this is a
sensitivity/robustness check rather than a detection-power study.

### A simplification made during cleanup

The original script wrote an intermediate high/low/close table to a CSV
file next to your input data, then immediately read it back in with
pandas to compute the True Range indicator. This write-then-read round
trip has been replaced with an equivalent in-memory computation — the
resulting numbers are identical, only the unnecessary disk I/O (and the
stray `*_range_vol.csv` file it used to leave behind) has been removed.

### Output

Same shape as Tests 6 and 7's, one workbook per quantile:

- `<run-prefix><quantile>.xlsx` (e.g. `AR_sigma_shift_Q5.xlsx`) —
  detected change-point frequencies and locations, fitted values for
  every window, the regression coefficients (`alpha`, `beta`), residual
  standard deviations, objective/penalty values, and AIC/AICc/BIC.
- `<run-prefix><quantile>_overview.png` — a plot of the full
  (standardized) response series for a quick visual check.

### Data format

In addition to `close` and `time` (as in Tests 5-7), this script needs
**`high` and `low`** columns in the response CSV, to compute the True
Range indicator.

### Usage

```bash
python ar_sigma_shift_true_range_study.py \
    --data-dir ./data \
    --response-file "NYMEX_DL_CL1!, 1W.csv" \
    --output-dir ./outputs \
    --quantiles 5 25 50 75 95
```

Run `python ar_sigma_shift_true_range_study.py --help` for the full
parameter list, including `--tr-window` for the True Range averaging
window.

## What changed from the original research scripts

This repository is a cleaned-up version of eight personal research
scripts ("Test 1" through "Test 8"). The underlying statistics,
optimization routine, and numerical results are **unchanged** in all
eight (with one documented exception in Test 4's `Beta_1` output sheet,
one dead, no-effect computation removed from Test 7, and one write-then-
read CSV round trip in Test 8 replaced with an equivalent in-memory
computation — see their sections above). What changed is purely
presentational / structural:

- Removed duplicated and unused imports (Tests 1, 5, 6, 7, and 8 all had
  a fully duplicated import block at the top of the original file).
- Removed large blocks of commented-out, superseded code (an earlier
  Almon-lag formulation, earlier closed-form OLS approaches later
  replaced by the current `scipy.optimize.minimize` calls, and — in Tests
  1, 5, 6, 7, and 8 only — unused variance-ratio / Box-Pierce / Ljung-Box
  diagnostic scaffolding that was never wired up to anything; Tests 2, 3,
  and 4's versions of these three tests *are* live and reported).
- Replaced hardcoded local Windows file paths with `argparse` CLI options.
- Replaced the hardcoded CE/config constants in all eight scripts with
  CLI arguments, so parameter sweeps (like the `--deltas` option in
  Tests 2, 3, 4, and 7, or `--quantiles` in Tests 6 and 8) don't require
  editing the source.
- In Tests 5, 6, and 7, removed a dead thread-pool helper function
  (`threader`, defined but never called anywhere in these scripts).
- In Test 7, removed a dead percentile computation copy-pasted from Test
  6 whose result was never used (see Test 7's section above).
- Renamed the Beta-lag helper function from `Almon_lag` (a leftover name
  from an earlier version that used a different, Almon-style weighting)
  to `beta_lag_weights`, matching what it actually computes, in the four
  MIDAS-based scripts (Test 1-4; Test 5 has no MIDAS term, so no such
  function exists there). `Almon_theta_v` was similarly renamed to
  `beta_lag_theta`.
- In Tests 1, 5, 6, 7, and 8, replaced bare `print()` calls with
  `logging`. Tests 2, 3,
  and 4's `print()` calls were left as-is by design — see the note in their
  docstrings — since their output is meant to be read as a Monte Carlo
  console report, and the formatting doesn't map cleanly onto `logging`'s
  `%s`-style API without risking a transcription error across ~15 call
  sites in each script.
- In Tests 2, 3, and 4, made the three diagnostic plots
  (simulated-vs-fitted series, histogram of detected change-point
  locations, and the CE importance-sampling box plot) actually save to
  disk per Delta value — previously they were built but neither shown nor
  saved.
- Added docstrings/comments explaining each stage of all eight scripts.

### Known rough edges (kept as-is to avoid changing behavior)

- A number of bookkeeping lists/arrays from the original scripts (e.g.
  `cp_counter_v_1`, `Mu_0`/`Mu_1`, `elite_matrix`, `mean_ts1`) are
  populated but never read. They're harmless and left in place rather
  than risk changing the numerics; a static-analysis pass (`pyflakes`)
  flags them if you want to prune further.
- In Tests 1, 5, 6, 7, and 8, `curve_L_data` (used to build the
  "Cumulative Log" sheet) is only ever appended to inside a code path
  that isn't reached in the current version, so that Excel sheet will be
  empty. This mirrors the original scripts' behavior.
- In Tests 1, 5, 6, 7, and 8, per-window diagnostic plots are generated
  but not saved (only the final overview plot is written to disk),
  matching the original scripts.
- In Tests 2, 3, and 4, the three residual diagnostic tests (Variance
  Ratio, Box-Pierce, Ljung-Box) are computed once per Delta value using
  only the **last** Monte Carlo replication's residuals, not
  pooled/averaged across all replications — this matches the original
  scripts' behavior but is worth knowing if you're interpreting the
  printed rejection rates.
- Tests 2 and 3's `OF` (objective) functions differ slightly from each
  other and from Test 1's: Test 1 and Test 3 recompute the residual
  standard deviation independently for the "before" and "after" regime
  when scoring a candidate change point, while Test 2 computes it once
  for the "before" regime and reuses that value for "after" as well. This
  was already the case in the original scripts (not something introduced
  during cleanup) and it's unclear which behavior was intended as final —
  worth checking against your reference results if this distinction
  matters for your use case, particularly if comparing Test 2 and Test 3
  results directly.

## Requirements

See `requirements.txt`. Developed against Python 3.10+.

## License

Add a license of your choice (e.g. MIT) before publishing — none is
included here.
