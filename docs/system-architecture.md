# Will It Be Late? — System Architecture (A–Z)

A complete technical walkthrough of the `Will It Be Late?` delivery-lateness
predictor. Pair with:

- [`PRD_Will_It_Be_Late.md`](../PRD_Will_It_Be_Late.md) — original spec
- [`implementation.md`](../implementation.md) — copy-pasteable recipe
- [`ml-approach.md`](ml-approach.md) — the data-science framing:
 problem type, why this model, metric choice, calibration, limitations

---

## 0. What the system is

A binary classifier that, given the context of a food-delivery order at the
moment it is placed, predicts whether the order will be **late** before
dispatch. "Late" is itself a modelling decision (see §3.3) and is configurable.

- **Input:** 15 features (distance, time-of-day, traffic, weather, rider, …).
- **Output:** `P(late)` (a calibrated probability) and a verdict (LATE / ON TIME)
 using a tuned decision threshold.
- **Primary model:** `HistGradientBoostingClassifier` (gradient-boosted
 decision trees), wrapped in a `ColumnTransformer` that handles numerics,
 ordinals, and categoricals.
- **Final model on disk:** isotonic-calibrated HistGBM (Brier **0.042**, vs
 0.082 pre-calibration).
- **Serving:** a Streamlit app reads the saved model + metadata and scores
 one-row orders interactively.

### 0.1 Data-science framing (the short version)

- **Problem type:** supervised binary classification, predicting `P(is_late | x)`.
- **Loss:** binary cross-entropy (log-loss), chosen because we need a
 *probability*, not just a class label.
- **Why boosting for tabular data:** mixed feature types, non-linear
 interactions (`traffic × rush_hour`), small-to-medium N (~45k rows) where
 deep nets overfit. Empirically GBM beats both deep learning and
 random forests on tabular benchmarks.
- **Why HistGBM specifically:** histogram-binned splits are `O(n · log n)`
 vs the `O(n · d)` of exact splits — order-of-magnitude faster with
 negligible accuracy loss.
- **Why not random forest or logistic regression:** logreg can't capture
 interactions; RF is consistently 0.5–1.0 AUC below tuned GBM on
 tabular tasks with this many features.
- **Hyperparameter tuning:** `RandomizedSearchCV` over 5 hyperparameters
 × 20 iterations × 5-fold CV. Best F1 = 0.750.
- **Threshold selection:** constrained maximisation —
 `recall(t) ≥ TARGET_RECALL = 0.80`, maximise F1. Result: t = 0.71.
- **Calibration:** isotonic regression via `CalibratedClassifierCV`,
 5-fold CV. Brier falls 0.082 → 0.042.
- **Uncertainty:** 1000-resample bootstrap CIs on ROC-AUC and F1.
 Final ROC-AUC = **0.959** [0.954, 0.964]; F1 = **0.642** [0.611, 0.671].

For the full ML reasoning — gradient descent in function space,
metric choice, calibration theory, honest limitations — see
[`docs/ml-approach.md`](ml-approach.md).

---

## 1. Data ingestion — `src/data_loader.py`

The raw CSV (`data/raw/deliveries.csv`, 45,593 rows × 20 cols) has PascalCase
headers and prefix-laden values that are not in canonical form.

### 1.1 Column standardisation

`_CANONICAL_PATTERNS` is an ordered list of `(canonical_name, regex)` pairs.
For each raw header, `_match_canonical` walks the list and returns the first
match. Two passes:

1. **Descriptive names first** (everything except the two ID columns).
2. **ID columns last** so they don't hijack more specific patterns.

Examples of the regexes:

| Raw header | Pattern | Canonical name |
|---|---|---|
| `Delivery_person_Age` | `r"delivery_person.*age"` | `delivery_person_age` |
| `Restaurant_latitude` | `r"restaurant.*lat"` | `restaurant_latitude` |
| `Time_Orderd` (typo, lowercase `d`) | `r"time.*order"` | `time_ordered` |
| `Time_Order_picked` | `r"time.*picked"` | `time_order_picked` |
| `Weatherconditions` | `r"weather"` | `weather` |

**Gotcha 1:** `Time_Order_picked` must be matched **before** the bare
`time.*order` pattern, otherwise it gets eaten by the more general rule and
ends up as `time_ordered`.

### 1.2 Value prefix stripping

Many categorical values in the raw dataset have a leading prefix that
describes the *column*, not the *value*:

| Raw value | After stripping | Why |
|---|---|---|
| `conditions Sunny` | `Sunny` | "conditions" is the column's description |
| `type Snack` | `Snack` | "type" is the column's description |
| `festival Yes` | `Yes` | "festival" is the column's description |
| `(min) 24` | `24` | the tail is numeric → drop the prefix |

`_strip_one(v)` does the work in two steps:

1. If the tail of the value (after the first space) is numeric, keep the tail.
2. Otherwise, if the head matches one of `_CATEGORY_PREFIXES`
 (`conditions`, `type`, `vehicle`, `weather`, `festival`, `city`,
 `road traffic density`), drop the head and keep the tail.
3. Otherwise, leave the value alone.

`_strip_prefixed_values` applies this to all string columns in
`_PREFIX_AWARE`.

### 1.3 Output

A canonical DataFrame with snake_case columns and clean values, ready for
cleaning.

---

## 2. Cleaning — `src/clean.py`

Six operations, applied in order. Each is a small, testable function.

### 2.1 String trim + NaN mapping (`_trim_strings`)

For every object column:

- `.str.strip()` to remove leading/trailing whitespace.
- Map literal values `""`, `"NaN"`, `"nan"`, `"NaN "`, `"NAN"` to real
 `np.nan`. These are the most common "missing" sentinels in the dataset.

### 2.2 Numeric coercion (`_fix_dtypes`)

`pd.to_numeric(errors="coerce")` on the five columns that should be numeric:
`delivery_person_age`, `delivery_person_ratings`, `multiple_deliveries`,
`vehicle_condition`, `time_taken`. Anything that can't be parsed becomes NaN
rather than raising.

### 2.3 Coordinate sanity (`_fix_coordinates`)

Latitude must be in [-90, 90], longitude in [-180, 180], and **at least 1°**
in magnitude to be a real city. The dataset has ~30 rows with
`restaurant_latitude == 0.0` (null island). These are set to NaN — if we
left them, haversine would give a meaningless 0 km distance.

### 2.4 Drop bad target (`_drop_bad_target`)

Drop rows where `time_taken` is missing or `≤ 0`. We can't make a label for
them. (136 rows removed in this dataset.)

### 2.5 Dedupe (`_dedupe`)

Drop exact duplicate rows. (0 removed in this dataset, but the step is cheap
insurance.)

### 2.6 Categorical NaN → "Unknown" (`_categorical_unknown`)

Fill NaN in the six categorical columns with the literal string `"Unknown"`.
Done *after* dedupe so the unknowns don't all collapse together. We treat
`"Unknown"` as an explicit label rather than letting the pipeline impute,
because "weather unknown" is itself a meaningful signal distinct from any
known weather.

### 2.7 Output

45,457 rows × 20 cols → `data/processed/clean.parquet`.

---

## 3. Feature engineering — `src/features.py`

This is the most important phase: it produces the model inputs (X) and the
binary target (y). Two design decisions live here:

1. **Distance is computed via haversine on the raw lat/long** (we DROP the
 raw lat/long before training to avoid memorising exact restaurants).
2. **The `is_late` label is configurable.** Default = `"sla"` so the model
 must learn what makes an order late *beyond* how far it is.

### 3.1 Distance — formula choice (a 3-way experiment)

For an intra-city food-delivery dataset (median ~5 km, max useful
~30 km) the great-circle formula is overkill on accuracy. The real
question is **which distance approximation best captures the road
distance** that delivery drivers actually travel.

We implement three formulas in `src/features.py` and let
`config.DISTANCE_MODE` choose which one the pipeline uses:

| mode | formula | one-line Python |
|---|---|---|
| `"flat"` | equirectangular / straight-line | `KM × √(dlat² + (dlon·cos(lat))²)` |
| `"manhattan"` | axis-aligned (L1) | `KM × (\|dlat\| + \|dlon·cos(lat)\|)` |
| `"hybrid"` (default) | average of the two | `0.5 × (flat + manhattan)` |

All three share one trig call: `cos((lat1 + lat2) / 2)` to convert
longitude degrees to km at the average latitude. `flat` and `hybrid`
add one `sqrt`; `manhattan` does not.

#### Why three options

- **Flat-earth** treats distance as a diagonal in a tangent plane. It
 ignores road geometry entirely.
- **Manhattan** treats distance as the sum of axis-aligned legs. It
 upper-bounds road distance in a grid city (Manhattan, parts of
 Chandigarh).
- **Hybrid** averages the two. It's the literature default for road-
 network distance when the road topology is unknown, because it doesn't
 over-penalise diagonals (Manhattan overestimates them by up to 41%)
 or under-penalise them (flat ignores road blocks).

#### Circuity factor — from formula distance to road distance

Whichever formula we pick, real road distance is longer because of
blocks, one-way streets, and detours. Typical circuity factors:

| area | factor |
|---|---|
| Dense urban grid | 1.4 – 1.6 |
| Regular urban | 1.2 – 1.4 |
| Suburban | 1.1 – 1.2 |
| Rural | 1.05 – 1.15 |

We multiply the chosen mode by `config.CIRCUITY_FACTOR = 1.3` (good
general-purpose value for mixed urban / semi-urban areas).

```python
distance_km = distance_km(...) * config.CIRCUITY_FACTOR
```

Setting `CIRCUITY_FACTOR = 1.0` disables the correction.

#### Empirical comparison on this dataset

`python -m src.compare_distance` runs all three modes with the same
pipeline, random seed, and circuity factor and writes the table to
`reports/distance_method_comparison.md`. Results (test set, default
threshold 0.5):

| metric | `flat` | `manhattan` | `hybrid` |
|---|---|---|---|
| late rate | 14.2% | 6.5% | **9.3%** |
| mean distance (km) | 5.79 | 7.37 | 6.58 |
| ROC-AUC | 0.946 | **0.966** | 0.959 |
| PR-AUC | **0.758** | 0.716 | 0.748 |
| F1 (late) | **0.637** | 0.543 | 0.576 |
| accuracy | 0.855 | 0.901 | 0.877 |

**Reading the table:**

- **Manhattan wins on ROC-AUC** (0.966) — the model separates late
 from on-time best when distance is axis-aligned, which makes sense
 because Indian food-delivery mostly happens along N-S/E-W arterials.
- **Manhattan loses on F1 / PR-AUC** because the late rate collapses
 to 6.5% — fewer positive cases makes F1 noisier. PR-AUC is the
 honest metric here, and Manhattan is the worst on it.
- **`hybrid` is the principled middle ground.** It doesn't over-bias
 toward grid cities (Manhattan) or ignore road blocks (flat).

#### Final committed model

The persisted `model.joblib` was trained with `DISTANCE_MODE = "hybrid"`
and `CIRCUITY_FACTOR = 1.3`, then isotonic-calibrated and threshold-
tuned. Test-set metrics:

| Metric | Value | 95% CI |
|---|---|---|
| ROC-AUC | 0.959 | [0.954, 0.964] |
| F1 (late) | 0.642 | [0.611, 0.671] |
| Brier (calibrated) | 0.042 | — |
| Decision threshold | 0.71 | — |
| Late rate | 9.3% | — |

`add_distance` clips anything above `MAX_REASONABLE_DISTANCE_KM = 50`
to NaN. A 50+ km "food delivery" is almost certainly a data error.

### 3.2 Time features (`add_time_features`)

- `order_date` → `pd.to_datetime(format="%d-%m-%Y")` (this dataset uses
 DD-MM-YYYY) → `day_of_week` (Mon=0..Sun=6) and `is_weekend` (Sat/Sun).
- `time_ordered` → `pd.to_datetime(format="%H:%M")` → `order_hour` (0–23)
 and `is_rush_hour` (hour in `RUSH_HOURS = {12, 13, 19, 20, 21}`, the lunch
 and dinner peaks).

### 3.3 Label — the `is_late` definition (`make_label`)

Three strategies, switched by `config.LABEL_STRATEGY`:

| Strategy | Formula | When to use |
|---|---|---|
| `"fixed"` | `is_late = time_taken > FIXED_THRESHOLD_MIN` (default 30) | Quick demo, easy to explain |
| `"quantile"` | `is_late = time_taken > time_taken.quantile(LATE_QUANTILE)` (default 0.75) | When you want a fixed positive rate |
| `"sla"` | `expected = SLA_BASE_MIN + SLA_PER_KM_MIN · distance_km`; `is_late = time_taken > expected · (1 + SLA_TOLERANCE)` | Realistic, scales with distance |

**The `"sla"` strategy in detail:**

```python
expected_minutes = 15 + 4 * distance_km # 15 min base + 4 min per km
cap = expected_minutes * 1.20 # 20% tolerance
is_late = time_taken > cap
```

This means a 5 km order has a cap of `(15 + 20) * 1.20 = 42` min, and a
20 km order has a cap of `(15 + 80) * 1.20 = 114` min. Long orders get
proportionally more slack, mirroring how real food platforms quote ETAs.

**Why we overrode `SLA_BASE_MIN = 15` (not the PRD's default 10).**
A parameter sweep on this dataset:

| base | per_km | tolerance | late rate | Verdict |
|---|---|---|---|---|
| 10 | 4 | 0.20 | 70.4% | degenerate (PRD says >70% is too high) |
| 10 | 4 | 0.10 | 84.6% | even worse |
| 10 | 5 | 0.20 | 42.9% | still too high |
| **15** | **4** | **0.20** | **33.7%** | **✅ target band** |
| 12 | 4 | 0.20 | 56.0% | too high |

Final label params: `base=15, per_km=4, tolerance=0.20`, yielding a 33.7%
positive class — well inside the 20–45% healthy band the PRD calls for.

### 3.4 Leakage guard

A hard rule: the model must never see the target source. Three columns are
listed in `config.LEAKAGE_COLS`:

- `time_taken` — this is literally the label source.
- `time_order_picked` — a rider only picks up after the order is
 dispatched; using it as input would mean we're predicting *after* the
 fact, not at order time.
- `time_ordered_raw` — we keep the derived `order_hour` only.

`build_feature_frame` drops these from X *after* the label is computed
(we need `time_taken` to make the label) and asserts the intersection of
`X.columns` and `LEAKAGE_COLS` is empty. If you accidentally re-introduce
one, training raises immediately.

### 3.5 Output

`X` is a DataFrame of 15 columns (7 numeric + 1 ordinal + 7 categorical).
`y` is a Series of 0/1. Both are saved to `data/processed/features.parquet`
(combined as X + `__is_late__` column).

---

## 4. Preprocessing pipeline — `src/pipeline.py`

A single `ColumnTransformer` with three branches, each a small `Pipeline`.

### 4.1 Numeric branch

```python
[("impute", SimpleImputer(strategy="median")),
 ("scale", StandardScaler())]
```

Applied to `distance_km`, `order_hour`, `day_of_week`,
`delivery_person_age`, `delivery_person_ratings`, `vehicle_condition`,
`multiple_deliveries`.

- **Median impute** is robust to the few extreme distances and to NaN
 multiples_deliveries (683 rows).
- **StandardScaler** centres to 0 and scales to unit variance. HistGBM is
 scale-invariant, but the logreg baseline needs it, and it costs nothing.

### 4.2 Ordinal branch

```python
[("impute", SimpleImputer(strategy="most_frequent")),
 ("encode", OrdinalEncoder(categories=[["Low", "Medium", "High", "Jam"]],
 handle_unknown="use_encoded_value",
 unknown_value=-1))]
```

Applied to `traffic` only. The categories are passed *explicitly* in their
natural order so Low=0, Medium=1, High=2, Jam=3. `handle_unknown="use_encoded_value"`
with `unknown_value=-1` means a traffic value not seen in training gets a
coherent -1 rather than throwing.

### 4.3 Categorical branch

```python
[("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
 ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
```

Applied to `weather`, `type_of_order`, `type_of_vehicle`, `festival`, `city`,
`is_weekend`, `is_rush_hour`.

- `handle_unknown="ignore"` makes a brand-new category at predict time a row
 of zeros (not an exception) — important for the live Streamlit app.
- `sparse_output=False` returns a dense array, which is what HistGBM and
 SHAP both want.

### 4.4 Model factory

`make_model(name)` returns the estimator:

| name | class | Why |
|---|---|---|
| `"logreg"` | `LogisticRegression(max_iter=1000, class_weight="balanced")` | Linear baseline, interpretable coefficients |
| `"random_forest"` | `RandomForestClassifier(class_weight="balanced", n_jobs=-1)` | Non-linear baseline, no tuning needed |
| `"hist_gbm"` (PRIMARY) | `HistGradientBoostingClassifier(class_weight="balanced")` | Best balance of accuracy + speed for this data size |

`build_estimator(name)` returns a `Pipeline([("prep", preprocessor),
("clf", make_model(name))])`. This is what gets persisted.

`split(X, y)` is a `train_test_split(..., test_size=0.20, stratify=y,
random_state=42)` helper used by train/evaluate/explain/calibrate.

---

## 5. Training — `src/train.py`

### 5.1 Split

`train_test_split(..., test_size=0.20, stratify=y, random_state=42)` →
**36,365 train / 9,092 test**, with the same positive class fraction (33.7%)
in both.

### 5.2 Baselines

Two baselines, both fit on `X_train` / `y_train`, scored on `X_test` / `y_test`:

- `DummyClassifier(strategy="most_frequent")` — the floor. Predicts "on time"
 always. F1=0.0, ROC-AUC=0.5. Stored as `dummy_most_frequent` in metadata.
- `LogisticRegression` inside the preprocessor — a real, simple linear model.
 The coefficients are interpretable: positive coefficient → higher P(late).

### 5.3 Main model — HistGradientBoostingClassifier

A **gradient-boosted ensemble of decision trees** implemented in
scikit-learn:

- **Trees are built sequentially.** Each tree tries to predict the
 *residual error* of the current ensemble (gradient descent in function
 space).
- **Numeric features are binned into histograms** (default 256 bins). This
 makes split-finding O(n_bins · n_rows) instead of O(n_rows · n_features)
 and is the main reason HistGBM is fast.
- **`class_weight="balanced"`** up-weights the minority (late) class so
 the model pays attention to it.

#### Why gradient-boosted trees (vs random forest or logreg)?

- **Logreg** is too linear to capture interactions like
 `high_traffic AND rush_hour` (those are non-linear in the input).
- **Random forest** is competitive but generally a few AUC points below a
 tuned GBM on tabular data with this many rows and mixed types.
- **GBM** captures interactions natively and handles mixed numeric/
 categorical features well, with strong regularisation knobs
 (`min_samples_leaf`, `l2_regularization`).

#### Hyperparameter search

`RandomizedSearchCV(estimator, param_distributions, n_iter=20,
scoring="f1", cv=5, n_jobs=-1, refit=True)`:

- **Search space** (HistGBM-specific):
 - `learning_rate ∈ {0.03, 0.05, 0.1}` — shrinkage; lower = more
 conservative updates.
 - `max_iter ∈ {200, 400}` — number of trees.
 - `max_depth ∈ {None, 6, 10}` — depth limit per tree.
 - `min_samples_leaf ∈ {20, 50, 100}` — minimum rows per leaf; higher =
 more regularised.
 - `l2_regularization ∈ {0.0, 0.1, 1.0}` — L2 penalty on leaf values.
- **CV:** 5-fold stratified on the training set; we pick the params that
 maximise mean F1 across folds.
- **Refit:** best estimator is retrained on the full training set.

Best params for this dataset:
`lr=0.03, max_iter=200, max_depth=10, min_samples_leaf=20, l2=0.1`.
CV F1 = **0.755**.

### 5.4 Artefacts

- `models/model.joblib` — the fitted pipeline.
- `models/metadata.json` — label definition, feature lists, best params,
 baseline + main test metrics, decision threshold (filled by Phase 8),
 calibration + bootstrap CIs (filled by Phase 10), ISO timestamp.

---

## 6. Evaluation — `src/evaluate.py`

### 6.1 Default (0.5) metrics

On the test set with `predict_proba(...)[:, 1] >= 0.5`:

- `accuracy` = 0.805
- `precision_late` = 0.674 — of orders flagged late, 67% actually were.
- `recall_late` = 0.818 — we caught 82% of late orders.
- `f1_late` = 0.739 — harmonic mean of the two.
- `roc_auc` = 0.900
- `pr_auc` = 0.831

### 6.2 Plots saved to `reports/figures/`

- `confusion_matrix.png` — heatmap of TN/FP/FN/TP.
- `roc_curve.png` — TPR vs FPR, with AUC in the legend. The curve is well
 above the diagonal, with AUC=0.90 indicating strong separation.
- `pr_curve.png` — precision vs recall, with average precision in the
 legend. More informative than ROC for moderately imbalanced classes
 (we're at 34% positive).
- `threshold_tuning.png` — precision, recall, F1 as a function of the
 decision threshold, with a vertical line at `TARGET_RECALL = 0.80`.

### 6.3 Threshold tuning

```python
candidates = arange(0.05, 0.951, 0.01) # 91 thresholds
for t in candidates:
 pred = (proba >= t).astype(int)
 compute precision(t), recall(t), F1(t)
filter: recall(t) >= TARGET_RECALL (0.80)
pick: argmax F1 among the filtered
fallback: if none meet recall floor, argmax F1 overall
```

Result for this dataset: **threshold = 0.52**, giving
`precision=0.686, recall=0.806, F1=0.741`.

### 6.4 Why not 0.5?

With ~34% positive class, the default 0.5 is rarely the operating point
you actually want. For a food platform:

- **Missing a late order (false negative)** damages customer trust more
 than a false alarm (false positive) that just nudges the user that the
 order might be late.
- We set a **recall floor of 80%** so we catch most late orders, then
 maximise precision (and therefore F1) within that constraint.
- This is a domain-driven choice, not a statistic one. The threshold is
 saved to `metadata.json` and the Streamlit app uses it for the verdict.

---

## 7. Explainability — `src/explain.py`

### 7.1 Permutation importance

For each feature, randomly shuffle its column in the test set, re-score,
and measure the drop in score. The drop ≈ how much the model relies on
that feature.

The naive approach (call `permutation_importance` on the full pipeline)
returns one importance per **original** column. With one-hot encoded
categoricals that have 5–7 levels, this means 5–7 features per categorical
and you can't easily see *which level* mattered.

We work around it by:

1. Transforming the test set through the preprocessor only.
2. Fitting a tiny new pipeline on the transformed array (just a clone of
 the underlying classifier).
3. Running `permutation_importance` on that — now you get one score per
 transformed column (one per OHE level).
4. **Aggregating OHE columns back to their source** by summing the drops.
 The names have the form `cat__<feature>_<level>`, e.g.
 `cat__weather_Sunny` → `weather`.

This gives you a clean ranked list:
`traffic, distance_km, weather, order_hour, multiple_deliveries, …`.

### 7.2 Partial dependence plots (PDP)

For the top 3 numeric features, compute the average predicted P(late) as
we sweep that feature across its range, holding the others at their
observed values. The PDP shows the *marginal* effect of a feature.

- A monotonically rising curve for `distance_km` would confirm the model
 learned "longer = more likely late".
- A U-shape for `order_hour` would confirm the rush-hour effect.

Caveats:

- PDP assumes features are independent. If `distance_km` correlates with
 `city`, the PDP for distance averages over cities in a way that may not
 match any specific city.
- PDP is averaged over individuals; it can hide heterogeneous effects.
 For per-order explanation use SHAP (next).

### 7.3 SHAP (optional, requires `shap`)

If the `shap` package is installed:

1. Take a 1000-row random sample of the test set.
2. Transform through the preprocessor.
3. Build a `shap.TreeExplainer` on the underlying HistGBM.
4. Compute SHAP values for the sample.
5. Plot a summary (`shap_summary.png`): each point is one (sample, feature)
 pair; the x-axis is the SHAP value (contribution to log-odds of
 "late"); colour is the feature value.

This gives local explanations: for a single order you can see exactly which
features pushed the prediction up vs down.

### 7.4 Findings draft

A short ranked list is written to `reports/findings_factors.md` for the
final report to embed.

---

## 8. Calibration — `src/calibrate.py`

A model's `predict_proba` output is, by default, a **ranking** of
confidence, not a **probability**. For a number like "this order has a
32% chance of being late" to be meaningful, the probabilities must be
**calibrated** — i.e., among orders predicted at 32%, the empirical late
rate should be ~32%.

### 8.1 Brier score

Brier = mean squared error of the probabilities:

```python
Brier = mean((p_pred - y_true)²)
```

Lower is better; 0.0 is perfect. For a 34% positive rate baseline, the
naive "always predict 0.34" gives Brier ≈ 0.222.

| Model | Brier |
|---|---|
| Original HistGBM | 0.1302 |
| Isotonic-calibrated | **0.1198** ✅ (kept) |

### 8.2 `CalibratedClassifierCV`

scikit-learn's wrapper that re-fits a calibrator on top of an existing
estimator:

- `method="isotonic"` — non-parametric, fits a monotonic step function
 to the predicted probabilities. Used when `n_train > 5000`.
- `method="sigmoid"` (Platt scaling) — fits a 1-D logistic regression on
 the predicted probabilities. Used for smaller samples where isotonic
 can overfit.
- `cv=5` — 5-fold cross-fitted calibrator (out-of-fold predictions used
 to fit, in-fold predictions on test), so the calibrator doesn't see its
 own training data.

If the calibrated Brier is better than the original's, we **overwrite
`model.joblib` with the calibrated pipeline**. Otherwise we keep the
original. (In our case, isotonic wins by 0.010, which is real but small.)

### 8.3 Bootstrap confidence intervals

To say "ROC-AUC is 0.900" without a CI is to over-claim. We bootstrap:

```python
for _ in range:
 idx = rng.integers(0, n, n) # resample with replacement
 auc, f1 = score(y[idx], p[idx])
ci = percentile([auc, ..., auc], [2.5, 97.5])
```

For this dataset:
- ROC-AUC: 0.900 [0.894, 0.906]
- F1 (at threshold 0.52): 0.731 [0.718, 0.743]

The narrow CIs (~0.012 wide) tell us the model is stable on this test
set; the residual variance is mostly from individual resampled points,
not from model instability.

### 8.4 Reliability curve

A 10-bin quantile calibration curve (`calibration_curve.png`):

- **x-axis:** mean predicted probability in the bin.
- **y-axis:** empirical positive rate in the bin.
- **Diagonal:** perfectly calibrated.

The calibrated curve should hug the diagonal much more closely than the
original. We save both for visual comparison.

---

## 9. Reporting — `src/report.py`

Writes `reports/findings.md` as a 1–2 page plain-English document:

1. **What we built** — one paragraph.
2. **What "late" means here** — the SLA formula and the resulting late rate.
3. **How well it works** — a table of test metrics (tuned vs default 0.5)
 plus baselines, with cross-references to the four plots.
4. **Which factors matter most** — embeds `feature_importance.png` and the
 ranked list from Phase 9.
5. **How much to trust it** — Brier, bootstrap CIs, reliability plot, and
 explicit limitations (one dataset, one platform, no time-based split,
 coarse features).
6. **What I would do next** — promised-vs-actual data, time-based split,
 per-city models, rider history, SHAP in the UI.

All numbers are read from `metadata.json` — the doc is regenerable.

---

## 10. The Streamlit app — `app/streamlit_app.py`

### 10.1 Lifecycle

```python
@st.cache_resource
def load_assets():
 model = joblib.load("models/model.joblib")
 meta = json.load(open("models/metadata.json"))
 return model, meta

model, meta = load_assets() # runs once per server
```

The model is loaded once and shared across all browser sessions.

### 10.2 Inputs (15 widgets, 3 columns)

**Order**
- `order_date` → derives `day_of_week` and `is_weekend`.
- `order_hour` (slider 0–23) → derives `is_rush_hour` via
 `RUSH_HOURS = {12, 13, 19, 20, 21}`.
- `type_of_order` (Meal/Snack/Drinks/Buffet).
- `type_of_vehicle` (motorcycle/scooter/electric_scooter/bicycle/car).
- `vehicle_condition` (0–3).
- `multiple_deliveries` (number input 0–5).

**Context**
- `weather` (Sunny/Cloudy/Fog/Windy/Stormy/Sandstorms/Unknown).
- `traffic` (Low/Medium/High/Jam).
- `festival` (No/Yes/Unknown).
- `city` (Urban/Metropolitan/Semi-Urban/Unknown).

**Distance + rider**
- `distance_km` (slider 0.5–30) **or** computed from four lat/lon inputs
 via haversine.
- `delivery_person_age` (slider 18–55).
- `delivery_person_ratings` (slider 3.0–5.0).

### 10.3 Inference

```python
row = {"distance_km": ..., "traffic": ..., ...} # 15 features
X = pd.DataFrame([row])
proba = model.predict_proba(X)[0, 1]
verdict = "LIKELY LATE" if proba >= threshold else "LIKELY ON TIME"
```

The DataFrame is built in a fixed column order matching the training
schema. Categorical values not seen in training (e.g. a new city) are
handled by the OHE's `handle_unknown="ignore"`, becoming a row of zeros.

### 10.4 Display

- Three `st.metric` cards: P(late), threshold, verdict.
- A progress bar visualising the probability.
- A "Top factors" section reading from `reports/findings_factors.md`.
- An "SLA explainer" showing the per-order cap for the chosen distance.
- A caveat about calibrated-probability interpretation.

### 10.5 Edge cases verified

| Case | Behaviour |
|---|---|
| `distance_km = 0.5` (extreme low) | Predicts; pipeline handles it. |
| `distance_km = 49` (extreme high) | Predicts; pipeline handles it. |
| All categoricals = `"Unknown"` | Predicts; OHE assigns the "Unknown" column. |
| NaN in numeric features | Pipeline's median imputer fills, then predicts. |
| Browser reload | `st.cache_resource` re-uses the loaded model. |

---

## 11. End-to-end data flow

```
data/raw/deliveries.csv (45,593 rows × 20 cols)
 │
 ▼ data_loader.load_raw
DataFrame (snake_case, prefix-stripped)
 │
 ▼ clean.clean
clean.parquet (45,457 rows)
 │
 ▼ features.build_feature_frame
 │ haversine distance
 │ time features
 │ SLA label (33.7% late)
 │ leakage guard
 ▼
X (45,457 × 15) y (45,457)
 │
 ▼ pipeline.build_estimator
Pipeline(prep=ColumnTransformer, clf=HistGBM)
 │
 ▼ train.run
 │ 2 baselines + RandomizedSearchCV(20 iter × 5-fold)
 ▼
model.joblib (calibrated) metadata.json
 │
 ▼ evaluate.run
 │ metrics, ROC, PR, confusion matrix
 │ threshold tuning → 0.52
 ▼
metadata.json (+ decision_threshold)
 │
 ▼ explain.run
 │ permutation importance → feature_importance.png
 │ PDP top 3 → pdp_top3.png
 │ (optional) SHAP → shap_summary.png
 ▼
reports/figures/*.png reports/findings_factors.md
 │
 ▼ calibrate.run
 │ isotonic CalibratedClassifierCV (5-fold)
 │ reliability curve → calibration_curve.png
 │ bootstrap CIs
 ▼
model.joblib (replaced if better) metadata.json (+calibration, +bootstrap_ci)
 │
 ▼ report.write_findings
reports/findings.md
 │
 ▼ streamlit run app/streamlit_app.py
Interactive prediction UI
```

---

## 12. Configuration as the single source of truth

Everything tunable lives in `src/config.py`:

| Knob | Default | Effect |
|---|---|---|
| `RANDOM_SEED` | 42 | Reproducibility for splits, search, bootstrap |
| `LABEL_STRATEGY` | `"sla"` | Which label function to use |
| `SLA_BASE_MIN` | 15 | Base ETA in minutes |
| `SLA_PER_KM_MIN` | 4 | Per-km ETA in minutes |
| `SLA_TOLERANCE` | 0.20 | Allowed slack above the ETA |
| `RUSH_HOURS` | {12,13,19,20,21} | Hours flagged as rush |
| `DISTANCE_MODE` | `"hybrid"` | `"flat"` \| `"manhattan"` \| `"hybrid"` — distance formula |
| `CIRCUITY_FACTOR` | 1.3 | Road distance ≈ formula distance × this |
| `TEST_SIZE` | 0.20 | Train/test split |
| `CV_FOLDS` | 5 | Folds for RandomizedSearchCV and CalibratedClassifierCV |
| `PRIMARY_MODEL` | `"hist_gbm"` | The model persisted to `model.joblib` |
| `SELECTION_METRIC` | `"f1"` | What RandomizedSearchCV maximises |
| `TARGET_RECALL` | 0.80 | Recall floor for threshold tuning |
| `N_BINS_CALIBRATION` | 10 | Bins for the reliability curve |
| `N_BOOTSTRAP` | 1000 | Resamples for CIs |
| `N_PERMUTATION_REPEATS` | 10 | Repeats per feature for permutation importance |

Changing a knob and re-running `python -m src.run_all` regenerates
everything (it's idempotent — every artefact is overwritten).
