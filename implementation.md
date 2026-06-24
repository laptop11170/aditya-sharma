# Will It Be Late? -- Implementation Plan (Exact Steps)

A copy-pasteable, no-judgement-required recipe for every phase. Pair with
[`PRD_Will_It_Be_Late.md`](PRD_Will_It_Be_Late.md) for *why* and
[`project-status.md`](project-status.md) for *what is done*.

Conventions:

- Working directory is the repo root.
- All commands run from the repo root with the project venv activated.
- Single source of truth for parameters: `src/config.py`.

---

## Phase 0 -- Project scaffold

**Do:**

1. Create folders: `src/`, `data/raw/`, `data/processed/`, `models/`,
 `reports/figures/`, `notebooks/`, `app/`.
2. Write `requirements.txt`:
 ```
 pandas>=2.0
 numpy>=1.24
 scikit-learn>=1.3
 matplotlib>=3.7
 seaborn>=0.12
 joblib>=1.3
 # optional
 shap>=0.44
 streamlit>=1.30
 ```
3. Write `.gitignore` covering `__pycache__/`, `.ipynb_checkpoints/`,
 `data/raw/`, `data/processed/`, `models/*.joblib`, `*.pkl`, IDE dirs.
4. Create empty `src/__init__.py`.
5. Write `src/config.py` with paths, label params, feature lists, model
 params, eval params (full file in PRD section 10).
6. Write stub `README.md` and `data/README.md`.

**Verify:**
```bash
pip install -r requirements.txt
python -c "import src.config; print(src.config.LABEL_STRATEGY)"
```

---

## Phase 1 -- `src/data_loader.py`

**Do:**

1. Define `_CANONICAL_PATTERNS` mapping regex to canonical column name
 (id, delivery_person_id, delivery_person_age, delivery_person_ratings,
 restaurant_lat/lon, delivery_location_lat/lon, order_date, time_ordered,
 time_order_picked, weather, traffic, vehicle_condition, type_of_order,
 type_of_vehicle, multiple_deliveries, festival, city, time_taken).
2. Implement `_to_snake` (lowercase + non-alnum becomes underscore).
3. Implement `_match_canonical`: first pass matches descriptive names
 (skipping IDs); second pass matches IDs.
4. Implement `standardize_columns(df)` returning a renamed copy.
5. Implement `_strip_one(v)`:
 - Numeric tail after a space becomes the new value (handles `"(min) 24"`).
 - Otherwise, drop the first token if it is a known prefix
 (`conditions`, `type`, `vehicle`, `weather`, `festival`, `city`,
 `road traffic density`).
6. Implement `load_raw(path=None)` reading CSV, standardise, strip.
7. Implement `inspect(df)` printing shape, dtypes, head, NA counts,
 numeric describe, target-presence message.
8. Implement `main()` writing a 50-row peek to
 `data/processed/_peek_raw.csv`.

**Gotchas:**

- `Time_Orderd` (lowercase `d`) needs the regex `time.*order` *without* a
 `\b` boundary. `Time_Order_picked` must be matched **before** the bare
 `time_ordered` pattern or it will be eaten by the more general rule.
- The loader strips `conditions Sunny` to `Sunny` and `(min) 27` to `27`.

**Verify:**
```bash
python -m src.data_loader # prints schema, writes _peek_raw.csv
```


---

## Phase 2 -- `src/clean.py`

**Do:**

1. Trim strings on every object column; map `""`, `"NaN"`, `"nan"`,
 `"NaN "`, `"NAN"` to `np.nan`.
2. `pd.to_numeric(errors="coerce")` on `_NUMERIC_COLS`:
 `delivery_person_age`, `delivery_person_ratings`, `multiple_deliveries`,
 `vehicle_condition`, `time_taken`.
3. Coordinates: set `|lat| < 1` or `|lon| < 1` to NaN (these break
 haversine).
4. Categorical NaN to `"Unknown"` (do this AFTER dedupe so unknowns
 do not collapse together).
5. Drop rows where `time_taken` is missing or `<= 0`.
6. Deduplicate exact rows.
7. Save to `data/processed/clean.parquet`.

**Verify:**
```bash
python -m src.clean
# reports rows_in, rows_dropped_bad_target, rows_dropped_duplicates,
# rows_out; clean.parquet written.
```

---

## Phase 3 -- `src/features.py`

**Do:**

1. Implement `haversine_km(lat1, lon1, lat2, lon2)` (R=6371).
2. Implement `add_distance(df)`:
 - Compute `distance_km`.
 - Clip values `> MAX_REASONABLE_DISTANCE_KM` (50) to NaN.
 - Return df plus stats dict.
3. Implement `add_time_features(df)`:
 - Parse `order_date` as `%d-%m-%Y`; derive `day_of_week` (0-6),
 `is_weekend` (Sat/Sun).
 - Parse `time_ordered` as `%H:%M`; derive `order_hour`, `is_rush_hour`
 (hour in `RUSH_HOURS = {12,13,19,20,21}`).
4. Implement `make_label(df)` supporting three strategies from
 `config.LABEL_STRATEGY`:
 - `"fixed"`: `is_late = time_taken > FIXED_THRESHOLD_MIN`.
 - `"quantile"`: `is_late = time_taken > time_taken.quantile(LATE_QUANTILE)`.
 - `"sla"`: `expected = SLA_BASE_MIN + SLA_PER_KM_MIN * distance_km`;
 `is_late = time_taken > expected * (1 + SLA_TOLERANCE)`.
 Return `(y, info)` where info includes strategy, params, late_rate,
 n_late, n_total.
5. Implement `build_feature_frame(df)`:
 - Drop `LEAKAGE_COLS` *after* `make_label` so the label has its source.
 - Assert `set(X.columns) & LEAKY == empty`.
 - Build `X` from `_FEATURE_COLS` (15 cols).
 - Cast integer-typed features to pandas `Int64` (nullable).
 - Return `(X, y, info)`.
6. Implement `save_features(X, y)` writing `data/processed/features.parquet`
 with an extra `__is_late__` column.

**SLA calibration sweep (this dataset):**

| base | per_km | tolerance | late rate |
|---|---|---|---|
| 10 | 4 | 0.20 | 70.4% |
| 10 | 4 | 0.10 | 84.6% |
| 10 | 5 | 0.20 | 42.9% |
| **15** | **4** | **0.20** | **33.7%** (use this) |
| 12 | 4 | 0.20 | 56.0% |

Update `src/config.py` -- `SLA_BASE_MIN = 15`.

**Verify:**
```bash
python -m src.features
# late_rate ~0.34, no leakage assertion failures.
```


---

## Phase 4 -- EDA figures

**Do** (`src/eda.py` or `notebooks/01_exploration.ipynb`):

Save all PNGs to `reports/figures/`:

1. `class_balance.png` -- bar chart of `is_late` counts (0 vs 1).
2. `time_taken_distribution.png` -- histogram of `time_taken` with
 threshold line(s) overlaid (SLA, fixed, quantile).
3. Late rate by `traffic` (`late_by_traffic.png`).
4. Late rate by `weather` (`late_by_weather.png`).
5. Late rate by `is_rush_hour` (`late_by_rush.png`).
6. Late rate by `city` (`late_by_city.png`).
7. Late rate by `festival` (`late_by_festival.png`).
8. `distance_km_vs_late.png` -- late rate binned by distance deciles.
9. `correlation_heatmap.png` -- numeric feature correlations.

Capture a 3-5 bullet "what we noticed" note for the report.

**Verify:**
```bash
python -m src.eda # creates 9 figures plus eda_notes.md
```

---

## Phase 5 -- `src/pipeline.py` (preprocessing + model factory)

**Do:**

1. Split `_FEATURE_COLS` from `config` into `NUMERIC_FEATURES`,
 `ORDINAL_FEATURES`, `CATEGORICAL_FEATURES` (already defined in
 `config.py`).
2. `build_preprocessor(numeric, ordinal, categorical)`:
 - Numeric branch: `SimpleImputer(median)` then `StandardScaler`.
 - Ordinal branch: `OrdinalEncoder(categories=[...config.ORDINAL_FEATURES])`
 with `handle_unknown="use_encoded_value"` and `unknown_value=-1`.
 - Categorical branch: `SimpleImputer(constant, "Unknown")` then
 `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
3. `make_model(name)`:
 - `"logreg"` -> `LogisticRegression(max_iter=1000, class_weight="balanced",
 random_state=42)`.
 - `"random_forest"` -> `RandomForestClassifier(class_weight="balanced",
 random_state=42, n_jobs=-1)`.
 - `"hist_gbm"` -> `HistGradientBoostingClassifier(random_state=42,
 class_weight="balanced")`.
4. `build_estimator(name)` returning `Pipeline([("prep", preprocessor),
 ("clf", model)])`.
5. `train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
 random_state=config.RANDOM_SEED)`.
 - Optional stretch: time-based split on `order_date` (sort, last 20%).

**Verify:**
```bash
python -c "
from src.pipeline import build_estimator
from sklearn.datasets import make_classification
import pandas as pd
X, y = make_classification(n_samples=200, n_features=10, random_state=0)
X = pd.DataFrame(X, columns=['f{}'.format(i) for i in range(10)])
est = build_estimator('hist_gbm')
est.fit(X, y)
print('fit OK')
"
```


---

## Phase 6 -- Baselines (`src/train.py`)

**Do:**

1. `fit_and_score(model, X_train, y_train, X_test, y_test)` returning a
 dict of metrics: accuracy, precision (late), recall (late), F1 (late),
 ROC-AUC, PR-AUC (average_precision).
2. Fit and record:
 - `DummyClassifier(strategy="most_frequent")`.
 - `LogisticRegression(max_iter=1000, class_weight="balanced",
 random_state=42)` wrapped in the preprocessor.
3. Store both metrics in a JSON-serialisable dict.

**Verify:** test metrics printed; both stored.

---

## Phase 7 -- Main model + tuning

**Do:**

1. Pick `config.PRIMARY_MODEL` (default `"hist_gbm"`). Wrap in
 `build_estimator`.
2. `RandomizedSearchCV(estimator, param_distributions, n_iter=20,
 scoring=SELECTION_METRIC, cv=CV_FOLDS, random_state=42, n_jobs=-1,
 refit=True)`.
3. Suggested grids:
 - **RandomForest**:
 `n_estimators in {200,400}`, `max_depth in {None,10,20}`,
 `min_samples_leaf in {1,5,20}`, `max_features in {"sqrt",0.5}`.
 - **HistGBM**:
 `learning_rate in {0.03,0.05,0.1}`, `max_iter in {200,400}`,
 `max_depth in {None,6,10}`, `min_samples_leaf in {20,50,100}`.
4. Refit best on full train; persist via `joblib.dump` to
 `models/model.joblib`.
5. Write `models/metadata.json`:
 - `label_strategy`, `sla_base_min`, `sla_per_km_min`, `sla_tolerance`,
 `late_rate`, `n_late`, `n_total`.
 - `feature_cols`, `numeric_features`, `ordinal_features`,
 `categorical_features`.
 - `best_params`, `cv_score`, `selection_metric`.
 - `test_metrics_baselines`, `test_metrics_main`.
 - `decision_threshold` (filled by Phase 8).
 - `primary_model`, `random_seed`, `created_at` (ISO timestamp).

**Verify:**
```bash
python -m src.train
# baseline + main metrics printed; model.joblib + metadata.json written.
python -c "
import joblib, json
m = joblib.load('models/model.joblib')
print(type(m).__name__)
print(json.load(open('models/metadata.json'))['label_strategy'])
"
```

---

## Phase 8 -- `src/evaluate.py`

**Do:**

1. Compute on the test set: `accuracy_score`, `precision_score`,
 `recall_score`, `f1_score` (all `pos_label=1`), `roc_auc_score`,
 `average_precision_score`.
2. `classification_report` to console plus save to
 `reports/figures/classification_report.txt`.
3. Confusion matrix heatmap to `reports/figures/confusion_matrix.png`.
4. ROC curve to `reports/figures/roc_curve.png` (with AUC in legend).
5. Precision-recall curve to `reports/figures/pr_curve.png` (with AP
 in legend).
6. Threshold tuning:
 - Sweep `threshold in [0.05, 0.95]` step 0.01.
 - Compute precision, recall, F1 at each.
 - Choose smallest threshold with `recall >= config.TARGET_RECALL` (0.80)
 and `F1` maximised among those.
 - Plot precision and recall vs threshold to
 `reports/figures/threshold_tuning.png`.
7. Persist chosen `decision_threshold` to `models/metadata.json`.

**Verify:** all four figures saved; metrics table + threshold in
metadata.


---

## Phase 9 -- `src/explain.py`

**Do:**

1. `permutation_importance(estimator, X_test, y_test,
 n_repeats=config.N_PERMUTATION_REPEATS, scoring="f1", random_state=42,
 n_jobs=-1)`.
2. Aggregate one-hot columns back to their original feature (sum or
 mean the importances of each OHE column).
3. Save `reports/figures/feature_importance.png` (horizontal bar, top
 ~12).
4. PDP for top 3 numeric features (`distance_km`,
 `delivery_person_ratings`, `order_hour`) using
 `PartialDependenceDisplay.from_estimator(estimator, X, features,
 grid_resolution=20)`. Save `reports/figures/pdp_<feature>.png`.
5. **Optional SHAP:** if `import shap` succeeds, build a
 `TreeExplainer(estimator.named_steps["clf"])` on a 1000-row sample;
 transform features with `estimator.named_steps["prep"].transform`;
 save `reports/figures/shap_summary.png` and 2 local force plots.
6. Write a ranked plain-English factor list to
 `reports/findings_factors.md` (draft for Phase 11).

**Verify:** importance + at least 2 PDPs saved; ranked list drafted.

---

## Phase 10 -- `src/calibrate.py`

**Do:**

1. `calibration_curve(y_test, y_proba, n_bins=config.N_BINS_CALIBRATION)`
 -- save `reports/figures/calibration_curve.png` (with diagonal).
2. `brier_score_loss(y_test, y_proba)` -- print + metadata.
3. If Brier worse than a calibrated refit:
 - Refit `CalibratedClassifierCV(estimator, method="isotonic" if n>5000
 else "sigmoid", cv=5)` on the training set.
 - Recompute reliability curve + Brier; keep whichever is better.
4. Bootstrap CIs (1000 resamples) for ROC-AUC and F1; save to
 `metadata.json` under `bootstrap_ci`.

**Verify:** calibration figure + Brier saved; trust/limitations text
drafted.

---

## Phase 11 -- `reports/findings.md`

**Structure** (1-2 pages, non-technical):

1. **What we built** -- one paragraph.
2. **What "late" means here** -- exact label definition + why.
3. **How well it works** -- small table of test metrics; confusion matrix
 interpretation (false negative = late order we missed).
4. **Which factors matter most** -- ranked list with directions; embed
 `feature_importance.png`.
5. **How much to trust it** -- calibration result + Brier + limitations
 (one dataset, city mix, may not transfer; weather/rider effects).
6. **What I would do next** -- real promised-time data, time-based split,
 more cities, optional angle from Phase 13.

Embed all figures with relative paths (`reports/figures/<name>.png`).

**Verify:** reads start-to-finish; numbers match `metadata.json`.

---

## Phase 12 (optional) -- `app/streamlit_app.py`

**Do:**

1. Load `models/model.joblib`.
2. Input widgets for every model feature (sliders, dropdowns).
3. On submit, predict `p_late`, apply `decision_threshold`, display
 yes/no + probability bar.
4. Show top factors (global list from Phase 9; per-input SHAP force plot
 if SHAP available).
5. Show calibrated-confidence caveat.

**Run:**
```bash
streamlit run app/streamlit_app.py
```

**Verify:** launches; handles edge inputs (unknown categoricals, extreme
distance) without crashing.

---

## Phase 13 (optional) -- "Make it yours"

Pick ONE:

- **Platform framing**: rename rush-hour sets and SLA params for
 Blinkit / Swiggy Instamart / Zomato. Update README + report to that
 platform narrative.
- **City filter**: filter to one city; refit; compare late drivers to
 the all-data model.
- **Cost-sensitive threshold**: assign penalty to false negatives; pick
 threshold that minimises expected cost; show how decision changes.

Update `README.md` and `reports/findings.md` to reflect the angle.

---

## Phase 14 -- `src/run_all.py` (orchestrator)

**Do:**

Single entrypoint that runs Phases 1-11 in order, with short progress
logs. Idempotent -- re-running overwrites artefacts.

```python
def main():
 from src import data_loader, clean, features
 from src.eda import run as run_eda
 from src.train import run as run_train
 from src.evaluate import run as run_evaluate
 from src.explain import run as run_explain
 from src.calibrate import run as run_calibrate
 from src.report import write_findings

 print("[1/8] loading raw...")
 df = data_loader.load_raw()
 print("[2/8] cleaning...")
 clean_df, _ = clean.clean(df); clean.save_clean(clean_df)
 print("[3/8] features + label...")
 X, y, _ = features.build_feature_frame(clean_df)
 features.save_features(X, y)
 print("[4/8] EDA...")
 run_eda(clean_df)
 print("[5/8] training (baselines + tuned main)...")
 run_train()
 print("[6/8] evaluating...")
 run_evaluate()
 print("[7/8] explaining + calibrating...")
 run_explain(); run_calibrate()
 print("[8/8] writing report...")
 write_findings()
 print("Done.")
```

**Verify:**
```bash
python -m src.run_all # full pipeline, no errors, all artefacts produced.
```

---

## Acceptance criteria (recap from PRD section 5)

- [ ] `python -m src.run_all` runs end-to-end.
- [ ] `models/model.joblib` + `metadata.json` written.
- [ ] Test set: main model beats both baselines on F1 (late) **and**
 ROC-AUC.
- [ ] Figures present: class_balance, confusion_matrix, roc_curve,
 pr_curve, calibration_curve, feature_importance.
- [ ] `reports/findings.md` answers the 3 required questions (factors,
 performance, trust).
- [ ] README + data/README explain setup + dataset.
- [ ] Leakage assertion passes (intersection of X.columns and LEAKY is empty).
