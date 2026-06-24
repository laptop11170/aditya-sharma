# PRD — "Will It Be Late?" — Delivery Lateness Predictor

> **How to use this document with Claude Code:** Put this file at the root of an empty folder, open Claude Code in that folder, and say:
> *"Read PRD_Will_It_Be_Late.md and implement it phase by phase. Stop after each phase, show me what you built, and wait for me to say continue."*
> Build it in order. Each phase lists exactly what to do, the logic, and how to know it's done (Acceptance).

---

## 1. Summary (one paragraph)

We are building a small machine-learning project that predicts whether a food-delivery order will arrive **late** (yes/no) before it's delivered, using a public historical dataset of past deliveries. Beyond the prediction, the project must (a) explain **which factors matter most** in plain language, and (b) report **how much to trust** each prediction (probability calibration + honest limitations). The final deliverables are a reproducible code pipeline, a short plain-language findings report, and an optional interactive app.

This is an **introductory machine learning** project. Favor clarity and correctness over fancy models. Every step must be runnable end-to-end with a single command.

---

## 2. Problem statement

This is a **binary classification** problem.

- **Input:** features describing one delivery order (distance, traffic, weather, time of day, delivery-person stats, etc.).
- **Output:** a label `is_late ∈ {0, 1}` and a probability `p_late ∈ [0, 1]`.
- **"Late" is not in the raw data** — the dataset only has actual `Time_taken(min)`. We must **define** what "late" means (see Phase 3 / §10). This definition is a first-class design decision and must be documented and configurable.

We must avoid **data leakage**: any feature that is only known *after* the delivery completes (e.g., `Time_taken`, pickup-to-delivery duration) must NOT be used as a model input, because in real life we predict *before* the order arrives. `Time_taken` is used ONLY to build the label, then dropped from the feature set.

---

## 3. Goals & Non-Goals

**Goals**
1. A clean, reproducible pipeline: raw data → cleaned data → features → trained model → evaluation → explanation → report. One command runs it.
2. Beat a naive baseline (always-predict-majority-class) on a meaningful metric (F1 / ROC-AUC / PR-AUC), not just accuracy.
3. Produce a ranked list of the most important factors, with plain-language interpretation.
4. Produce a calibration analysis ("when the model says 70% late, is it actually late ~70% of the time?") and a clear statement of how much to trust the model.
5. A short `reports/findings.md` written for a non-technical reader.
6. (Optional) A Streamlit app to enter order details and get a live prediction + explanation.

**Non-Goals**
- No real-time production deployment, no live API to Swiggy/Zomato/Blinkit, no databases.
- No deep learning (no LSTM/neural nets) — unnecessary for this scope.
- No route optimization or ETA-to-the-minute regression (we predict a yes/no late flag; minute-level ETA is an optional stretch only).

---

## 4. Users & use case

Primary user: a learner / reviewer running the repo to understand intro ML. Conceptual end-user: an operations analyst who wants an early warning that an order is at risk of being late so they can intervene (reassign rider, notify customer). This framing drives the metric choice: **catching late orders (recall on the "late" class) usually matters more than overall accuracy.**

---

## 5. Success criteria (Acceptance for the whole project)

The project is "done" when ALL of these are true:
- [ ] `python -m src.run_all` (or `make all`) runs the full pipeline from raw data to report with no manual steps and no errors.
- [ ] A trained model is saved to `models/model.joblib` and reloads cleanly for inference.
- [ ] On a held-out test set, the main model beats the majority-class baseline on **F1 (late class)** AND **ROC-AUC**.
- [ ] `reports/figures/` contains: class balance, confusion matrix, ROC curve, PR curve, calibration (reliability) curve, and a feature-importance bar chart.
- [ ] `reports/findings.md` exists and, in plain language, answers: *what we predict, how well, which factors matter most, and how much to trust it (incl. calibration + limitations).*
- [ ] `README.md` explains setup, how to get the data, and how to run everything.
- [ ] No data leakage: `Time_taken` and any post-delivery field are excluded from model features (assert this in code).

---

## 6. Dataset

**Use a public food-delivery dataset.** Recommended: the widely-used **"Food Delivery Time Prediction" / Zomato delivery operations** dataset on Kaggle (~45,000 rows, ~19 columns, Indian cities). Search Kaggle for *"food delivery time prediction"* (e.g. datasets by `gauravmalik26`, `bhanupratapbiswas`, or similar). Any equivalent dataset with distance/coordinates, traffic, weather, and an actual delivery-time column works.

**Expected schema (verify against the actual file in Phase 1 — column names vary slightly by upload):**

| Column | Type | Notes / use |
|---|---|---|
| `ID` | id | drop (identifier) |
| `Delivery_person_ID` | id/cat | drop or hash (too high-cardinality) |
| `Delivery_person_Age` | numeric | feature |
| `Delivery_person_Ratings` | numeric (1–5) | feature |
| `Restaurant_latitude` | numeric | used to compute distance, then drop raw |
| `Restaurant_longitude` | numeric | used to compute distance, then drop raw |
| `Delivery_location_latitude` | numeric | used to compute distance, then drop raw |
| `Delivery_location_longitude` | numeric | used to compute distance, then drop raw |
| `Order_Date` | date | extract day-of-week, is_weekend |
| `Time_Orderd` | time | extract order hour, rush-hour flag |
| `Time_Order_picked` | time | **leakage risk** — use only to sanity-check, do not feed as feature |
| `Weather_conditions` / `Weatherconditions` | categorical | feature |
| `Road_traffic_density` | categorical (Low/Medium/High/Jam) | feature (ordinal) |
| `Vehicle_condition` | numeric/ordinal | feature |
| `Type_of_order` | categorical | feature |
| `Type_of_vehicle` | categorical | feature |
| `multiple_deliveries` | numeric | feature (rider carrying multiple orders) |
| `Festival` | categorical (Yes/No) | feature |
| `City` | categorical (Urban/Metropolitan/Semi-Urban) | feature |
| `Time_taken(min)` | numeric | **TARGET SOURCE** → build label, then drop |

**Data storage:**
- Raw file goes in `data/raw/` (git-ignored). Do **not** commit the dataset.
- Provide `data/README.md` with the exact download instructions and expected filename (e.g. `data/raw/deliveries.csv`).

---

## 7. Tech stack & project structure

**Stack:** Python 3.10+, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`. Optional: `shap` (richer explanations), `streamlit` (app). Keep optional deps optional — the core pipeline must run without them.

**`requirements.txt`:**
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

**Folder structure:**
```
will-it-be-late/
├── README.md
├── requirements.txt
├── Makefile                 # optional convenience targets
├── data/
│   ├── README.md            # how to download the dataset
│   ├── raw/                 # raw csv (git-ignored)
│   └── processed/           # cleaned + feature data (git-ignored)
├── src/
│   ├── __init__.py
│   ├── config.py            # all knobs: paths, threshold, seed, params
│   ├── data_loader.py       # load + standardize columns
│   ├── clean.py             # cleaning / type fixing / missing values
│   ├── features.py          # distance, time features, label creation
│   ├── pipeline.py          # ColumnTransformer + model factory
│   ├── train.py             # split, CV, fit, save model
│   ├── evaluate.py          # metrics, plots, threshold tuning
│   ├── explain.py           # permutation importance, PDP, (optional) SHAP
│   ├── calibrate.py         # reliability curve, Brier, calibrate if needed
│   ├── predict.py           # load model, predict on a single order dict
│   └── run_all.py           # orchestrates the whole pipeline
├── models/
│   ├── model.joblib         # trained pipeline (preprocess + model)
│   └── metadata.json        # metrics, threshold, feature list, label def
├── reports/
│   ├── figures/             # all PNG charts
│   └── findings.md          # plain-language write-up (generated/edited)
├── notebooks/
│   └── 01_exploration.ipynb # optional EDA scratchpad
└── app/
    └── streamlit_app.py     # optional UI
```

**Global rules for all code:**
- Set `RANDOM_SEED = 42` everywhere (numpy + sklearn `random_state`).
- No hard-coded paths or magic numbers in logic files — read them from `src/config.py`.
- Every script is runnable as `python -m src.<module>` and also importable.
- Wrap the final estimator as an sklearn `Pipeline` so preprocessing is saved *with* the model (prevents train/serve skew).
- Print short, readable progress logs at each step.

---

## 8. Build plan (phases with exact logic)

### Phase 0 — Project scaffold
**Do:** Create the folder structure, `requirements.txt`, `.gitignore` (ignore `data/raw`, `data/processed`, `models/*.joblib`, `__pycache__`, `.ipynb_checkpoints`), empty `__init__.py`, and a stub `README.md`. Create `src/config.py` with the parameters from §10.
**Acceptance:** `pip install -r requirements.txt` succeeds; `python -c "import src.config"` works.

---

### Phase 1 — Load & inspect data (`data_loader.py`)
**Do:**
1. Read the CSV from `config.RAW_DATA_PATH` into a DataFrame.
2. **Standardize column names**: strip whitespace, fix the common `Weatherconditions` → `weather`, lowercase + snake_case all names, and strip stray prefixes some uploads add (e.g. values like `"conditions Sunny"` or `"(min) 24"` — strip the leading token). Print the resulting column list and dtypes.
3. Print `df.shape`, `df.head()`, missing-value counts per column, and `df.describe()` for numerics.
**Logic note:** Don't assume exact column names from §6 — read the real ones and map them via a small `COLUMN_MAP` dict so the rest of the pipeline uses canonical names (`distance_km`, `traffic`, `weather`, `time_taken`, etc.).
**Acceptance:** Running it prints a clean schema and confirms the target column exists.

---

### Phase 2 — Clean (`clean.py`)
**Do, in order:**
1. **Trim strings**: `df[col].str.strip()` on all object columns; replace the literal strings `"NaN"`, `"NaN "`, `""`, `"nan"` with real `np.nan`.
2. **Fix dtypes**: cast `delivery_person_age`, `delivery_person_ratings`, `multiple_deliveries`, `vehicle_condition`, and `time_taken` to numeric with `pd.to_numeric(errors="coerce")`.
3. **Coordinates**: some rows have `0` or negative-where-impossible lat/long. Treat `abs(lat) < 1` or `abs(lon) < 1` as invalid → set to NaN (these break distance). Optionally take `abs()` of latitudes/longitudes if the dataset stored some as negative by mistake (document whichever you choose).
4. **Missing values:**
   - Numeric features → median imputation (do this *inside* the sklearn pipeline, not here, so test data uses train medians — but you may drop rows where the **target** or coordinates are unrecoverable).
   - Categorical features → treat NaN as its own category `"Unknown"`.
5. **Target rows**: drop rows where `time_taken` is missing or ≤ 0 (can't label them).
6. **Deduplicate** exact duplicate rows.
7. Save the cleaned frame to `data/processed/clean.parquet` (or csv).
**Acceptance:** No NaNs in the target; `time_taken` is numeric and positive; cleaned file written; print rows removed and why.

---

### Phase 3 — Feature engineering + label (`features.py`)
This phase creates model inputs and the `is_late` target. **Most important phase — read carefully.**

**3a. Distance (haversine).** Compute straight-line km between restaurant and delivery point:
```python
import numpy as np

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0  # earth radius km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))
```
Add `distance_km`. After computing, clip absurd values (e.g. > 50 km in-city) to NaN or a cap, and log how many were affected.

**3b. Time features.** From `order_date` derive `day_of_week` (0–6) and `is_weekend`. From `time_ordered` derive `order_hour` (0–23) and `is_rush_hour` (True if hour in {12,13,19,20,21} — lunch/dinner peaks; make the set a config constant). If time parsing fails for some rows, set hour to NaN (pipeline will impute).

**3c. Build the label `is_late`.** Controlled by `config.LABEL_STRATEGY`. Implement all three; default = `"sla"`.

- **`"fixed"` (simplest):** `is_late = (time_taken > FIXED_THRESHOLD_MIN)`. Easy to explain but ignores that long-distance orders *should* take longer.
- **`"quantile"`:** late = slowest X% of all deliveries → `threshold = time_taken.quantile(LATE_QUANTILE)` (e.g. 0.75); `is_late = time_taken > threshold`. This reframes the task as "predict the unusually slow orders."
- **`"sla"` (recommended default):** define an *expected* time from distance, late = actual exceeds expected with a grace margin:
  ```python
  expected_min = SLA_BASE_MIN + SLA_PER_KM_MIN * distance_km
  is_late = time_taken > expected_min * (1 + SLA_TOLERANCE)
  ```
  Defaults: `SLA_BASE_MIN=10`, `SLA_PER_KM_MIN=4`, `SLA_TOLERANCE=0.2`. This is the most realistic: it "controls for" distance, so the model must learn what makes an order late *beyond* how far it is — which makes the factor-importance analysis far more interesting (distance won't trivially dominate).

  > **Why this matters pedagogically:** with `"fixed"`/`"quantile"`, distance is usually the top predictor and the result is boring/circular. With `"sla"`, the model surfaces traffic, weather, rush hour, multiple_deliveries, rider rating — the genuinely interesting drivers.

**3d. Check class balance.** After labeling, print the % late. **Tune the threshold params so the late class is roughly 20–45%.** If it's <10% or >70%, the problem is degenerate — adjust `FIXED_THRESHOLD_MIN` / `LATE_QUANTILE` / SLA params and document the final choice in `metadata.json` and `findings.md`.

**3e. Assemble the feature set & DROP LEAKAGE.** Final feature columns (canonical names): `distance_km`, `order_hour`, `is_rush_hour`, `day_of_week`, `is_weekend`, `delivery_person_age`, `delivery_person_ratings`, `vehicle_condition`, `multiple_deliveries`, `weather`, `traffic`, `type_of_order`, `type_of_vehicle`, `festival`, `city`.
**Explicitly drop:** `time_taken`, `time_order_picked`, raw lat/long, all IDs, `order_date`, raw `time_ordered`. Add a hard assertion:
```python
LEAKAGE_COLS = {"time_taken", "time_order_picked", "time_ordered_raw"}
assert not (set(X.columns) & LEAKAGE_COLS), "Leakage column in features!"
```
Save `X` and `y` (or a combined frame with an `is_late` column) to `data/processed/features.parquet`.
**Acceptance:** `features.parquet` exists; printed class balance is in a sane range; leakage assertion passes; feature list logged.

---

### Phase 4 — Exploratory analysis (`notebooks/01_exploration.ipynb` OR a `reports/figures` script)
**Do:** Produce and save (to `reports/figures/`):
- Class balance bar chart (`class_balance.png`).
- Distribution of `time_taken` with the late threshold line drawn on it.
- Late-rate broken down by `traffic`, `weather`, `is_rush_hour`, `city`, `festival` (grouped bar charts) — these preview which factors matter.
- `distance_km` vs late rate (binned).
- A correlation heatmap of numeric features.
**Acceptance:** Figures saved; a 3–5 bullet "what we noticed" note captured for the report.

---

### Phase 5 — Preprocessing pipeline + split (`pipeline.py`, used by `train.py`)
**Do:**
1. **Split features by type:** numeric list vs categorical list (from config or inferred by dtype).
2. **Build a `ColumnTransformer`:**
   - Numeric → `SimpleImputer(strategy="median")` then `StandardScaler()`.
   - Categorical → `SimpleImputer(strategy="constant", fill_value="Unknown")` then `OneHotEncoder(handle_unknown="ignore")`.
   - Treat `traffic` as **ordinal** (Low<Medium<High<Jam) via an `OrdinalEncoder` with an explicit category order — better than one-hot for an ordered variable. (Map unknown to a middle/!-1 value.)
3. **Model factory:** a function `make_model(name)` returning the chosen classifier (see Phase 6/7).
4. **Full estimator** = `Pipeline([("prep", column_transformer), ("clf", model)])`.
5. **Train/test split:** `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`.
   - *Better option if dates are reliable:* sort by `order_date` and split the **last 20% by time** (time-based split) to mimic predicting the future. Implement stratified by default, mention time-split as a stretch in the report.
**Acceptance:** Calling the pipeline `.fit(X_train, y_train)` then `.predict(X_test)` runs without shape/encoding errors.

---

### Phase 6 — Baselines (`train.py`)
**Do:** Fit and record metrics for two baselines so we can prove the real model adds value:
1. `DummyClassifier(strategy="most_frequent")` — the "always not-late" baseline.
2. `LogisticRegression(max_iter=1000, class_weight="balanced")` — a simple, interpretable linear baseline.
**Acceptance:** Test metrics for both printed and stored.

---

### Phase 7 — Main model + tuning (`train.py`)
**Do:**
1. Train a tree-ensemble (pick one as primary): `RandomForestClassifier(class_weight="balanced", random_state=42)` **or** `HistGradientBoostingClassifier(random_state=42)` (handles missing values natively and is fast). Optional extra: `GradientBoostingClassifier`. Mention XGBoost/LightGBM as optional installs, not required.
2. **Hyperparameter search** with `RandomizedSearchCV` (or `GridSearchCV` over a small grid), scoring on **`f1`** or **`average_precision`** (PR-AUC), `cv=5`, `random_state=42`. Suggested RF grid: `n_estimators ∈ {200,400}`, `max_depth ∈ {None,10,20}`, `min_samples_leaf ∈ {1,5,20}`, `max_features ∈ {"sqrt",0.5}`.
3. **Handle imbalance** via `class_weight="balanced"` (and/or threshold tuning in Phase 8). Do NOT silently use accuracy as the selection metric.
4. Refit best estimator on the full training set. **Save** the whole pipeline to `models/model.joblib` and write `models/metadata.json` (best params, CV score, label definition, feature list, chosen threshold, test metrics).
**Acceptance:** Best model beats both baselines on F1 and ROC-AUC on the held-out test set; model + metadata saved and reload-tested.

---

### Phase 8 — Evaluation + threshold tuning (`evaluate.py`)
**Do:**
1. Compute on the test set: **accuracy, precision, recall, F1 (for the late class), ROC-AUC, PR-AUC (average precision)**. Print a `classification_report`.
2. **Confusion matrix** → save heatmap `confusion_matrix.png`. Explain the four cells in `findings.md` (false negative = a late order we *missed* — usually the costliest).
3. **ROC curve** (`roc_curve.png`) and **Precision-Recall curve** (`pr_curve.png`).
4. **Threshold tuning:** the default 0.5 cutoff is rarely optimal under imbalance. Sweep thresholds, and pick one that meets the operational goal — e.g. **"catch ≥80% of late orders" (recall ≥ 0.8)** while keeping precision acceptable. Plot precision & recall vs threshold (`threshold_tuning.png`). Store the chosen `decision_threshold` in metadata and use it in `predict.py`.
5. **Explain metric choice in words:** state why accuracy alone is misleading here (a model that never predicts "late" can still look ~70% accurate if only 30% are late) and why recall/PR-AUC are the honest metrics.
**Acceptance:** All four figures saved; metrics table + chosen threshold written to metadata and report.

---

### Phase 9 — Explainability: "which factors matter most" (`explain.py`)
**Do:**
1. **Permutation importance** (primary, model-agnostic, trustworthy): `sklearn.inspection.permutation_importance` on the **test set**, `n_repeats=10`, scoring `f1` or `roc_auc`. Aggregate one-hot columns back to their original feature where sensible. Save a horizontal bar chart `feature_importance.png` (top ~12).
   - *Note:* prefer permutation importance over tree `feature_importances_`, which is biased toward high-cardinality / continuous features.
2. **Partial Dependence / ICE plots** (`sklearn.inspection.PartialDependenceDisplay`) for the top 3–4 numeric features (e.g. `distance_km`, `delivery_person_ratings`, `order_hour`) → `pdp_<feature>.png`. These show *direction* (does higher rating lower lateness?).
3. **(Optional) SHAP:** if `shap` is installed, compute a `TreeExplainer` summary plot (global) and a couple of force/waterfall plots (local, single-order explanations) → `shap_summary.png`. Guard the import so the pipeline still runs without shap.
4. Write a ranked, plain-English list of the top factors and the *direction* of each effect for the report (e.g. "High traffic and rush-hour windows raise lateness risk the most; higher delivery-person ratings lower it").
**Acceptance:** Importance chart + at least 2 PDPs saved; ranked plain-language factor list drafted.

---

### Phase 10 — Trust & calibration: "how much to trust it" (`calibrate.py`)
This is a required deliverable, not an afterthought.
**Do:**
1. **Reliability diagram** via `sklearn.calibration.calibration_curve` (n_bins=10) → `calibration_curve.png`. Plot predicted probability vs observed late-rate against the diagonal.
2. **Brier score** (`brier_score_loss`) — lower = better-calibrated probabilities. Record it.
3. **If poorly calibrated**, wrap the model with `CalibratedClassifierCV` (method `"isotonic"` if enough data, else `"sigmoid"`, using `cv` on train only) and re-plot; keep whichever calibrates better and note it.
4. **(Optional) Uncertainty band on metrics:** bootstrap the test set (e.g. 1000 resamples) to report a 95% confidence interval for ROC-AUC / F1, so the report can say "AUC ≈ 0.78 (95% CI 0.75–0.81)."
5. Write the **"how much to trust this"** section: what calibration means in plain words ("when it says 70%, it's late ~70% of the time — or not, if the curve bends away from the diagonal"), where the model is weakest (e.g. rare festival days, extreme distances, small categories), and the honest caveat that it's trained on one historical dataset and one city-mix, so it may not transfer.
**Acceptance:** Calibration figure + Brier score saved; trust/limitations section written.

---

### Phase 11 — Plain-language report (`reports/findings.md`)
**Do:** Generate/curate a short markdown report (1–2 pages) aimed at a non-technical reader, structured as:
1. **What we built** (1 paragraph).
2. **What "late" means here** (the exact label definition + why).
3. **How well it works** (key metrics in a tiny table; one line on what they mean; the confusion-matrix interpretation).
4. **Which factors matter most** (the ranked list + directions, with the importance chart embedded).
5. **How much to trust it** (calibration result + the limitations/caveats).
6. **What I'd do next** (e.g. add real promised-time data, try time-based split, more cities).
Embed the saved figures with relative paths.
**Acceptance:** `findings.md` reads cleanly start-to-finish and references the real figures and real numbers from this run.

---

### Phase 12 (Optional) — Interactive app (`app/streamlit_app.py`)
**Do:** A Streamlit app that loads `models/model.joblib`, shows input widgets (distance or pick-on-map, traffic dropdown, weather, hour slider, rider rating, multiple-deliveries, festival, city, vehicle), and on submit displays: the **late probability**, the yes/no decision using the saved threshold, a short "top reasons" list (from SHAP/permutation for that input if feasible, else the global top factors), and a calibrated-confidence caveat.
Run with `streamlit run app/streamlit_app.py`.
**Acceptance:** App launches, accepts inputs, returns a probability + explanation without crashing on edge inputs.

---

### Phase 13 (Optional) — "Make it yours"
Pick ONE angle and reflect it in the README + report:
- **Platform framing** (Swiggy / Zomato / Blinkit): adjust the rush-hour windows, SLA params, and narrative to that platform (e.g. Blinkit = quick-commerce, tighten `SLA_BASE_MIN`/`SLA_PER_KM_MIN` since promised times are ~10–20 min).
- **City filter:** if the data has a city/area field, filter to one city and compare its late-drivers to the all-data model.
- **Cost-sensitive twist:** assign a higher penalty to false negatives (missed late orders) and re-pick the threshold accordingly; show how the decision changes.

---

## 9. Module responsibilities (quick reference)

- `config.py` — every tunable constant; no logic.
- `data_loader.py` — `load_raw() -> df`, `standardize_columns(df) -> df`.
- `clean.py` — `clean(df) -> df` (trim, types, missing, coords, dedupe, drop bad target rows).
- `features.py` — `add_distance(df)`, `add_time_features(df)`, `make_label(df)`, `build_feature_frame(df) -> (X, y)` with the leakage assertion.
- `pipeline.py` — `build_preprocessor(num_cols, cat_cols, ordinal_cols)`, `make_model(name)`, `build_estimator(name) -> Pipeline`.
- `train.py` — split, baselines, search, fit, save model + metadata.
- `evaluate.py` — metrics, all eval plots, threshold tuning.
- `explain.py` — permutation importance, PDP, optional SHAP, ranked factor list.
- `calibrate.py` — reliability curve, Brier, optional CalibratedClassifierCV, bootstrap CIs.
- `predict.py` — `predict_one(order: dict) -> {"p_late": float, "is_late": bool, "top_factors": [...]}`.
- `run_all.py` — call the above in order; print a final summary; idempotent.

---

## 10. Configuration (`src/config.py`)

```python
from pathlib import Path

RANDOM_SEED = 42

# --- paths ---
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "data" / "raw" / "deliveries.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR    = ROOT / "models"
FIGURES_DIR   = ROOT / "reports" / "figures"

# --- label definition ---
LABEL_STRATEGY = "sla"          # "sla" | "fixed" | "quantile"
FIXED_THRESHOLD_MIN = 30        # used if LABEL_STRATEGY == "fixed"
LATE_QUANTILE = 0.75            # used if LABEL_STRATEGY == "quantile"
SLA_BASE_MIN = 10               # used if LABEL_STRATEGY == "sla"
SLA_PER_KM_MIN = 4
SLA_TOLERANCE = 0.20

# --- feature engineering ---
RUSH_HOURS = {12, 13, 19, 20, 21}
MAX_REASONABLE_DISTANCE_KM = 50

# --- model / eval ---
TEST_SIZE = 0.20
CV_FOLDS = 5
PRIMARY_MODEL = "hist_gbm"      # "hist_gbm" | "random_forest" | "logreg"
SELECTION_METRIC = "f1"         # or "average_precision"
TARGET_RECALL = 0.80            # threshold-tuning goal: catch ≥80% of late orders

# --- columns (canonical names after standardization) ---
NUMERIC_FEATURES = ["distance_km", "order_hour", "day_of_week",
                    "delivery_person_age", "delivery_person_ratings",
                    "vehicle_condition", "multiple_deliveries"]
ORDINAL_FEATURES = {"traffic": ["Low", "Medium", "High", "Jam"]}
CATEGORICAL_FEATURES = ["weather", "type_of_order", "type_of_vehicle",
                        "festival", "city", "is_weekend", "is_rush_hour"]
LEAKAGE_COLS = {"time_taken", "time_order_picked", "time_ordered_raw"}
```

---

## 11. Risks & mitigations

| Risk | Mitigation |
|---|---|
| **Data leakage** (using post-delivery info) | Hard assertion dropping `LEAKAGE_COLS`; `Time_taken` only builds the label. |
| **Label is circular** (late ≈ thresholded time, distance trivially predicts it) | Default to `"sla"` label that controls for distance; report the definition. |
| **Class imbalance** makes accuracy look good while missing late orders | Use F1/PR-AUC/recall, `class_weight="balanced"`, threshold tuning to `TARGET_RECALL`. |
| **Messy real columns** (typos, prefixed values, bad coords) | Robust `standardize_columns` + `COLUMN_MAP`; coord sanity checks; impute inside pipeline. |
| **Overfitting** | CV during search; report train vs test gap; keep models modest. |
| **Overconfident probabilities** | Calibration curve + Brier + optional CalibratedClassifierCV; state limitations. |
| **Non-reproducibility** | Fixed seed; pipeline saved with preprocessing; `run_all` end-to-end. |

---

## 12. Deliverables checklist (final)

- [ ] Runnable pipeline (`python -m src.run_all`).
- [ ] `models/model.joblib` + `models/metadata.json`.
- [ ] Figures: class balance, confusion matrix, ROC, PR, threshold tuning, feature importance, ≥2 PDPs, calibration. (SHAP optional.)
- [ ] `reports/findings.md` (plain-language, with the 3 required answers: factors, performance, trust).
- [ ] `README.md` + `data/README.md` (setup + how to get data).
- [ ] Baselines beaten on F1 + ROC-AUC; leakage assertion passing.
- [ ] (Optional) Streamlit app; (Optional) "make it yours" angle documented.

---

## 13. Definition of done

A reviewer can clone the repo, follow the README to drop in the dataset, run one command, and within a couple of minutes get a trained model, a folder of figures, and a plain-language report that correctly states **what is predicted, how well, which factors matter most, and how much to trust it** — with no data leakage and reproducible results.
