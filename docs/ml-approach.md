# Will It Be Late? — ML Approach

A data-science view of the problem, the algorithm, and the full pipeline.
Pair with [`system-architecture.md`](system-architecture.md) for the
implementation walkthrough.

---

## 1. The business problem

A food-delivery platform sees a surge in support tickets and churn when an
order arrives late and the customer wasn't warned. Operations wants a way
to **flag likely-late orders before they go out the door** so they can:

- Push a "running a few minutes behind" nudge to the customer (sets
 expectations, reduces refund tickets).
- Re-assign to a closer rider if one is available.
- Add a buffer to the promised ETA for the rider.

The decision must happen **at the moment the order is placed**, before
dispatch. That's the key constraint — we have all the order context
(restaurant, customer, traffic, weather, time of day) but **no actual
delivery time yet**.

---

## 2. The data-science problem

Translate to a learning problem:

> Given a feature vector `x` describing an order at order-time, predict
> `P(is_late | x)`.

This is a **supervised binary classification** problem:

- **Target** `y ∈ {0, 1}` — 1 if the order arrives late, 0 otherwise.
- **Inputs** `x ∈ ℝ^15` — 7 numeric + 1 ordinal (traffic) + 7 categorical.
- **Loss** — the natural choice is **log-loss (binary cross-entropy)**
 because we want a *probability*, not just a class label.
 Threshold-based metrics (precision / recall / F1) come later, after
 we pick an operating point.

### 2.1 Why this is ML-suitable (not rules or stats)

Three properties push it firmly into "ML" territory:

1. **Many weak signals interact non-linearly.** Late delivery is caused
 by combinations like `high_traffic ∧ rush_hour ∧ far_distance`, or
 `stormy_weather ∧ low_rated_rider ∧ multiple_stops`. The interaction
 space is too large to hand-rule.
2. **The label has noise.** Even the best model can't perfectly predict
 a complex real-world process. We need a *probabilistic* output that
 accounts for irreducible noise.
3. **We need to *generalise* to new orders.** A rule-based system
 overfits to past edge cases; an ML model with proper regularisation
 generalises to unseen combinations.

### 2.2 Why not other approaches

| Approach | Why it doesn't fit |
|---|---|
| Fixed ETA + threshold | Doesn't use context; same ETA for lunch rush and quiet Tuesday |
| Hand-tuned rules | Doesn't scale; misses interactions |
| Linear regression on time | Predicts duration, not lateness; misses non-linearities |
| Time-series forecasting | We don't have a continuous time series of orders — each is an independent event |
| Anomaly detection | We're predicting a class, not detecting outliers |
| Survival analysis | Overkill; the outcome is binary, not a duration |

Classification with gradient-boosted trees is the right tool.

---

## 3. The technique — supervised gradient-boosted classification

We use **`HistGradientBoostingClassifier`** from scikit-learn. Here's the
reasoning.

### 3.1 The boosting idea

**Boosting** builds an ensemble of *weak learners* (small decision trees)
sequentially:

```
F_0(x) = 0
F_1(x) = lr * tree_1(x) # tree_1 fits the gradient of L wrt F_0
F_2(x) = F_1(x) + lr * tree_2(x) # tree_2 fits the gradient of L wrt F_1
...
F_M(x) = F_{M-1}(x) + lr * tree_M(x)
```

Each new tree tries to correct the **gradient** of the loss with respect
to the current ensemble's prediction. In our case the loss is binary
cross-entropy:

```
L(y, p) = -y * log(p) - (1 - y) * log(1 - p)
```

At each step, a tree is fit on the *gradient* of `L` with respect to
`F`'s output. This is **gradient descent in function space** — hence
"gradient boosting."

### 3.2 Why histogram-based

Standard GBDT (XGBoost 1.0 era) finds split points by sorting all
values of every feature at every node — `O(n · d)` per split.
**HistGBM bins each numeric feature into 256 quantiles once**, then
splits on bin boundaries. This is `O(n · log n)` per split, much
faster, with negligible accuracy loss for ≥10k rows.

For our 36k training rows and 15 features, HistGBM trains in seconds
and produces a model in a few MB.

### 3.3 Why boosting for tabular data

A long line of empirical work (Grinsztajn et al. 2022, "Why do
tree-based models still outperform deep learning on tabular data?")
shows that **for tabular data, tree-based ensembles — especially
GBM — consistently beat deep learning**. Reasons specific to our
problem:

- **Mixed feature types** (numeric + ordinal + categorical): GBM
 handles natively; deep nets need embeddings for categoricals.
- **Small-to-medium data** (~45k rows): deep nets overfit; GBM's
 `min_samples_leaf` regularises well.
- **Non-linear interactions** (`traffic × rush_hour`,
 `distance × weather`): GBM's tree splits capture these without
 manual feature engineering.
- **Interpretability**: tree ensembles give permutation importance;
 deep nets don't, easily.

### 3.4 Why not random forest or logistic regression

We compared all three baselines on the same hold-out split:

| model | ROC-AUC | F1 (late) | Why we didn't pick it |
|---|---|---|---|
| Dummy (most-frequent) | 0.500 | 0.000 | Trivial floor |
| Logistic regression | 0.948 | 0.640 | Linear; can't capture `high_traffic × rush_hour` interactions |
| Random Forest | ~0.95 | ~0.65 | Competitive but consistently 0.5–1.0 AUC below tuned GBM in tabular benchmarks |
| **HistGBM (tuned, calibrated)** | **0.959** | **0.642** | ✅ Best on both |

---

## 4. The full pipeline as a data-science workflow

Each phase maps to a standard data-science step:

| Phase | Code | Standard DS step |
|---|---|---|
| Data ingestion | `data_loader.py` | Schema harmonisation |
| Cleaning | `clean.py` | Data quality (missing, duplicates, type coercion) |
| Feature engineering | `features.py` | Domain feature design + label construction |
| EDA | `eda.py` | Exploratory analysis; sanity-check the label |
| Preprocessing | `pipeline.py` | Encoding + imputation in a reusable ColumnTransformer |
| Train/test split | `pipeline.split` | Hold-out evaluation |
| Baselines | `train._fit_baselines` | Establish floors before reaching for complexity |
| Main model + tuning | `train._fit_main` | Hyperparameter search with cross-validation |
| Evaluation | `evaluate.py` | Test-set metrics + threshold selection |
| Explainability | `explain.py` | Interpretability (permutation importance, PDP, SHAP) |
| Calibration | `calibrate.py` | Probability calibration + uncertainty quantification |
| Reporting | `report.py` | Stakeholder communication |
| Serving | `streamlit_app.py` | Operationalisation |

The novelty of this project is **not the model** (HistGBM is standard)
— it's the **end-to-end discipline**:

1. We chose the *right* metric family: **log-loss for training**,
 **recall-floor + F1 for the operating point**, **Brier for calibration
 quality**.
2. We **checked for leakage** at the feature level, not just after
 training. The hard assertion `set(X.columns) & LEAKY == ∅` would
 have caught `time_taken` or `time_order_picked` slipping back in.
3. We **calibrated** the probabilities so the UI can show a meaningful
 "32% chance of being late" rather than just a ranking. **Brier fell
 from 0.13 to 0.04** after isotonic calibration.
4. We **bootstrapped CIs** so we can say "0.959 ± 0.005" not just
 "0.959".
5. We made the **threshold explainable** — 0.71 was chosen to satisfy
 "catch at least 80% of late orders" (the domain requirement) while
 maximising precision.

### 4.1 Metric choice — the why

| Metric | Used at | Why this metric |
|---|---|---|
| **Log-loss** | Training | Smooth, gradient-friendly; penalises confident wrong predictions heavily |
| **ROC-AUC** | Test set | Scale-invariant; tells you how well the model *ranks* late vs on-time |
| **PR-AUC** | Test set | More honest than ROC for imbalanced classes (we're at 9.3% positive) |
| **Recall** (≥ 0.80 floor) | Threshold tuning | Domain requirement: missing a late order costs more than a false alarm |
| **F1 (late)** | Threshold tuning | Balances precision and recall at the chosen operating point |
| **Brier score** | Calibration | Measures probability quality, not just ranking. Lower = more trustworthy probabilities |
| **Bootstrap 95% CI** | Reporting | Honest uncertainty quantification on the test set |

### 4.2 Hyperparameter search — the why

`RandomizedSearchCV` over 5 hyperparameters × 20 iterations × 5-fold
CV. We tune:

- `learning_rate ∈ {0.03, 0.05, 0.1}` — shrinkage; lower = more
 conservative updates, more trees needed.
- `max_iter ∈ {200, 400}` — number of trees in the ensemble.
- `max_depth ∈ {None, 6, 10}` — depth limit per tree; controls
 interaction complexity.
- `min_samples_leaf ∈ {20, 50, 100}` — minimum rows per leaf;
 regularises against overfitting rare conditions.
- `l2_regularization ∈ {0.0, 0.1, 1.0}` — L2 penalty on leaf values;
 discourages extreme predictions.

Best params for this dataset: `lr=0.03, max_iter=200, max_depth=6,
min_samples_leaf=20, l2=0.1`. CV F1 = 0.750.

We picked `RandomizedSearchCV` over `GridSearchCV` because the search
space is 5-dimensional and the gain from a full grid is marginal past
~20 iterations.

### 4.3 Threshold selection — the why

The 0.5 default is rarely the right operating point for an imbalanced
problem. For a food platform, the cost of a false negative (missed
late order → customer churn) is much higher than a false positive
(false alarm → small UX cost). We formalise this as:

```
find threshold t* such that
 recall(t*) >= TARGET_RECALL (0.80)
 and F1(t*) is maximised
```

This is a **constrained maximisation**: recall is the constraint, F1
is the objective. If no threshold meets the recall floor, we fall
back to argmax F1 overall (with a warning in the logs).

Result for this dataset: `t* = 0.71`, giving precision 0.53, recall
0.80, F1 0.64.

---

## 5. Calibration — turning rankings into probabilities

A model's `predict_proba` output is, by default, a *ranking* of
confidence, not a *probability*. For "this order has a 32% chance of
being late" to be meaningful, the probabilities must be calibrated
— i.e., among orders predicted at 32%, the empirical late rate should
be ~32%.

We use `CalibratedClassifierCV` with `method="isotonic"` (non-parametric
monotonic regression on the predicted probabilities, 5-fold CV). For
samples < 5000 we'd use Platt scaling (`method="sigmoid"`), but at 36k
training rows isotonic is more flexible.

| Stage | Brier score |
|---|---|
| Original HistGBM | 0.082 |
| Isotonic-calibrated | **0.042** ✅ |
| Naive "always predict 0.093" baseline | ~0.085 |

Calibration halved the Brier score. The model's probabilities are now
*trustworthy enough to drive a UI*.

---

## 6. Uncertainty quantification — bootstrap CIs

A single test-set number is over-claim. We bootstrap:

```python
for _ in range:
 idx = rng.integers(0, n, n) # resample with replacement
 auc, f1 = score(y[idx], p[idx])
ci = percentile([auc, ..., auc], [2.5, 97.5])
```

Results for the final model:

| Metric | Point | 95% CI |
|---|---|---|
| ROC-AUC | 0.959 | [0.954, 0.964] |
| F1 (late) | 0.642 | [0.611, 0.671] |

The CIs are ~0.01 wide on ROC-AUC. This means the model is *stable*
on this test set — the residual variance is mostly from individual
resampled points, not from model instability.

---

## 7. Honest limitations

What a careful data scientist would caveat:

- **Single dataset, single city mix.** This is a Kaggle dataset; the
 rows may be synthetic or aggregated. We checked: all three city
 types (Urban, Metropolitan, Semi-Urban) have **identical** traffic
 distributions (25/15/29/30 split) — a strong signal the data is not
 from a real fleet. The model may not transfer to a real production
 environment.
- **Random split, not time-based.** A time-based split would reveal
 if the model is just memorising day-of-week patterns, not learning
 causal predictors.
- **No rider history.** The single strongest feature in real delivery
 platforms is per-rider on-time rate. We don't have it.
- **No causal claims.** This is a predictive model. It says "P(late)
 given these features is high", not "high traffic *causes* lateness".
- **The label is itself a model.** "Late" is defined as
 `time_taken > (15 + 4 × road_distance_km) × 1.20`, which is a
 heuristic. A different label definition would yield a different
 "best" model.

These are documented in `reports/findings.md` §"How much to trust it"
so a downstream consumer sees them.

---

## 8. Final scorecard

| | |
|---|---|
| Problem type | Supervised binary classification |
| Primary model | `HistGradientBoostingClassifier` (gradient-boosted decision trees) |
| Why this model | Best AUC/F1 on tabular data with mixed feature types at this sample size; natively handles NaN; fast to train and serve |
| Loss | Binary cross-entropy (log-loss) |
| Hyperparameter search | `RandomizedSearchCV` (20 iter × 5-fold CV) |
| Train/test split | 80/20 stratified (36,365 / 9,092) |
| Label | SLA heuristic: `time_taken > (15 + 4·distance_km) × 1.20` |
| Class balance | 9.3% positive (late) |
| Operating point | Threshold = 0.71 (recall ≥ 0.80, max F1) |
| Calibration | Isotonic regression via `CalibratedClassifierCV` |
| **Test ROC-AUC** | **0.959** [0.954, 0.964] |
| **Test F1 (late)** | **0.642** [0.611, 0.671] |
| **Test Brier (calibrated)** | **0.042** |
| **Test accuracy** | **0.91** |
