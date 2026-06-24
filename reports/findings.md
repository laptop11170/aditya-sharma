# Will It Be Late? -- Findings

## What we built

A binary classifier that predicts whether a food-delivery order will be
late, trained on 45,457 cleaned historical orders. We also
built a small UI to score new orders, plus reliability plots and
per-feature explanations so the prediction is auditable.

## What "late" means here

SLA strategy: `time_taken > (15 + 4 * distance_km) * (1 + 0.2)`. The base / per-km / tolerance parameters are in
`src/config.py`. On this dataset the late rate is **9.3%**
(4,237 late orders out of 45,457).

## How well it works

Test-set metrics (20% held-out, stratified). "Tuned" uses the
threshold chosen by Phase 8 to maximise F1 subject to a recall floor of
80%; "default" uses 0.5.

| metric | tuned (thr=0.71) | default (0.5) |
|---|---|---|
| accuracy | 0.915 | 0.881 |
| precision (late) | 0.528 | 0.432 |
| recall (late) | 0.802 | 0.894 |
| F1 (late) | 0.637 | 0.583 |
| ROC-AUC | 0.959 | 0.959 |
| PR-AUC | 0.747 | 0.747 |

Baselines on the same split:

| model | F1 (late) | ROC-AUC |
|---|---|---|
| model | F1 (late) | ROC-AUC |
| dummy_most_frequent | 0.000 | 0.500 |
| logreg | 0.583 | 0.962 |

The confusion matrix and curves are in `reports/figures/`:

- `confusion_matrix.png`
- `roc_curve.png`, `pr_curve.png`
- `threshold_tuning.png`
- `calibration_curve.png`

## Which factors matter most

The most predictive signals (permutation importance on the test set):

# Top factors (draft for findings.md)

Permutation importance on the test set, aggregated back to original features:

- **distance_km** -- drop in F1 = 0.2576 (more likely to be late)
- **multiple_deliveries** -- drop in F1 = 0.0737 (more likely to be late)
- **is_rush_hour_0** -- drop in F1 = 0.0210 (more likely to be late)
- **weather_Stormy** -- drop in F1 = 0.0086 (more likely to be late)
- **delivery_person_age** -- drop in F1 = 0.0057 (more likely to be late)
- **order_hour** -- drop in F1 = 0.0048 (more likely to be late)
- **delivery_person_ratings** -- drop in F1 = 0.0045 (more likely to be late)
- **traffic** -- drop in F1 = 0.0045 (more likely to be late)
- **festival_Yes** -- drop in F1 = 0.0042 (more likely to be late)
- **weather_Sunny** -- drop in F1 = 0.0038 (more likely to be late)


![feature importance](figures/feature_importance.png)

## How much to trust it

- Brier score (lower = better-calibrated probabilities): **0.0423** (original 0.0816, calibrated 0.0423).
- Bootstrap 95% CI on ROC-AUC: **0.959** [0.9544404049562841, 0.963732136880437]
- Bootstrap 95% CI on F1 (late, threshold 0.71): **0.642** [0.6114487924978572, 0.6708016818260727]
- Reliability curve: `reports/figures/calibration_curve.png`.

### Limitations

- One dataset, one platform, one city mix. Performance may not transfer
 to a different market, fleet size, or weather distribution.
- Many features are noisy proxies: `traffic` is a coarse label;
 `weather` is a coarse label; rider ID is not modelled.
- Time-based split was *not* used (Phase 5 stretch goal). Random
 splits can leak time-of-day effects. Re-evaluate with a time-based
 holdout before trusting this for production.
- The label assumes a uniform SLA; real platforms differentiate.

## What I would do next

1. Add promised-vs-actual delivery time so the model can compare against
 an observed promise instead of a fixed SLA.
2. Use a time-based train/test split and re-measure.
3. Train per-city or per-rider models if the segment size supports it.
4. Pull rider-level history (rolling on-time rate) -- often the strongest
 single feature.
5. Use SHAP force plots in the UI to explain each individual prediction.
