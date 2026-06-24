# Distance method comparison

Three distance formulas (DISTANCE_MODE) tested with the same pipeline, random seed (42), and circuity factor (1.3). Results are test-set metrics from a single 80/20 stratified split (no threshold tuning, threshold = 0.5).

## Distance distribution

| metric | `flat` | `manhattan` | `hybrid` |
|---|---|---|---|
| late rate (test) | 0.142 | 0.065 | 0.093 |
| mean distance (km) | 5.785 | 7.365 | 6.575 |
| median distance (km) | 5.036 | 6.351 | 5.704 |

## Classification metrics (threshold = 0.5)

| metric | `flat` | `manhattan` | `hybrid` |
|---|---|---|---|
| accuracy | 0.8551 | 0.9006 | 0.8768 |
| precision (late) | 0.4940 | 0.3880 | 0.4240 |
| recall (late) | 0.8968 | 0.9040 | 0.8996 |
| F1 (late) | 0.6371 | 0.5430 | 0.5764 |
| ROC-AUC | 0.9461 | 0.9664 | 0.9587 |
| PR-AUC | 0.7582 | 0.7159 | 0.7485 |

## Reading the table

- `flat`: equirectangular / straight-line distance, multiplied by circuity.
- `manhattan`: axis-aligned distance (`|dlat| + |dlon·cos(lat)|`), multiplied by circuity.
- `hybrid`: average of flat and manhattan, multiplied by circuity. Literature default for road-network approximation.

If the three modes give metrics within ~0.005 ROC-AUC of each other, the choice is mostly aesthetic -- pick `hybrid` as the principled middle ground. If one is meaningfully better, that's the one to keep.

## Raw results (JSON)

```json
[
  {
    "distance_mode": "flat",
    "late_rate": 0.14176034494137316,
    "mean_distance_km": 5.785487450723778,
    "median_distance_km": 5.035664835125384,
    "test_metrics_default": {
      "accuracy": 0.8551473823141224,
      "precision_late": 0.49401709401709404,
      "recall_late": 0.8968192397207138,
      "f1_late": 0.637090107467622,
      "roc_auc": 0.946097495671882,
      "pr_auc": 0.7581797616699459
    }
  },
  {
    "distance_mode": "manhattan",
    "late_rate": 0.06533647183052115,
    "mean_distance_km": 7.365245166460931,
    "median_distance_km": 6.350513962343516,
    "test_metrics_default": {
      "accuracy": 0.9005719313682358,
      "precision_late": 0.3880057803468208,
      "recall_late": 0.9040404040404041,
      "f1_late": 0.5429726996966633,
      "roc_auc": 0.9664340708409901,
      "pr_auc": 0.7159489210237268
    }
  },
  {
    "distance_mode": "hybrid",
    "late_rate": 0.09320896671579734,
    "mean_distance_km": 6.575366308592355,
    "median_distance_km": 5.704406020742537,
    "test_metrics_default": {
      "accuracy": 0.8768147822261328,
      "precision_late": 0.4240400667779633,
      "recall_late": 0.8996458087367178,
      "f1_late": 0.5763993948562783,
      "roc_auc": 0.958745560079702,
      "pr_auc": 0.7484503172962144
    }
  }
]
```
