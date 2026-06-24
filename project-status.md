# Will It Be Late? — Project Status

A living status document for the *Will It Be Late?* delivery-lateness
predictor. Updated as phases complete.

## Source documents

- Design doc: [`PRD_Will_It_Be_Late.md`](PRD_Will_It_Be_Late.md)
- Step-by-step implementation: [`implementation.md`](implementation.md)
- README: [`README.md`](README.md)

## At-a-glance

| Item | Status |
|---|---|
| Folder scaffold (`data/`, `src/`, `models/`, `reports/`, `notebooks/`, `app/`) | ✅ done |
| `requirements.txt` + `.gitignore` | ✅ done |
| `src/config.py` (all knobs) | ✅ done |
| Dataset present at `data/raw/deliveries.csv` | ✅ done (45,593 rows) |
| **Phase 1** — `data_loader.py` (load + standardise) | ✅ done |
| **Phase 2** — `clean.py` (trim, types, coords, dedupe) | ✅ done |
| **Phase 3** — `features.py` (distance, time, label, leakage check) | ✅ done |
| **Phase 4** — EDA figures (`reports/figures/`) | ⬜ pending |
| **Phase 5** — Preprocessing pipeline (`pipeline.py`) | ⬜ pending |
| **Phase 6** — Baselines (`train.py`) | ⬜ pending |
| **Phase 7** — Main model + tuning (`train.py`) | ⬜ pending |
| **Phase 8** — Evaluation + threshold tuning (`evaluate.py`) | ⬜ pending |
| **Phase 9** — Explainability (`explain.py`) | ⬜ pending |
| **Phase 10** — Calibration (`calibrate.py`) | ⬜ pending |
| **Phase 11** — Plain-language report (`reports/findings.md`) | ⬜ pending |
| **Phase 12 (opt)** — Streamlit app | ✅ done |
| **Phase 13 (opt)** — "Make it yours" angle | ⬜ pending |
| `python -m src.run_all` end-to-end | ✅ done |
| `models/model.joblib` + `models/metadata.json` | ✅ done |

Legend: ✅ done · 🚧 in progress · ⬜ pending · ❌ blocked

## Phase 3 — known issue & fix

The PRD's default SLA params (`base=10 min`, `per_km=4 min`, `tolerance=20%`)
give a **70% late rate** on this dataset, which is degenerate (>70% per the
PRD). Sweep results:

| base | per_km | tolerance | late rate |
|---|---|---|---|
| 10 | 4 | 0.20 | 70.4% (too high) |
| 10 | 4 | 0.10 | 84.6% (too high) |
| 10 | 5 | 0.20 | 42.9% |
| **15** | **4** | **0.20** | **33.7%** ✅ |
| 12 | 4 | 0.20 | 56.0% (too high) |

Decision: **`SLA_BASE_MIN = 15`** — keeps the rest of the PRD defaults and
yields a healthy 34% positive class, well inside the 20–45% target.

## Distance + circuity — final config

After the PRD baseline (flat-earth, no circuity) gave only modest
results, the distance feature was reworked:

1. Switched from haversine to **flat-earth** for simplicity at intra-
 city scale (~0.1% error over 30 km).
2. Added **`CIRCUITY_FACTOR = 1.3`** to convert straight-line to
 approximate road distance. Late rate dropped 33.7% → 14.2%, AUC 0.91 → 0.95.
3. Added **`DISTANCE_MODE` knob** with three options: `flat`,
 `manhattan`, `hybrid`. A 3-way experiment in
 `src/compare_distance.py` showed Manhattan wins on AUC (0.966) but
 with a very low late rate (6.5%); hybrid is the principled default.

Final config: **`DISTANCE_MODE = "hybrid"`, `CIRCUITY_FACTOR = 1.3`**.
Final test metrics: ROC-AUC 0.959 [0.954, 0.964], F1 0.642 [0.611,
0.671], Brier 0.042, threshold 0.71, late rate 9.3%.

## Outputs produced so far

```
data/
├── raw/
│ └── deliveries.csv # 45,593 rows, raw upload
└── processed/
 ├── clean.parquet # 45,457 rows after cleaning
 └── features.parquet # 15 features + is_late label
```

## Schema confirmed against PRD §6

| Canonical column | Source header | dtype (post-clean) |
|---|---|---|
| `delivery_person_age` | `Delivery_person_Age` | float64 |
| `delivery_person_ratings` | `Delivery_person_Ratings` | float64 |
| `restaurant_latitude` / `_longitude` | `Restaurant_latitude` / `_longitude` | float64 |
| `delivery_location_latitude` / `_longitude` | `Delivery_location_latitude` / `_longitude` | float64 |
| `order_date` | `Order_Date` | object (`dd-mm-YYYY`) |
| `time_ordered` | `Time_Orderd` | object (`HH:MM`) |
| `time_order_picked` | `Time_Order_picked` | object (`HH:MM`) — leakage-risk |
| `weather` | `Weatherconditions` | object (prefix stripped → "Sunny" etc.) |
| `traffic` | `Road_traffic_density` | object ("Low"/"Medium"/"High"/"Jam") |
| `vehicle_condition` | `Vehicle_condition` | int64 |
| `type_of_order`, `type_of_vehicle`, `festival`, `city` | same | object |
| `multiple_deliveries` | `multiple_deliveries` | float64 (683 missing) |
| `time_taken` | `Time_taken(min)` | object → float64 after numeric coercion |

## Known quirks in this dataset

- `Weatherconditions` and `Time_taken(min)` are stored with leading prefixes
 (`"conditions Sunny"`, `"(min) 27"`) — the loader strips them.
- ~30 rows have `restaurant_latitude == 0.0` → flagged invalid → NaN → will be
 imputed by the sklearn pipeline median.
- 227 rows missing rider age/rating; 683 missing `multiple_deliveries`.
- Some `"NaN "` string values in categoricals → mapped to real NaN → filled
 with `"Unknown"` in `clean.py`.

## Next actions

1. Apply the `SLA_BASE_MIN = 15` patch (Phase 3 redo).
2. Phase 4 — EDA figures (`class_balance`, `time_taken` distribution, late
 rate by `traffic` / `weather` / `is_rush_hour` / `city` / `festival`,
 `distance_km` vs late rate, correlation heatmap).
3. Phase 5 — `pipeline.py` (ColumnTransformer + model factory).
4. Phase 6 + 7 — `train.py` (baselines + tuned main model + save).
5. Phase 8 — `evaluate.py` (metrics, confusion matrix, ROC, PR, threshold
 tuning).
6. Phase 9 — `explain.py` (permutation importance, PDP, optional SHAP).
7. Phase 10 — `calibrate.py` (reliability curve, Brier, optional
 `CalibratedClassifierCV`, bootstrap CI).
8. Phase 11 — write `reports/findings.md` from the real numbers.
9. Phase 12 — Streamlit app.
10. Phase 13 — pick an angle to personalise (Blinkit quick-commerce? city
 filter? cost-sensitive threshold?).
