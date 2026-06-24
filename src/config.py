"""Central configuration for the 'Will It Be Late?' pipeline.

All knobs (paths, label definitions, feature lists, model choices, evaluation
constants) live here so logic files stay free of magic numbers and the
pipeline is reproducible.
"""
from pathlib import Path

RANDOM_SEED = 42

# --- paths --------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "data" / "raw" / "deliveries.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_PATH = PROCESSED_DIR / "clean.parquet"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
FIGURES_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "findings.md"

# --- label definition ---------------------------------------------------------
LABEL_STRATEGY = "sla"          # "sla" | "fixed" | "quantile"
FIXED_THRESHOLD_MIN = 30        # used if LABEL_STRATEGY == "fixed"
LATE_QUANTILE = 0.75            # used if LABEL_STRATEGY == "quantile"
SLA_BASE_MIN = 15               # used if LABEL_STRATEGY == "sla"
SLA_PER_KM_MIN = 4
SLA_TOLERANCE = 0.20

# --- feature engineering ------------------------------------------------------
RUSH_HOURS = {12, 13, 19, 20, 21}
MAX_REASONABLE_DISTANCE_KM = 50
# Distance mode: how to compute distance between restaurant and delivery.
# "flat" -- equirectangular / straight-line
# "manhattan" -- axis-aligned (good for grid cities)
# "hybrid" -- average of flat and manhattan (literature default)
# Indian cities are not grid-aligned; hybrid is a safe general-purpose choice.
DISTANCE_MODE = "hybrid"
# Cities are not straight-line: roads, blocks, one-ways add to the
# distance between two points. Multiply the chosen mode by this factor
# to approximate road distance. Set to 1.0 to disable.
CIRCUITY_FACTOR = 1.3

# --- model / eval -------------------------------------------------------------
TEST_SIZE = 0.20
CV_FOLDS = 5
PRIMARY_MODEL = "hist_gbm"      # "hist_gbm" | "random_forest" | "logreg"
SELECTION_METRIC = "f1"         # or "average_precision"
TARGET_RECALL = 0.80            # threshold-tuning goal: catch >=80% of late orders
N_BINS_CALIBRATION = 10
N_BOOTSTRAP = 1000              # bootstrap resamples for CI on test metrics
N_PERMUTATION_REPEATS = 10      # permutation importance repeats

# --- columns (canonical names after standardization) -------------------------
NUMERIC_FEATURES = [
    "distance_km",
    "order_hour",
    "day_of_week",
    "delivery_person_age",
    "delivery_person_ratings",
    "vehicle_condition",
    "multiple_deliveries",
]
ORDINAL_FEATURES = {"traffic": ["Low", "Medium", "High", "Jam"]}
CATEGORICAL_FEATURES = [
    "weather",
    "type_of_order",
    "type_of_vehicle",
    "festival",
    "city",
    "is_weekend",
    "is_rush_hour",
]
LEAKAGE_COLS = {"time_taken", "time_order_picked", "time_ordered_raw"}
