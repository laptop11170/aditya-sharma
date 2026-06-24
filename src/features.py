"""Feature engineering + label creation.

This is the most important phase: it produces the model inputs (X) and
the binary target (y). Two design decisions live here:

 1. Distance is computed via haversine on the raw lat/long (we DROP the
 raw lat/long before training to avoid memorising exact restaurants).
 2. The ``is_late`` label is configurable. Default = "sla" so the model
 must learn what makes an order late *beyond* how far it is.

A hard assertion blocks any leakage column from sneaking into X.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


# ---------------------------------------------------------------------------
# distance
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
	"""Great-circle distance in km (R=6371). Kept for reference / comparison.

	For intra-city distances (≤ ~50 km) this is accurate to ~0.5%, but the
	equirectangular projection below is ~50x simpler and within ~0.05%
	at these scales. Use ``flat_earth_km`` for the actual pipeline.
	"""
	R = 6371.0 # earth radius in km
	lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
	dlat = lat2 - lat1
	dlon = lon2 - lon1
	a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
	return 2 * R * np.arcsin(np.sqrt(a))


def flat_earth_km(lat1, lon1, lat2, lon2) -> np.ndarray:
	"""Equirectangular (flat-earth) distance in km.

	Projects longitude differences onto ground distance using the
	average-latitude cosine factor. One trig call per pair, no
	square roots of trig. Accurate to ~0.05% at 30 km and ~0.5% at
	500 km -- more than enough for intra-city food delivery.

	Args are array-like (degrees); output is km.
	"""
	KM_PER_DEG = 111.32 # mean km per degree of latitude
	lat1 = np.asarray(lat1, dtype=float)
	lon1 = np.asarray(lon1, dtype=float)
	lat2 = np.asarray(lat2, dtype=float)
	lon2 = np.asarray(lon2, dtype=float)
	mean_lat_rad = np.radians((lat1 + lat2) / 2.0)
	dlat = lat2 - lat1
	dlon = (lon2 - lon1) * np.cos(mean_lat_rad)
	return KM_PER_DEG * np.sqrt(dlat ** 2 + dlon ** 2)


def manhattan_km(lat1, lon1, lat2, lon2) -> np.ndarray:
	"""Manhattan (L1) distance in km.

	Sum of |dlat| and |dlon·cos(lat)| scaled by km/degree. No sqrt, just
	abs + add. Upper-bounds axis-aligned road distance in a grid city.

	Args are array-like (degrees); output is km.
	"""
	KM_PER_DEG = 111.32
	lat1 = np.asarray(lat1, dtype=float)
	lon1 = np.asarray(lon1, dtype=float)
	lat2 = np.asarray(lat2, dtype=float)
	lon2 = np.asarray(lon2, dtype=float)
	mean_lat_rad = np.radians((lat1 + lat2) / 2.0)
	dlat = np.abs(lat2 - lat1)
	dlon = np.abs(lon2 - lon1) * np.cos(mean_lat_rad)
	return KM_PER_DEG * (dlat + dlon)


def hybrid_km(lat1, lon1, lat2, lon2) -> np.ndarray:
	"""Average of flat-earth and Manhattan. Literature default for
	road-network distance approximation. Smoother than pure Manhattan
	(less brittle on diagonals), more direction-aware than pure flat.
	"""
	return 0.5 * (flat_earth_km(lat1, lon1, lat2, lon2)
			 + manhattan_km(lat1, lon1, lat2, lon2))


def distance_km(lat1, lon1, lat2, lon2, mode: str | None = None) -> np.ndarray:
	"""Dispatch to the configured distance function.

	``mode`` defaults to ``config.DISTANCE_MODE`` if None.
	"""
	mode = mode or config.DISTANCE_MODE
	if mode == "flat":
		return flat_earth_km(lat1, lon1, lat2, lon2)
	if mode == "manhattan":
		return manhattan_km(lat1, lon1, lat2, lon2)
	if mode == "hybrid":
		return hybrid_km(lat1, lon1, lat2, lon2)
	raise ValueError(f"Unknown DISTANCE_MODE: {mode!r}")


def add_distance(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
	df = df.copy()
	missing = {"restaurant_latitude", "restaurant_longitude",
	"delivery_location_latitude", "delivery_location_longitude"} - set(df.columns)
	if missing:
		raise KeyError("Missing coord columns: " + ", ".join(sorted(missing)))
	df["distance_km"] = distance_km(
		df["restaurant_latitude"],
		df["restaurant_longitude"],
		df["delivery_location_latitude"],
		df["delivery_location_longitude"],
	)
	if config.CIRCUITY_FACTOR != 1.0:
		df["distance_km"] = df["distance_km"] * config.CIRCUITY_FACTOR
	absurd = df["distance_km"] > config.MAX_REASONABLE_DISTANCE_KM
	n_absurd = int(absurd.sum())
	df.loc[absurd, "distance_km"] = np.nan
	return df, {"distance_absurd_clipped": n_absurd, "circuity_factor": config.CIRCUITY_FACTOR}


# ---------------------------------------------------------------------------
# time features
# ---------------------------------------------------------------------------

def add_time_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
	df = df.copy()
	n_parsed = {"date": 0, "hour": 0}

	if "order_date" in df.columns:
		dates = pd.to_datetime(df["order_date"], format="%d-%m-%Y", errors="coerce")
		df["order_date_parsed"] = dates
		df["day_of_week"] = dates.dt.dayofweek # Monday=0 .. Sunday=6
		df["is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype("Int64")
		n_parsed["date"] = int(dates.notna().sum())

	if "time_ordered" in df.columns:
		times = pd.to_datetime(df["time_ordered"], format="%H:%M", errors="coerce")
		df["order_hour"] = times.dt.hour.astype("Int64")
		df["is_rush_hour"] = df["order_hour"].isin(config.RUSH_HOURS).astype("Int64")
		n_parsed["hour"] = int(times.notna().sum())

	return df, n_parsed


# ---------------------------------------------------------------------------
# label
# ---------------------------------------------------------------------------

def make_label(df: pd.DataFrame) -> tuple[pd.Series, dict]:
	"""Build the binary ``is_late`` target from ``time_taken`` + ``distance_km``.

 ``strategy`` is taken from ``config.LABEL_STRATEGY``:

 * ``"sla"`` (default): ``is_late = time_taken > SLA_BASE_MIN + SLA_PER_KM_MIN * distance_km`` * (1 + SLA_TOLERANCE)
 * ``"fixed"``: ``is_late = time_taken > FIXED_THRESHOLD_MIN``
 * ``"quantile"``: ``is_late = time_taken > time_taken.quantile(LATE_QUANTILE)``
 """
	if "time_taken" not in df.columns:
		raise KeyError("time_taken column required to build label.")

	strategy = config.LABEL_STRATEGY
	time_taken = df["time_taken"].astype(float)

	if strategy == "fixed":
		thr = float(config.FIXED_THRESHOLD_MIN)
		y = (time_taken > thr).astype(int)
		info = {"strategy": strategy, "threshold_min": thr}

	elif strategy == "quantile":
		thr = float(time_taken.quantile(config.LATE_QUANTILE))
		y = (time_taken > thr).astype(int)
		info = {"strategy": strategy, "threshold_min": thr,
		"quantile": config.LATE_QUANTILE}

	elif strategy == "sla":
		if "distance_km" not in df.columns:
			raise KeyError("sla strategy requires distance_km; call add_distance first.")
		expected = (config.SLA_BASE_MIN
		+ config.SLA_PER_KM_MIN * df["distance_km"].astype(float))
		thr_per_row = expected * (1.0 + config.SLA_TOLERANCE)
		y = (time_taken > thr_per_row).astype(int)
		info = {"strategy": strategy,
		"base_min": config.SLA_BASE_MIN,
		"per_km_min": config.SLA_PER_KM_MIN,
		"tolerance": config.SLA_TOLERANCE}

	else:
		raise ValueError("Unknown LABEL_STRATEGY: " + strategy)

	info["late_rate"] = float(y.mean())
	info["n_late"] = int(y.sum())
	info["n_total"] = int(len(y))
	return y, info


# ---------------------------------------------------------------------------
# feature assembly
# ---------------------------------------------------------------------------

_FEATURE_COLS = [
	# numeric
	"distance_km", "order_hour", "day_of_week",
	"delivery_person_age", "delivery_person_ratings",
	"vehicle_condition", "multiple_deliveries",
	# ordinal
	"traffic",
	# categorical
	"weather", "type_of_order", "type_of_vehicle", "festival", "city",
	# binary flags
	"is_weekend", "is_rush_hour",
]


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
	"""Drop leakage columns and assemble the final ``X, y``."""
	df = df.copy()
	df, dist_stats = add_distance(df)
	df, parse_stats = add_time_features(df)
	y, label_info = make_label(df)

	# At this point we MUST drop the target-source columns from the frame we
	# will feed to the model. The label itself is already extracted into y.
	df = df.drop(columns=[c for c in config.LEAKAGE_COLS if c in df.columns])

	missing = [c for c in _FEATURE_COLS if c not in df.columns]
	if missing:
		raise KeyError("Missing feature columns: " + ", ".join(missing))

	X = df[_FEATURE_COLS].copy()
	# Ensure Int64 nullable types where applicable.
	for col in ["order_hour", "day_of_week", "is_weekend", "is_rush_hour"]:
		if col in X.columns:
			X[col] = X[col].astype("Int64")

	# Final check on the assembled X.
	bad_in_X = set(X.columns) & config.LEAKAGE_COLS
	if bad_in_X:
		raise RuntimeError("Leakage column(s) in assembled X: " + ", ".join(sorted(bad_in_X)))

	info = {"distance": dist_stats, "parse": parse_stats, "label": label_info,
	"feature_cols": _FEATURE_COLS}
	return X, y, info


def save_features(X: pd.DataFrame, y: pd.Series) -> Path:
	config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
	out = config.FEATURES_PATH
	combined = X.copy()
	combined["__is_late__"] = y.values
	combined.to_parquet(out, index=False)
	return out


def main() -> None:
	clean_path = config.CLEAN_PATH
	if not clean_path.exists():
		raise FileNotFoundError("Run src.clean first to produce " + str(clean_path))
	print("[features] reading " + str(clean_path))
	df = pd.read_parquet(clean_path)
	print("[features] building feature frame...")
	X, y, info = build_feature_frame(df)
	print("[features] distance stats:", info["distance"])
	print("[features] parse stats: ", info["parse"])
	print("[features] label info:")
	for k, v in info["label"].items():
		print(" {} = {}".format(k, v))
	print("[features] X.shape =", X.shape)
	print("[features] X.head(3):")
	with pd.option_context("display.max_columns", None, "display.width", 200):
		print(X.head(3))
	print("[features] X.isna().sum():")
	print(X.isna().sum().to_string())
	path = save_features(X, y)
	print("[features] wrote " + str(path))


if __name__ == "__main__":
	sys.exit(main())
