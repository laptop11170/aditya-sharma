"""Cleaning module.

Takes the standardised DataFrame from ``data_loader.load_raw`` and produces
a tidy frame ready for feature engineering. Steps:

 1. Trim strings; convert literal "NaN" / "nan" / "" to real NaN.
 2. Cast known-numeric columns to numeric.
 3. Sanity-check coordinates; zero / implausibly-small values become NaN.
 4. Treat categorical NaNs as their own "Unknown" bucket *here* (they're
 not imputed in the sklearn pipeline because they're explicit labels).
 5. Drop rows whose target (``time_taken``) is missing or non-positive.
 6. Deduplicate exact rows.
 7. Write ``data/processed/clean.parquet``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


_NUMERIC_COLS = [
	"delivery_person_age",
	"delivery_person_ratings",
	"multiple_deliveries",
	"vehicle_condition",
	"time_taken",
]

_CATEGORICAL_COLS = [
	"weather",
	"traffic",
	"type_of_order",
	"type_of_vehicle",
	"festival",
	"city",
]

_LAT_COLS = ["restaurant_latitude", "delivery_location_latitude"]
_LON_COLS = ["restaurant_longitude", "delivery_location_longitude"]


def _trim_strings(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	for col in df.select_dtypes(include="object").columns:
		df[col] = df[col].astype(str).str.strip()
		mask_na = df[col].isin(["", "NaN", "nan", "NaN ", " nan", "NAN"])
		df.loc[mask_na, col] = np.nan
	return df


def _fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	for col in _NUMERIC_COLS:
		if col in df.columns:
			df[col] = pd.to_numeric(df[col], errors="coerce")
	return df


def _fix_coordinates(df: pd.DataFrame) -> pd.DataFrame:
	"""Set coords with |lat|<1 or |lon|<1 to NaN (these break distance)."""
	df = df.copy()
	for col in _LAT_COLS:
		if col in df.columns:
			bad = df[col].abs() < 1
			df.loc[bad, col] = np.nan
	for col in _LON_COLS:
		if col in df.columns:
			bad = df[col].abs() < 1
			df.loc[bad, col] = np.nan
	return df


def _categorical_unknown(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	for col in _CATEGORICAL_COLS:
		if col in df.columns:
			df[col] = df[col].fillna("Unknown")
	return df


def _drop_bad_target(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
	df = df.copy()
	before = len(df)
	if "time_taken" in df.columns:
		bad = df["time_taken"].isna() | (df["time_taken"] <= 0)
		df = df.loc[~bad].copy()
	return df, before - len(df)


def _dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
	before = len(df)
	df = df.drop_duplicates().copy()
	return df, before - len(df)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
	"""Run the full cleaning pipeline. Returns (clean_df, stats)."""
	stats: dict = {"rows_in": int(len(df))}
	df = _trim_strings(df)
	df = _fix_dtypes(df)
	df = _fix_coordinates(df)
	df, dropped_target = _drop_bad_target(df)
	df, dropped_dups = _dedupe(df)
	# Categorical "Unknown" filling happens AFTER dedupe so "Unknown" rows
	# don't all collapse together.
	df = _categorical_unknown(df)
	stats["rows_dropped_bad_target"] = int(dropped_target)
	stats["rows_dropped_duplicates"] = int(dropped_dups)
	stats["rows_out"] = int(len(df))
	return df, stats


def save_clean(df: pd.DataFrame) -> Path:
	config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
	df.to_parquet(config.CLEAN_PATH, index=False)
	return config.CLEAN_PATH


def main() -> None:
	from src.data_loader import load_raw
	print("[clean] loading raw data...")
	df = load_raw()
	print("[clean] cleaning...")
	clean_df, stats = clean(df)
	print("[clean] stats:")
	for k, v in stats.items():
		print(" {} = {:,}".format(k, v))
	path = save_clean(clean_df)
	print("[clean] wrote " + str(path))
	# Quick sanity check
	print("\n[clean] post-clean dtypes:")
	print(clean_df.dtypes.to_string())
	print("\n[clean] missing values (top 10):")
	miss = clean_df.isna().sum().sort_values(ascending=False).head(10)
	print(miss.to_string())


if __name__ == "__main__":
	sys.exit(main())
