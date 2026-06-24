"""Data loading and column standardisation.

Reads the raw CSV and normalises column names + categorical values so the
rest of the pipeline can rely on canonical snake_case names.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src import config


_CANONICAL_PATTERNS = [
	("id", re.compile(r"^id$", re.I)),
	("delivery_person_id", re.compile(r"delivery_person.*id", re.I)),
	("delivery_person_age", re.compile(r"delivery_person.*age", re.I)),
	("delivery_person_ratings", re.compile(r"delivery_person.*rating", re.I)),
	("restaurant_latitude", re.compile(r"restaurant.*lat", re.I)),
	("restaurant_longitude", re.compile(r"restaurant.*lon", re.I)),
	("delivery_location_latitude", re.compile(r"delivery.*location.*lat", re.I)),
	("delivery_location_longitude", re.compile(r"delivery.*location.*lon", re.I)),
	("order_date", re.compile(r"order.*date", re.I)),
	("time_order_picked", re.compile(r"time.*picked", re.I)),
	("time_ordered", re.compile(r"time.*order", re.I)),
	("weather", re.compile(r"weather", re.I)),
	("traffic", re.compile(r"road.*traffic.*density|traffic", re.I)),
	("vehicle_condition", re.compile(r"vehicle.*condition", re.I)),
	("type_of_order", re.compile(r"type.*order", re.I)),
	("type_of_vehicle", re.compile(r"type.*vehicle", re.I)),
	("multiple_deliveries", re.compile(r"multiple.*deliver", re.I)),
	("festival", re.compile(r"festival", re.I)),
	("city", re.compile(r"^city$", re.I)),
	("time_taken", re.compile(r"time.*taken", re.I)),
]

_PREFIX_AWARE = [
	"weather", "traffic", "type_of_order", "type_of_vehicle",
	"festival", "city", "time_taken", "time_ordered", "time_order_picked",
]

# Common leading phrases seen in this dataset's categorical values.
_CATEGORY_PREFIXES = [
	"conditions", "condition", "type", "vehicle", "weather",
	"festival", "city", "road traffic density",
]


def _to_snake(name: str) -> str:
	name = name.strip()
	name = re.sub(r"\s+", "_", name)
	name = re.sub(r"[^0-9a-zA-Z_]", "", name)
	return name.lower()


def _match_canonical(col: str):
	snake = _to_snake(col)
	for canonical, pattern in _CANONICAL_PATTERNS:
		if canonical in {"id", "delivery_person_id"}:
			continue
		if pattern.search(snake):
			return canonical
	for canonical, pattern in _CANONICAL_PATTERNS:
		if canonical in {"id", "delivery_person_id"} and pattern.search(snake):
			return canonical
	return None


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
	rename_map = {}
	used = set()
	for col in df.columns:
		target = _match_canonical(col)
		if target is not None and target not in used:
			rename_map[col] = target
			used.add(target)
	return df.rename(columns=rename_map)


def _strip_one(v):
	if not isinstance(v, str):
		return v
	s = v.strip()
	if " " not in s:
		return s
	_, tail = s.split(" ", 1)
	tail = tail.strip()
	# If the tail is numeric, drop the prefix ("(min) 24" -> "24")
	if tail.replace(".", "", 1).replace("-", "", 1).isdigit():
		return tail
	# Else drop a known categorical prefix ("conditions Sunny" -> "Sunny")
	head = s.split(" ", 1)[0].lower().rstrip("s") # crude singulariser
	for prefix in _CATEGORY_PREFIXES:
		if head == prefix.lower() or head == prefix.lower().rstrip("s"):
			return tail
	return s


def _strip_prefixed_values(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
	df = df.copy()
	for col in cols:
		if col not in df.columns:
			continue
		if df[col].dtype != object:
			continue
		df[col] = df[col].astype(str).str.strip()
		df[col] = df[col].map(_strip_one)
	return df


def load_raw(path=None) -> pd.DataFrame:
	csv_path = Path(path) if path is not None else config.RAW_DATA_PATH
	if not csv_path.exists():
		raise FileNotFoundError(
			"Raw data file not found at "
			+ str(csv_path)
			+ ". Download a food-delivery dataset and place it there. "
			+ "See data/README.md for instructions."
		)
	df = pd.read_csv(csv_path)
	df = standardize_columns(df)
	df = _strip_prefixed_values(df, _PREFIX_AWARE)
	return df


def inspect(df: pd.DataFrame) -> None:
	print("=" * 70)
	print("shape: {:,} rows x {} cols".format(df.shape[0], df.shape[1]))
	print("=" * 70)
	print("\nColumns and dtypes:")
	print(df.dtypes.to_string())
	print("\nFirst 3 rows:")
	with pd.option_context("display.max_columns", None, "display.width", 200):
		print(df.head(3))
	print("\nMissing values per column:")
	miss = df.isna().sum()
	miss = miss[miss > 0].sort_values(ascending=False)
	if miss.empty:
		print(" (none)")
	else:
		print(miss.to_string())
	print("\nNumeric summary:")
	with pd.option_context("display.width", 200, "display.max_columns", None):
		print(df.describe(include=np.number).T)
	if "time_taken" in df.columns:
		print("\nTarget column 'time_taken' found: dtype=" + str(df["time_taken"].dtype))
	else:
		print(
			"\nWARNING: target column 'time_taken' not found after standardisation. "
			"Inspect the printed column list above and update _CANONICAL_PATTERNS "
			"in src/data_loader.py."
		)


def main() -> None:
	df = load_raw()
	inspect(df)
	out = config.PROCESSED_DIR / "_peek_raw.csv"
	out.parent.mkdir(parents=True, exist_ok=True)
	df.head(50).to_csv(out, index=False)
	print("\nWrote 50-row peek to " + str(out))


if __name__ == "__main__":
	sys.exit(main())
