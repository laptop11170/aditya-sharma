"""Phase 5 -- Preprocessing pipeline + model factory.

Single source of truth for the ColumnTransformer layout. Models are looked
up by name so `train.py` can stay agnostic to which one is primary.
"""
from __future__ import annotations

import sys
from typing import Literal

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from src import config

ModelName = Literal["logreg", "random_forest", "hist_gbm"]


# --------------------------------------------------------------------------- #
# preprocessing
# --------------------------------------------------------------------------- #
def build_preprocessor():
	"""ColumnTransformer with numeric, ordinal, categorical branches."""
	numeric = config.NUMERIC_FEATURES
	ordinal = list(config.ORDINAL_FEATURES.keys())
	ordinal_cats = list(config.ORDINAL_FEATURES.values())
	categorical = config.CATEGORICAL_FEATURES

	numeric_pipe = Pipeline([
		("impute", SimpleImputer(strategy="median")),
		("scale", StandardScaler()),
	])

	ordinal_pipe = Pipeline([
		("impute", SimpleImputer(strategy="most_frequent")),
		("encode", OrdinalEncoder(
			categories=ordinal_cats,
			handle_unknown="use_encoded_value",
			unknown_value=-1,
		)),
	])

	categorical_pipe = Pipeline([
		("cast", FunctionTransformer(lambda df: df.astype(str), feature_names_out="one-to-one")),
		("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
		("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
	])

	return ColumnTransformer(
		transformers=[
			("num", numeric_pipe, numeric),
			("ord", ordinal_pipe, ordinal),
			("cat", categorical_pipe, categorical),
		],
		remainder="drop",
		verbose_feature_names_out=False,
	)


# --------------------------------------------------------------------------- #
# model factory
# --------------------------------------------------------------------------- #
def make_model(name: ModelName):
	if name == "logreg":
		return LogisticRegression(
			max_iter=1000,
			class_weight="balanced",
			random_state=config.RANDOM_SEED,
		)
	if name == "random_forest":
		return RandomForestClassifier(
			class_weight="balanced",
			random_state=config.RANDOM_SEED,
			n_jobs=-1,
		)
	if name == "hist_gbm":
		return HistGradientBoostingClassifier(
			random_state=config.RANDOM_SEED,
			class_weight="balanced",
		)
	raise ValueError(f"Unknown model name: {name}")


def build_estimator(name: ModelName) -> Pipeline:
	return Pipeline([
		("prep", build_preprocessor()),
		("clf", make_model(name)),
	])


# --------------------------------------------------------------------------- #
# split helper
# --------------------------------------------------------------------------- #
def split(X: pd.DataFrame, y: pd.Series):
	return train_test_split(
		X, y,
		test_size=config.TEST_SIZE,
		stratify=y,
		random_state=config.RANDOM_SEED,
	)


if __name__ == "__main__":
	est = build_estimator("hist_gbm")
	print("estimator:", type(est.named_steps["clf"]).__name__)
	est2 = build_estimator("logreg")
	print("logreg ok:", type(est2.named_steps["clf"]).__name__)
	est3 = build_estimator("random_forest")
	print("rf ok:", type(est3.named_steps["clf"]).__name__)
