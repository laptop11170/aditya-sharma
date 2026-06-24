"""Phase 6 + 7 -- Baselines and tuned main model.

Trains:

* ``DummyClassifier`` (most_frequent) -- the floor.
* ``LogisticRegression`` wrapped in the ColumnTransformer -- a real baseline.
* ``PRIMARY_MODEL`` (default HistGBM) tuned with ``RandomizedSearchCV``.

Writes ``models/model.joblib`` and ``models/metadata.json``.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
	average_precision_score,
	f1_score,
	precision_score,
	recall_score,
	roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV

from src import config
from src.features import build_feature_frame
from src.pipeline import build_estimator, make_model, split

# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _binary_metrics(y_true, y_pred, y_proba) -> dict:
	return {
		"accuracy": float((y_pred == y_true).mean()),
		"precision_late": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
		"recall_late": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
		"f1_late": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
		"roc_auc": float(roc_auc_score(y_true, y_proba)),
		"pr_auc": float(average_precision_score(y_true, y_proba)),
	}


# --------------------------------------------------------------------------- #
# baselines
# --------------------------------------------------------------------------- #
def _fit_baselines(X_train, y_train, X_test, y_test) -> dict:
	results = {}

	# Dummy
	dum = DummyClassifier(strategy="most_frequent", random_state=config.RANDOM_SEED)
	dum.fit(X_train, y_train)
	pred = dum.predict(X_test)
	# DummyClassifier has no useful proba; use class prior from train.
	proba = np.full(len(y_test), float(y_train.mean()))
	results["dummy_most_frequent"] = _binary_metrics(y_test, pred, proba)

	# Logistic regression in the full pipeline
	logreg = build_estimator("logreg")
	logreg.fit(X_train, y_train)
	proba = logreg.predict_proba(X_test)[:, 1]
	pred = (proba >= 0.5).astype(int)
	results["logreg"] = _binary_metrics(y_test, pred, proba)

	return results


# --------------------------------------------------------------------------- #
# main model + tuning
# --------------------------------------------------------------------------- #
_HIST_GBM_GRID = {
	"clf__learning_rate": [0.03, 0.05, 0.1],
	"clf__max_iter": [200, 400],
	"clf__max_depth": [None, 6, 10],
	"clf__min_samples_leaf": [20, 50, 100],
	"clf__l2_regularization": [0.0, 0.1, 1.0],
}
_RF_GRID = {
	"clf__n_estimators": [200, 400],
	"clf__max_depth": [None, 10, 20],
	"clf__min_samples_leaf": [1, 5, 20],
	"clf__max_features": ["sqrt", 0.5],
}


def _grid_for(name: str) -> dict:
	if name == "hist_gbm":
		return _HIST_GBM_GRID
	if name == "random_forest":
		return _RF_GRID
	raise ValueError(f"No grid for model {name}")


def _fit_main(X_train, y_train):
	est = build_estimator(config.PRIMARY_MODEL)
	search = RandomizedSearchCV(
		est,
		param_distributions=_grid_for(config.PRIMARY_MODEL),
		n_iter=20,
		scoring=config.SELECTION_METRIC,
		cv=config.CV_FOLDS,
		random_state=config.RANDOM_SEED,
		n_jobs=-1,
		refit=True,
	)
	search.fit(X_train, y_train)
	return search


# --------------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------------- #
def _write_metadata(label_info, baselines, main_metrics, best_params, cv_score, threshold=None):
	meta = {
		"label_strategy": config.LABEL_STRATEGY,
		"sla_base_min": config.SLA_BASE_MIN,
		"sla_per_km_min": config.SLA_PER_KM_MIN,
		"sla_tolerance": config.SLA_TOLERANCE,
		"late_rate": label_info["late_rate"],
		"n_late": label_info["n_late"],
		"n_total": label_info["n_total"],
		"feature_cols": config.NUMERIC_FEATURES
		+ list(config.ORDINAL_FEATURES.keys())
		+ config.CATEGORICAL_FEATURES,
		"numeric_features": config.NUMERIC_FEATURES,
		"ordinal_features": list(config.ORDINAL_FEATURES.keys()),
		"categorical_features": config.CATEGORICAL_FEATURES,
		"primary_model": config.PRIMARY_MODEL,
		"best_params": best_params,
		"cv_score": float(cv_score),
		"selection_metric": config.SELECTION_METRIC,
		"test_metrics_baselines": baselines,
		"test_metrics_main": main_metrics,
		"decision_threshold": threshold,
		"random_seed": config.RANDOM_SEED,
		"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
	}
	config.METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
	config.METADATA_PATH.write_text(json.dumps(meta, indent=2))
	return config.METADATA_PATH


# --------------------------------------------------------------------------- #
# entrypoint
# --------------------------------------------------------------------------- #
def run():
	clean_path = config.CLEAN_PATH
	if not clean_path.exists():
		raise FileNotFoundError("Run src.clean first: " + str(clean_path))
	df = pd.read_parquet(clean_path)
	X, y, info = build_feature_frame(df)
	label_info = info["label"]
	print(f"[train] rows={len(y)} late_rate={label_info['late_rate']:.3f}")

	X_train, X_test, y_train, y_test = split(X, y)
	print(f"[train] train={len(X_train)} test={len(X_test)}")

	baselines = _fit_baselines(X_train, y_train, X_test, y_test)
	for name, m in baselines.items():
		print(f"[train][baseline:{name}] {m}")

	search = _fit_main(X_train, y_train)
	best = search.best_estimator_
	proba = best.predict_proba(X_test)[:, 1]
	pred = (proba >= 0.5).astype(int)
	main_metrics = _binary_metrics(y_test, pred, proba)
	print(f"[train][main:{config.PRIMARY_MODEL}] {main_metrics}")
	print(f"[train] best_params={search.best_params_}")
	print(f"[train] cv_score({config.SELECTION_METRIC})={search.best_score_:.4f}")

	config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(best, config.MODEL_PATH)
	print(f"[train] saved {config.MODEL_PATH}")

	_write_metadata(label_info, baselines, main_metrics,
				 search.best_params_, search.best_score_)
	print(f"[train] metadata -> {config.METADATA_PATH}")
	return best, main_metrics, baselines


if __name__ == "__main__":
	run()
