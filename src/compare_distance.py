"""Three-way distance-method comparison.

Trains and evaluates the model with DISTANCE_MODE set to each of
{"flat", "manhattan", "hybrid"} (keeping CIRCUITY_FACTOR fixed) and
writes a side-by-side comparison to reports/distance_method_comparison.md.

This is the experimental answer to "which distance formula is best for
food-delivery ETA prediction in a city?"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
	average_precision_score,
	f1_score,
	precision_score,
	recall_score,
	roc_auc_score,
)

from src import config
from src.features import build_feature_frame


def _fit_and_score(distance_mode: str, random_seed: int = config.RANDOM_SEED) -> dict:
	"""Re-run training + evaluation with the given DISTANCE_MODE and
	return a metrics dict. Does NOT persist anything to disk.
	"""
	import shutil
	import tempfile
	from sklearn.model_selection import train_test_split

	from src.pipeline import build_estimator

	# temporarily override the config in-process
	original_mode = config.DISTANCE_MODE
	config.DISTANCE_MODE = distance_mode

	# also redirect artefact paths into a temp dir so we don't clobber
	# the real model.joblib during the comparison
	tmpdir = Path(tempfile.mkdtemp(prefix=f"distcmp_{distance_mode}_"))
	real_model = config.MODEL_PATH
	real_meta = config.METADATA_PATH
	config.MODEL_PATH = tmpdir / "model.joblib"
	config.METADATA_PATH = tmpdir / "metadata.json"

	try:
		clean = pd.read_parquet(config.CLEAN_PATH)
		X, y, info = build_feature_frame(clean)
		X_train, X_test, y_train, y_test = train_test_split(
			X, y, test_size=config.TEST_SIZE, stratify=y, random_state=random_seed,
		)
		est = build_estimator(config.PRIMARY_MODEL)
		est.fit(X_train, y_train)
		proba = est.predict_proba(X_test)[:, 1]
		pred = (proba >= 0.5).astype(int)
		return {
			"distance_mode": distance_mode,
			"late_rate": float(y.mean()),
			"mean_distance_km": float(X["distance_km"].mean()),
			"median_distance_km": float(X["distance_km"].median()),
			"test_metrics_default": {
				"accuracy": float((pred == y_test).mean()),
				"precision_late": float(precision_score(y_test, pred, pos_label=1, zero_division=0)),
				"recall_late": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
				"f1_late": float(f1_score(y_test, pred, pos_label=1, zero_division=0)),
				"roc_auc": float(roc_auc_score(y_test, proba)),
				"pr_auc": float(average_precision_score(y_test, proba)),
			},
		}
	finally:
		config.DISTANCE_MODE = original_mode
		config.MODEL_PATH = real_model
		config.METADATA_PATH = real_meta
		shutil.rmtree(tmpdir, ignore_errors=True)


def run(modes: list[str] | None = None) -> Path:
	modes = modes or ["flat", "manhattan", "hybrid"]
	print(f"[distcmp] running modes: {modes}")
	results = []
	for m in modes:
		print(f"[distcmp] mode={m} ...", flush=True)
		r = _fit_and_score(m)
		print(f" ROC-AUC={r['test_metrics_default']['roc_auc']:.4f} "
			 f"F1={r['test_metrics_default']['f1_late']:.4f} "
			 f"late_rate={r['late_rate']:.3f}")
		results.append(r)

	# write comparison
	out = config.ROOT / "reports" / "distance_method_comparison.md"
	out.parent.mkdir(parents=True, exist_ok=True)

	# build markdown table
	def row(name, key, fmt="{:.4f}"):
		return "| " + name + " | " + " | ".join(
			fmt.format(r["test_metrics_default"][key]) for r in results
		) + " |"

	header = ("| metric | " + " | ".join(f"`{r['distance_mode']}`" for r in results) + " |\n"
			"|---|" + "|".join(["---"] * len(results)) + "|")

	dist_rows = [
		"| late rate (test) | " + " | ".join(f"{r['late_rate']:.3f}" for r in results) + " |",
		"| mean distance (km) | " + " | ".join(f"{r['mean_distance_km']:.3f}" for r in results) + " |",
		"| median distance (km) | " + " | ".join(f"{r['median_distance_km']:.3f}" for r in results) + " |",
	]

	md_lines = [
		"# Distance method comparison",
		"",
		f"Three distance formulas (DISTANCE_MODE) tested with the same "
		f"pipeline, random seed ({config.RANDOM_SEED}), and circuity factor "
		f"({config.CIRCUITY_FACTOR}). Results are test-set metrics from a "
		f"single 80/20 stratified split (no threshold tuning, threshold = 0.5).",
		"",
		"## Distance distribution",
		"",
		header,
		*dist_rows,
		"",
		"## Classification metrics (threshold = 0.5)",
		"",
		header,
		row("accuracy", "accuracy"),
		row("precision (late)", "precision_late"),
		row("recall (late)", "recall_late"),
		row("F1 (late)", "f1_late"),
		row("ROC-AUC", "roc_auc"),
		row("PR-AUC", "pr_auc"),
		"",
		"## Reading the table",
		"",
		"- `flat`: equirectangular / straight-line distance, multiplied by circuity.",
		"- `manhattan`: axis-aligned distance (`|dlat| + |dlon·cos(lat)|`), multiplied by circuity.",
		"- `hybrid`: average of flat and manhattan, multiplied by circuity. Literature default for road-network approximation.",
		"",
		"If the three modes give metrics within ~0.005 ROC-AUC of each other, "
		"the choice is mostly aesthetic -- pick `hybrid` as the principled "
		"middle ground. If one is meaningfully better, that's the one to keep.",
		"",
		"## Raw results (JSON)",
		"",
		"```json",
		json.dumps(results, indent=2),
		"```",
		"",
	]
	out.write_text("\n".join(md_lines))
	print(f"[distcmp] wrote {out}")
	return out


if __name__ == "__main__":
	run()
