"""Phase 9 -- Feature importance, PDP, optional SHAP."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import (
	PartialDependenceDisplay,
	partial_dependence,
	permutation_importance,
)

from src import config
from src.features import build_feature_frame
from src.pipeline import split

sns.set_theme(style="white", context="talk")
warnings.filterwarnings("ignore", category=UserWarning)


def _save(fig, name):
	out = config.FIGURES_DIR / name
	fig.savefig(out, dpi=120, bbox_inches="tight")
	plt.close(fig)
	return out


def _load():
	clean = pd.read_parquet(config.CLEAN_PATH)
	X, y, _ = build_feature_frame(clean)
	_, X_test, _, y_test = split(X, y)
	model = joblib.load(config.MODEL_PATH)
	return model, X, X_test, y_test


def _aggregate_ohe_importances(model, X_test, y_test, random_state):
	"""Run permutation importance on the preprocessor only (so we get one
	importance per transformed column), then aggregate OHE columns back
	to their source feature.

	Using ``model.predict_proba`` as the scorer (manual) avoids the
	scoring-metric mismatch where scikit-learn runs the *full* pipeline
	and returns one score per original column.
	"""
	prep = model.named_steps["prep"]
	clf = model.named_steps["clf"]
	feature_names = list(prep.get_feature_names_out())
	X_trans = prep.transform(X_test)
	y_arr = np.asarray(y_test)

	# refit a tiny pipeline that operates on the already-transformed array.
	from sklearn.pipeline import Pipeline as SKPipeline
	from sklearn.base import clone
	pipe = SKPipeline([("clf", clone(clf))])
	pipe.fit(X_trans, y_arr)

	imp = permutation_importance(
		pipe, X_trans, y_arr,
		n_repeats=config.N_PERMUTATION_REPEATS,
		scoring="roc_auc",
		random_state=random_state,
		n_jobs=-1,
	)
	importances = pd.Series(imp.importances_mean, index=feature_names)
	agg = {}
	for name, val in importances.items():
		# ColumnTransformer names: "num__<col>", "ord__<col>", "cat__<col>_<value>"
		prefix, _, rest = name.partition("__")
		if prefix in ("num", "ord"):
			key = rest
		elif prefix == "cat":
			# split on first underscore: e.g. "weather_Sunny" -> "weather"
			key = rest.split("_", 1)[0]
		else:
			key = name
		agg[key] = agg.get(key, 0.0) + float(val)
	agg = pd.Series(agg).sort_values(ascending=True)
	return agg


def _plot_importance(agg):
	fig, ax = plt.subplots(figsize=(8.5, 6))
	top = agg.tail(15)
	ax.barh(top.index, top.values, color="#4C72B0")
	ax.set_xlabel("permutation importance (mean drop in F1)")
	ax.set_title("Feature importance (permutation, aggregated)")
	return _save(fig, "feature_importance.png")


def _plot_pdps(model, X):
	# PDP requires float dtypes -- cast numeric features to float64
	Xf = X.copy()
	for col in config.NUMERIC_FEATURES:
		Xf[col] = Xf[col].astype("float64")
	numeric = ["distance_km", "delivery_person_ratings", "order_hour"]
	fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
	try:
		PartialDependenceDisplay.from_estimator(
			model, Xf, features=numeric,
			grid_resolution=20, ax=axes,
		)
	except Exception:
		for ax, feat in zip(axes, numeric):
			pd_out = partial_dependence(model, Xf, [feat], grid_resolution=20)
			grid = pd_out["grid_values"][0]
			avg = pd_out["average"][0]
			ax.plot(grid, avg)
			ax.set_xlabel(feat)
			ax.set_ylabel("P(late)")
			ax.set_title(f"PDP: {feat}")
	fig.suptitle("Partial dependence (top numeric features)")
	fig.tight_layout()
	_save(fig, "pdp_top3.png")


def _try_shap(model, X):
	try:
		import shap
	except ImportError:
		return None
	prep = model.named_steps["prep"]
	clf = model.named_steps["clf"]
	sample = X.sample(min(1000, len(X)), random_state=config.RANDOM_SEED)
	X_trans = prep.transform(sample)
	feature_names = prep.get_feature_names_out()
	X_trans = pd.DataFrame(X_trans, columns=feature_names)
	explainer = shap.TreeExplainer(clf)
	sv = explainer.shap_values(X_trans)
	# binary: pick positive class if 3D
	if isinstance(sv, list):
		sv = sv[1]
	fig = plt.figure(figsize=(8.5, 6))
	shap.summary_plot(sv, X_trans, show=False, plot_type="bar")
	plt.title("SHAP summary (mean |value|)")
	return _save(plt.gcf(), "shap_summary.png")


def _write_factors_md(agg):
	lines = ["# Top factors (draft for findings.md)\n"]
	lines.append("Permutation importance on the test set, aggregated back to original features:")
	lines.append("")
	for name, val in agg.sort_values(ascending=False).head(10).items():
		direction = "more likely to be late" if val > 0 else "less likely to be late"
		lines.append(f"- **{name}** -- drop in F1 = {val:.4f} ({direction})")
	(config.ROOT / "reports" / "findings_factors.md").write_text("\n".join(lines) + "\n")


def run():
	model, X, X_test, y_test = _load()
	agg = _aggregate_ohe_importances(model, X_test, y_test, config.RANDOM_SEED)
	_plot_importance(agg)
	_plot_pdps(model, X)
	shap_path = _try_shap(model, X)
	_write_factors_md(agg)
	print(f"[explain] importance figure saved")
	print(f"[explain] PDP saved")
	if shap_path:
		print(f"[explain] SHAP saved -> {shap_path}")
	else:
		print("[explain] SHAP skipped")
	return {"importance": agg.to_dict()}


if __name__ == "__main__":
	run()