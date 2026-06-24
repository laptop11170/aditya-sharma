"""Phase 10 -- Calibration + bootstrap CIs."""
from __future__ import annotations

import json
import sys
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

from src import config
from src.features import build_feature_frame
from src.pipeline import split

warnings.filterwarnings("ignore")


def _load():
	clean = pd.read_parquet(config.CLEAN_PATH)
	X, y, _ = build_feature_frame(clean)
	X_train, X_test, y_train, y_test = split(X, y)
	model = joblib.load(config.MODEL_PATH)
	proba = model.predict_proba(X_test)[:, 1]
	return model, X_train, X_test, y_train, y_test, proba


def _plot_curve(y_test, proba, proba_cal, n_bins):
	fig, ax = plt.subplots(figsize=(7, 6))
	for label, p, ls in [
		("model", proba, "-"),
		("calibrated", proba_cal, "--"),
	]:
		fop, mpv = calibration_curve(y_test, p, n_bins=n_bins, strategy="quantile")
		brier = brier_score_loss(y_test, p)
		ax.plot(mpv, fop, ls, marker="o",
				label=f"{label} (Brier = {brier:.4f})")
	ax.plot([0, 1], [0, 1], ":", color="grey", label="perfect")
	ax.set_xlabel("mean predicted probability")
	ax.set_ylabel("fraction of positives")
	ax.set_title("Reliability curve")
	ax.legend(loc="upper left")
	out = config.FIGURES_DIR / "calibration_curve.png"
	fig.savefig(out, dpi=120, bbox_inches="tight")
	plt.close(fig)
	return out


def _bootstrap_ci(y_test, proba, n_boot, seed):
	rng = np.random.default_rng(seed)
	aucs, f1s = [], []
	y_arr = np.asarray(y_test)
	p_arr = np.asarray(proba)
	for _ in range(n_boot):
		idx = rng.integers(0, len(y_arr), len(y_arr))
		y_b = y_arr[idx]
		# need at least two classes for AUC
		if y_b.min() == y_b.max():
			continue
		p_b = p_arr[idx]
		pred_b = (p_b >= 0.5).astype(int)
		aucs.append(roc_auc_score(y_b, p_b))
		f1s.append(f1_score(y_b, pred_b, pos_label=1, zero_division=0))
	def _ci(arr):
		if not arr:
			return (float("nan"), float("nan"))
		lo, hi = np.quantile(arr, [0.025, 0.975])
		return (float(lo), float(hi))
	return {
		"roc_auc": {"point": float(roc_auc_score(y_test, proba)),
				 "ci95": _ci(aucs)},
		"f1": {"point": float(f1_score(y_test, (proba >= 0.5).astype(int),
									 pos_label=1, zero_division=0)),
			 "ci95": _ci(f1s)},
	}


def run():
	model, X_train, X_test, y_train, y_test, proba = _load()

	# original Brier
	brier_orig = float(brier_score_loss(y_test, proba))
	print(f"[cal] Brier (original) = {brier_orig:.4f}")

	# refit a calibrated version (Platt for safety on smaller n, isotonic if huge)
	method = "isotonic" if len(y_train) > 5000 else "sigmoid"
	cal = CalibratedClassifierCV(model, method=method, cv=5)
	cal.fit(X_train, y_train)
	proba_cal = cal.predict_proba(X_test)[:, 1]
	brier_cal = float(brier_score_loss(y_test, proba_cal))
	print(f"[cal] Brier (calibrated, {method}) = {brier_cal:.4f}")

	# pick whichever is better
	if brier_cal < brier_orig:
		print("[cal] keeping calibrated model")
		chosen = "calibrated"
		chosen_proba = proba_cal
		chosen_brier = brier_cal
		joblib.dump(cal, config.MODEL_PATH)
	else:
		print("[cal] keeping original model (already well-calibrated)")
		chosen = "original"
		chosen_proba = proba
		chosen_brier = brier_orig

	_plot_curve(y_test, proba, proba_cal, config.N_BINS_CALIBRATION)
	ci = _bootstrap_ci(y_test, chosen_proba, config.N_BOOTSTRAP, config.RANDOM_SEED)

	# metadata
	meta = json.loads(config.METADATA_PATH.read_text())
	meta["calibration"] = {
		"method": method,
		"chosen": chosen,
		"brier_original": brier_orig,
		"brier_calibrated": brier_cal,
		"brier_final": chosen_brier,
	}
	meta["bootstrap_ci"] = ci
	config.METADATA_PATH.write_text(json.dumps(meta, indent=2))
	print(f"[cal] bootstrap CI ROC-AUC: {ci['roc_auc']['point']:.3f} {ci['roc_auc']['ci95']}")
	print(f"[cal] bootstrap CI F1: {ci['f1']['point']:.3f} {ci['f1']['ci95']}")
	return {"brier": chosen_brier, "chosen": chosen, "ci": ci}


if __name__ == "__main__":
	run()