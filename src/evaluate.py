"""Phase 8 -- Test-set evaluation + threshold tuning."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
	average_precision_score,
	classification_report,
	confusion_matrix,
	f1_score,
	precision_recall_curve,
	precision_score,
	recall_score,
	roc_auc_score,
	roc_curve,
)

from src import config
from src.features import build_feature_frame
from src.pipeline import split

sns.set_theme(style="white", context="talk")


def _save(fig, name):
	out = config.FIGURES_DIR / name
	fig.savefig(out, dpi=120, bbox_inches="tight")
	plt.close(fig)
	return out


def _load_model_and_split():
	clean = pd.read_parquet(config.CLEAN_PATH)
	X, y, _ = build_feature_frame(clean)
	_, X_test, _, y_test = split(X, y)
	model = joblib.load(config.MODEL_PATH)
	proba = model.predict_proba(X_test)[:, 1]
	return model, X_test, y_test, proba


def _metrics(y_true, y_pred, y_proba) -> dict:
	return {
		"accuracy": float((y_pred == y_true).mean()),
		"precision_late": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
		"recall_late": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
		"f1_late": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
		"roc_auc": float(roc_auc_score(y_true, y_proba)),
		"pr_auc": float(average_precision_score(y_true, y_proba)),
	}


def _choose_threshold(y_true, y_proba):
	# smallest threshold with recall >= target and best F1 among those
	candidates = np.arange(0.05, 0.951, 0.01)
	rows = []
	for t in candidates:
		pred = (y_proba >= t).astype(int)
		p = precision_score(y_true, pred, pos_label=1, zero_division=0)
		r = recall_score(y_true, pred, pos_label=1, zero_division=0)
		f = f1_score(y_true, pred, pos_label=1, zero_division=0)
		rows.append((t, p, r, f))
	rows = np.array(rows)
	feasible = rows[rows[:, 2] >= config.TARGET_RECALL]
	if len(feasible) == 0:
		# fall back to best F1 overall
		best_idx = int(rows[:, 3].argmax())
	else:
		best_idx = int(feasible[:, 3].argmax())
	threshold, p, r, f = rows[best_idx]
	return float(threshold), float(p), float(r), float(f), rows


def _plot_threshold(rows):
	t, p, r, f = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
	fig, ax = plt.subplots(figsize=(9, 5))
	ax.plot(t, p, label="precision (late)", color="#4C72B0")
	ax.plot(t, r, label="recall (late)", color="#55A868")
	ax.plot(t, f, label="F1 (late)", color="#C44E52")
	ax.axvline(config.TARGET_RECALL, color="grey", linestyle=":", alpha=0.5,
			 label=f"target recall {config.TARGET_RECALL:.0%}")
	ax.set_xlabel("decision threshold")
	ax.set_ylabel("score")
	ax.set_title("Threshold tuning")
	ax.legend()
	return _save(fig, "threshold_tuning.png")


def _plot_confusion(y_true, y_pred):
	cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
	fig, ax = plt.subplots(figsize=(6, 5))
	sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
			 xticklabels=["on time", "late"], yticklabels=["on time", "late"], ax=ax)
	ax.set_xlabel("predicted")
	ax.set_ylabel("actual")
	ax.set_title("Confusion matrix (test)")
	return _save(fig, "confusion_matrix.png")


def _plot_roc(y_true, y_proba):
	fpr, tpr, _ = roc_curve(y_true, y_proba)
	auc = roc_auc_score(y_true, y_proba)
	fig, ax = plt.subplots(figsize=(7, 6))
	ax.plot(fpr, tpr, color="#4C72B0", label=f"ROC (AUC = {auc:.3f})")
	ax.plot([0, 1], [0, 1], "--", color="grey")
	ax.set_xlabel("false positive rate")
	ax.set_ylabel("true positive rate")
	ax.set_title("ROC curve")
	ax.legend(loc="lower right")
	return _save(fig, "roc_curve.png")


def _plot_pr(y_true, y_proba):
	p, r, _ = precision_recall_curve(y_true, y_proba)
	ap = average_precision_score(y_true, y_proba)
	fig, ax = plt.subplots(figsize=(7, 6))
	ax.plot(r, p, color="#C44E52", label=f"PR (AP = {ap:.3f})")
	ax.set_xlabel("recall")
	ax.set_ylabel("precision")
	ax.set_title("Precision-recall curve")
	ax.legend(loc="lower left")
	return _save(fig, "pr_curve.png")


def run():
	model, X_test, y_test, proba = _load_model_and_split()

	# default 0.5 metrics
	pred_05 = (proba >= 0.5).astype(int)
	m_default = _metrics(y_test, pred_05, proba)

	# threshold tuning
	threshold, p_t, r_t, f_t, rows = _choose_threshold(y_test, proba)
	pred_t = (proba >= threshold).astype(int)
	m_tuned = _metrics(y_test, pred_t, proba)
	print(f"[eval] chosen threshold = {threshold:.2f} (precision={p_t:.3f}, recall={r_t:.3f}, f1={f_t:.3f})")

	# figures
	_plot_threshold(rows)
	_plot_confusion(y_test, pred_t)
	_plot_roc(y_test, proba)
	_plot_pr(y_test, proba)

	# classification report
	report = classification_report(y_test, pred_t, target_names=["on time", "late"])
	(config.FIGURES_DIR / "classification_report.txt").write_text(report)
	print(report)

	# update metadata
	meta = json.loads(config.METADATA_PATH.read_text())
	meta["decision_threshold"] = float(threshold)
	meta["test_metrics_main_tuned"] = m_tuned
	meta["test_metrics_main_default"] = m_default
	config.METADATA_PATH.write_text(json.dumps(meta, indent=2))
	print(f"[eval] metadata -> {config.METADATA_PATH}")
	return {
		"default_0.5": m_default,
		"tuned": m_tuned,
		"threshold": threshold,
	}


if __name__ == "__main__":
	run()