"""Phase 11 -- Plain-language findings report."""
from __future__ import annotations

import json
from pathlib import Path

from src import config


def _md_table(rows, headers):
	out = ["| " + " | ".join(headers) + " |",
		"|" + "|".join(["---"] * len(headers)) + "|"]
	for r in rows:
		out.append("| " + " | ".join(str(x) for x in r) + " |")
	return "\n".join(out)


def write_findings(metadata_path: Path | None = None) -> Path:
	metadata_path = metadata_path or config.METADATA_PATH
	meta = json.loads(metadata_path.read_text())

	label = meta["label_strategy"]
	if label == "sla":
		label_desc = (
			f"SLA strategy: `time_taken > ({meta['sla_base_min']} + "
			f"{meta['sla_per_km_min']} * distance_km) * (1 + {meta['sla_tolerance']})`."
		)
	else:
		label_desc = f"Label strategy: `{label}`."

	main = meta["test_metrics_main_tuned"] if "test_metrics_main_tuned" in meta else meta["test_metrics_main"]
	default = meta.get("test_metrics_main_default", main)
	thr = meta.get("decision_threshold", 0.5)
	cal = meta.get("calibration", {})
	ci = meta.get("bootstrap_ci", {})

	baselines = meta.get("test_metrics_baselines", {})

	main_rows = [
		("accuracy", f"{main['accuracy']:.3f}", f"{default['accuracy']:.3f}"),
		("precision (late)", f"{main['precision_late']:.3f}", f"{default['precision_late']:.3f}"),
		("recall (late)", f"{main['recall_late']:.3f}", f"{default['recall_late']:.3f}"),
		("F1 (late)", f"{main['f1_late']:.3f}", f"{default['f1_late']:.3f}"),
		("ROC-AUC", f"{main['roc_auc']:.3f}", f"{default['roc_auc']:.3f}"),
		("PR-AUC", f"{main['pr_auc']:.3f}", f"{default['pr_auc']:.3f}"),
	]
	base_rows = []
	for name, m in baselines.items():
		base_rows.append((name, f"{m['f1_late']:.3f}", f"{m['roc_auc']:.3f}"))

	# try to read findings_factors.md if it exists
	factors_path = config.ROOT / "reports" / "findings_factors.md"
	factors_text = ""
	if factors_path.exists():
		factors_text = factors_path.read_text()

	text = f"""# Will It Be Late? -- Findings

## What we built

A binary classifier that predicts whether a food-delivery order will be
late, trained on {meta['n_total']:,} cleaned historical orders. We also
built a small UI to score new orders, plus reliability plots and
per-feature explanations so the prediction is auditable.

## What "late" means here

{label_desc} The base / per-km / tolerance parameters are in
`src/config.py`. On this dataset the late rate is **{meta['late_rate']:.1%}**
({meta['n_late']:,} late orders out of {meta['n_total']:,}).

## How well it works

Test-set metrics (20% held-out, stratified). "Tuned" uses the
threshold chosen by Phase 8 to maximise F1 subject to a recall floor of
80%; "default" uses 0.5.

{_md_table(main_rows, ["metric", "tuned (thr={:.2f})".format(thr), "default (0.5)"])}

Baselines on the same split:

{_md_table([["model", "F1 (late)", "ROC-AUC"]] + base_rows, ["model", "F1 (late)", "ROC-AUC"])}

The confusion matrix and curves are in `reports/figures/`:

- `confusion_matrix.png`
- `roc_curve.png`, `pr_curve.png`
- `threshold_tuning.png`
- `calibration_curve.png`

## Which factors matter most

The most predictive signals (permutation importance on the test set):

{factors_text}

![feature importance](figures/feature_importance.png)

## How much to trust it

- Brier score (lower = better-calibrated probabilities): **{cal.get('brier_final', float('nan')):.4f}** (original {cal.get('brier_original', float('nan')):.4f}, calibrated {cal.get('brier_calibrated', float('nan')):.4f}).
- Bootstrap 95% CI on ROC-AUC: **{ci.get('roc_auc', {}).get('point', float('nan')):.3f}** {ci.get('roc_auc', {}).get('ci95', (float('nan'), float('nan')))}
- Bootstrap 95% CI on F1 (late, threshold {thr:.2f}): **{ci.get('f1', {}).get('point', float('nan')):.3f}** {ci.get('f1', {}).get('ci95', (float('nan'), float('nan')))}
- Reliability curve: `reports/figures/calibration_curve.png`.

### Limitations

- One dataset, one platform, one city mix. Performance may not transfer
 to a different market, fleet size, or weather distribution.
- Many features are noisy proxies: `traffic` is a coarse label;
 `weather` is a coarse label; rider ID is not modelled.
- Time-based split was *not* used (Phase 5 stretch goal). Random
 splits can leak time-of-day effects. Re-evaluate with a time-based
 holdout before trusting this for production.
- The label assumes a uniform SLA; real platforms differentiate.

## What I would do next

1. Add promised-vs-actual delivery time so the model can compare against
 an observed promise instead of a fixed SLA.
2. Use a time-based train/test split and re-measure.
3. Train per-city or per-rider models if the segment size supports it.
4. Pull rider-level history (rolling on-time rate) -- often the strongest
 single feature.
5. Use SHAP force plots in the UI to explain each individual prediction.
"""
	out = config.REPORT_PATH
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(text)
	return out


if __name__ == "__main__":
	write_findings()
