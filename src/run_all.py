"""Phase 14 -- End-to-end orchestrator.

Runs Phases 1-11 in order. Idempotent: re-running overwrites artefacts.
"""
from __future__ import annotations

import sys

import pandas as pd

from src import clean, data_loader, features
from src.calibrate import run as run_calibrate
from src.eda import run as run_eda
from src.evaluate import run as run_evaluate
from src.explain import run as run_explain
from src.report import write_findings
from src.train import run as run_train


def main() -> int:
	print("[1/8] loading raw data...")
	df = data_loader.load_raw()
	print(f" rows: {len(df):,}, cols: {df.shape[1]}")

	print("[2/8] cleaning...")
	clean_df, clean_info = clean.clean(df)
	clean.save_clean(clean_df)
	print(f" {clean_info}")

	print("[3/8] engineering features + label...")
	X, y, feat_info = features.build_feature_frame(clean_df)
	features.save_features(X, y)
	print(f" label: {feat_info['label']}")
	print(f" X.shape = {X.shape}")

	print("[4/8] EDA figures...")
	run_eda(clean_df)

	print("[5/8] training (baselines + tuned main)...")
	run_train()

	print("[6/8] evaluating + threshold tuning...")
	run_evaluate()

	print("[7/8] explaining + calibrating...")
	run_explain()
	run_calibrate()

	print("[8/8] writing findings report...")
	path = write_findings()
	print(f" report -> {path}")

	print("Done.")
	return 0


if __name__ == "__main__":
	sys.exit(main())
