"""Phase 4 -- Exploratory data analysis.

Reads the cleaned parquet (with the engineered features) and produces the
nine figures required by the implementation plan, plus a short
`eda_notes.md` capturing 3-5 plain-English observations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.features import add_distance, add_time_features, build_feature_frame, make_label

sns.set_theme(style="whitegrid", context="talk")
FIGS = config.FIGURES_DIR
FIGS.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _save(fig: plt.Figure, name: str) -> Path:
	out = FIGS / name
	fig.savefig(out, dpi=120, bbox_inches="tight")
	plt.close(fig)
	return out


def _late_rate_bar(df: pd.DataFrame, by: str, title: str) -> Path:
	grp = df.groupby(by, dropna=False)["is_late"].mean().sort_values()
	fig, ax = plt.subplots(figsize=(8, 4.5))
	ax.barh(grp.index.astype(str), grp.values, color="#4C72B0")
	ax.set_xlim(0, 1)
	ax.set_xlabel("late rate")
	ax.set_title(title)
	for i, v in enumerate(grp.values):
		ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=10)
	return _save(fig, f"late_by_{by}.png")


def _load_clean() -> pd.DataFrame:
	if not config.CLEAN_PATH.exists():
		raise FileNotFoundError("Run src.clean first to produce " + str(config.CLEAN_PATH))
	return pd.read_parquet(config.CLEAN_PATH)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def fig_class_balance(y: pd.Series) -> Path:
	counts = y.value_counts().sort_index()
	fig, ax = plt.subplots(figsize=(6, 4.5))
	bars = ax.bar(["on time (0)", "late (1)"], counts.values, color=["#55A868", "#C44E52"])
	for b, v in zip(bars, counts.values):
		ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n{v / counts.sum():.1%}",
				ha="center", va="bottom", fontsize=11)
	ax.set_ylabel("orders")
	ax.set_title("Class balance (is_late)")
	return _save(fig, "class_balance.png")


def fig_time_taken_distribution(df: pd.DataFrame, y: pd.Series) -> Path:
	fig, ax = plt.subplots(figsize=(9, 5))
	ax.hist(df.loc[y == 0, "time_taken"], bins=40, alpha=0.7, label="on time", color="#55A868")
	ax.hist(df.loc[y == 1, "time_taken"], bins=40, alpha=0.7, label="late", color="#C44E52")
	if config.LABEL_STRATEGY == "sla":
		# SLA threshold is per-row; show the median for context.
		med_sla = (config.SLA_BASE_MIN
				 + config.SLA_PER_KM_MIN * df["distance_km"]).median()
		cap = med_sla * (1 + config.SLA_TOLERANCE)
		ax.axvline(cap, color="black", linestyle="--",
				 label=f"median SLA cap ({cap:.0f} min)")
	elif config.LABEL_STRATEGY == "fixed":
		ax.axvline(config.FIXED_THRESHOLD_MIN, color="black", linestyle="--",
				 label=f"fixed threshold ({config.FIXED_THRESHOLD_MIN} min)")
	ax.set_xlabel("delivery time (min)")
	ax.set_ylabel("orders")
	ax.set_title("Delivery time distribution by class")
	ax.legend()
	return _save(fig, "time_taken_distribution.png")


def fig_correlation_heatmap(X: pd.DataFrame) -> Path:
	num = X[config.NUMERIC_FEATURES].copy()
	fig, ax = plt.subplots(figsize=(8, 6.5))
	corr = num.corr(numeric_only=True)
	sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
	ax.set_title("Numeric feature correlations")
	return _save(fig, "correlation_heatmap.png")


def fig_distance_vs_late(X: pd.DataFrame, y: pd.Series) -> Path:
	df = X[["distance_km"]].copy()
	df["is_late"] = y.values
	df["distance_bin"] = pd.qcut(df["distance_km"], q=10, duplicates="drop")
	grp = df.groupby("distance_bin", observed=True)["is_late"].mean()
	fig, ax = plt.subplots(figsize=(10, 4.5))
	ax.plot(range(len(grp)), grp.values, marker="o", color="#4C72B0")
	ax.set_xticks(range(len(grp)))
	ax.set_xticklabels([f"{iv.left:.1f}-{iv.right:.1f}" for iv in grp.index],
					 rotation=45, ha="right")
	ax.set_ylabel("late rate")
	ax.set_xlabel("distance_km (decile bins)")
	ax.set_title("Late rate by distance decile")
	ax.set_ylim(0, 1)
	return _save(fig, "distance_km_vs_late.png")


# --------------------------------------------------------------------------- #
# entrypoint
# --------------------------------------------------------------------------- #
def run(clean_df: pd.DataFrame | None = None) -> list[Path]:
	if clean_df is None:
		clean_df = _load_clean()
	df, _ = add_distance(clean_df)
	df, _ = add_time_features(df)
	y, _ = make_label(df)
	df["is_late"] = y.values
	X, _, _ = build_feature_frame(clean_df)

	paths: list[Path] = [
		fig_class_balance(y),
		fig_time_taken_distribution(df, y),
		_late_rate_bar(df, "traffic", "Late rate by traffic density"),
		_late_rate_bar(df, "weather", "Late rate by weather"),
		_late_rate_bar(df, "is_rush_hour", "Late rate by rush hour"),
		_late_rate_bar(df, "city", "Late rate by city"),
		_late_rate_bar(df, "festival", "Late rate by festival"),
		fig_distance_vs_late(X, y),
		fig_correlation_heatmap(X),
	]
	notes = _write_notes(df, X, y)
	print(f"[eda] wrote {len(paths)} figures to {FIGS}")
	print(f"[eda] notes -> {notes}")
	return paths


def _write_notes(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> Path:
	overall = float(y.mean())
	by_traffic = df.groupby("traffic", dropna=False)["is_late"].mean().sort_values(ascending=False)
	by_weather = df.groupby("weather", dropna=False)["is_late"].mean().sort_values(ascending=False)
	by_rush = df.groupby("is_rush_hour", dropna=False)["is_late"].mean()
	by_festival = df.groupby("festival", dropna=False)["is_late"].mean()
	med_dist = float(df["distance_km"].median())

	bullets = [
		f"Overall late rate is {overall:.1%} on n={len(y):,} orders.",
		("Traffic is the dominant signal: late rate ranges from "
		 f"{by_traffic.iloc[-1]:.0%} ({by_traffic.index[-1]}) to "
		 f"{by_traffic.iloc[0]:.0%} ({by_traffic.index[0]})."),
		("Weather effects: "
		 + ", ".join(f"{k}={v:.0%}" for k, v in by_weather.items()) + "."),
		("Rush-hour vs not: "
		 f"{by_rush.get(True, float('nan')):.0%} vs {by_rush.get(False, float('nan')):.0%}."),
		("Festival vs not: "
		 f"{by_festival.get('Yes', float('nan')):.0%} vs "
		 f"{by_festival.get('No', float('nan')):.0%}."),
		(f"Median distance is {med_dist:.1f} km; see distance_km_vs_late.png for the "
		 f"non-linear relationship with late rate."),
	]
	out = config.ROOT / "reports" / "eda_notes.md"
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text("# EDA notes\n\n" + "\n".join(f"- {b}" for b in bullets) + "\n")
	return out


if __name__ == "__main__":
	sys.exit(run())
