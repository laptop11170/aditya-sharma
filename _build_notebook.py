"""Generate notebooks/01_exploration.ipynb programmatically.

Run from repo root: ``python _build_notebook.py``.

The notebook walks through Phases 0-5:
 0. Setup + dataset acquisition
 1. Data ingestion (src/data_loader.py)
 2. Cleaning (src/clean.py)
 3. Feature engineering (src/features.py)
 4. EDA (src/eda.py)
 5. Preprocessing pipeline (src/pipeline.py)

ML phases (6+) are intentionally omitted per user instruction.

Code cells are passed as a flat sequence of physical lines; an ``indent=N``
prefix on each line marks how many 4-space indent levels to apply. This
decouples the build script's own indentation from the cell source.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "01_exploration.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
	"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
	"language_info": {"name": "python", "version": sys.version.split()[0],
			 "mimetype": "text/x-python", "file_extension": ".py"},
	"colab": {"provenance": [], "gpu_type": "T4", "collapsed_sections": []},
}


def md(text):
	return nbf.v4.new_markdown_cell(text)


_INDENT_PREFIX = re.compile(r"^(\s*)")


def code(lines):
	"""Build a code cell from a list of physical lines.

	Leading whitespace in each line is **preserved as-is** (we do not
	auto-expand). The caller is responsible for putting correct Python
	indentation in the strings.
	"""
	if isinstance(lines, str):
		lines = lines.splitlines()
	return nbf.v4.new_code_cell("\n".join(lines) + "\n")


cells = []


# ============================================================ #
# Title
# ============================================================ #
cells.append(md(
	"# Will It Be Late? \u2014 Phases 0\u20135 walkthrough\n\n"
	"A self-contained notebook that mirrors the project's pipeline up to (preprocessing). "
	"It is designed to run in **Jupyter** or **Google Colab** and includes every plot inline.\n\n"
	"**What's covered**\n\n"
	"0. Setup + dataset acquisition\n"
	"1. Data ingestion (`src/data_loader.py`)\n"
	"2. Cleaning (`src/clean.py`)\n"
	"3. Feature engineering (`src/features.py`)\n"
	"4. EDA (`src/eda.py`)\n"
	"5. Preprocessing pipeline (`src/pipeline.py`)\n\n"
	"The ML application (training, evaluation, calibration, explainability, serving) "
	"is intentionally **not** included here per user instruction \u2014 it lives in "
	"`src/train.py`, `src/evaluate.py`, etc.\n\n"
	"**How to run**\n\n"
	"- **Local Jupyter:** `jupyter lab notebooks/01_exploration.ipynb`\n"
	"- **Google Colab:** upload this `.ipynb`, then run cells in order."
))


# ============================================================ #
# Phase 0
# ============================================================ #
cells.append(md("## Phase 0 \u2014 Setup & dataset"))

cells.append(code([
	"import os, sys, pathlib, warnings",
	"warnings.filterwarnings('ignore')",
	"",
	"import numpy as np",
	"import pandas as pd",
	"import matplotlib",
	"matplotlib.use('Agg') # non-interactive backend for headless / Colab",
	"import matplotlib.pyplot as plt",
	"import seaborn as sns",
	"sns.set_theme(style='whitegrid', context='notebook')",
	"",
	"print('Python :', sys.version.split()[0])",
	"print('pandas :', pd.__version__)",
	"print('numpy :', np.__version__)",
	"print('seaborn:', sns.__version__)",
]))

cells.append(md(
	"### 0.1 Where are we running?\n\n"
	"We need the raw CSV (`data/raw/deliveries.csv`). "
	"If you are on Colab, upload it or pull from the source dataset. "
	"The cell below auto-detects the right path."
))

cells.append(code([
	"def find_raw_csv():",
	" here = pathlib.Path.cwd()",
	" for p in [here / 'data' / 'raw' / 'deliveries.csv',",
	" here.parent / 'data' / 'raw' / 'deliveries.csv']:",
	" if p.exists():",
	" return p",
	" for p in [pathlib.Path('/content/deliveries.csv'),",
	" pathlib.Path('/content/data/raw/deliveries.csv')]:",
	" if p.exists():",
	" return p",
	" raise FileNotFoundError(",
	" 'Could not find deliveries.csv. Upload it or place it at data/raw/.')",
	"",
	"RAW_CSV = find_raw_csv()",
	"print('Using :', RAW_CSV)",
	"print('Size :', round(RAW_CSV.stat().st_size / 1024, 1), 'KB')",
]))

cells.append(md(
	"### 0.2 Make the `src/` package importable\n\n"
	"If you are running in the repo, this is automatic. "
	"If you are on Colab, you will need to upload the `src/` folder too."
))

cells.append(code([
	"def ensure_src():",
	" if pathlib.Path('src').exists():",
	" sys.path.insert(0, str(pathlib.Path.cwd()))",
	" print('Added cwd to sys.path')",
	" elif pathlib.Path('/content/src').exists():",
	" sys.path.insert(0, '/content')",
	" print('Added /content to sys.path')",
	" else:",
	" print('WARNING: src/ not found. Some cells will fail until you upload it.')",
	"",
	"ensure_src()",
]))


# ============================================================ #
# Phase 1
# ============================================================ #
cells.append(md(
	"## Phase 1 \u2014 Data ingestion\n\n"
	"`src/data_loader.py` standardises PascalCase headers to snake_case "
	"and strips prefix-laden values like `conditions Sunny` \u2192 `Sunny`."
))

cells.append(code([
	"from src import data_loader, config",
	"print('RAW path:', config.RAW_DATA_PATH)",
	"df_raw = data_loader.load_raw()",
	"print('Shape:', df_raw.shape)",
	"display(df_raw.iloc[:2, :8])",
]))

cells.append(md("### 1.1 Inspect the schema and missing values"))

cells.append(code([
	"print('dtypes:')",
	"print(df_raw.dtypes)",
	"print('\\nMissing values per column (top 10):')",
	"miss = df_raw.isna().sum().sort_values(ascending=False).head(10)",
	"print(miss[miss > 0] if (miss > 0).any() else ' (none)')",
]))

cells.append(md(
	"### 1.2 What got stripped?\n\n"
	"Pick a few raw rows and look at the cleaned values side-by-side. "
	"Notice `conditions Sunny` becomes `Sunny`, and `(min) 24` becomes `24`."
))

cells.append(code([
	"for col in ['weather', 'traffic', 'type_of_order', 'time_taken']:",
	" if col in df_raw.columns:",
	" print(f'--- {col} (unique sample) ---')",
	" print(df_raw[col].dropna().unique()[:8])",
	" print()",
]))


# ============================================================ #
# Phase 2
# ============================================================ #
cells.append(md(
	"## Phase 2 \u2014 Cleaning\n\n"
	"`src/clean.py` trims strings, coerces numeric columns, sanity-checks coordinates, "
	"drops bad targets, dedupes, and turns categorical NaN into `\"Unknown\"`."
))

cells.append(code([
	"from src import clean",
	"clean_df, clean_info = clean.clean(df_raw)",
	"print('Cleaning stats:')",
	"for k, v in clean_info.items():",
	" print(f' {k:>30s} = {v:,}')",
	"",
	"print('\\nPost-clean dtypes:')",
	"print(clean_df.dtypes)",
]))

cells.append(md("### 2.1 What survived vs what was dropped"))

cells.append(code([
	"fig, axes = plt.subplots(1, 2, figsize=(11, 4))",
	"",
	"stages = ['raw', 'after bad-target drop', 'after dedupe', 'final (clean)']",
	"counts = [",
	" len(df_raw),",
	" len(df_raw) - clean_info['rows_dropped_bad_target'],",
	" len(df_raw) - clean_info['rows_dropped_bad_target'] - clean_info['rows_dropped_duplicates'],",
	" clean_info['rows_out'],",
	"]",
	"axes[0].bar(stages, counts, color=['#4C72B0', '#55A868', '#C44E52', '#8172B2'])",
	"axes[0].set_title('Row counts through cleaning')",
	"axes[0].set_ylabel('rows')",
	"for i, v in enumerate(counts):",
	" axes[0].text(i, v + 200, f'{v:,}', ha='center', fontsize=9)",
	"axes[0].tick_params(axis='x', rotation=20)",
	"",
	"miss = clean_df.isna().sum().sort_values(ascending=False).head(8)",
	"axes[1].barh(miss.index.astype(str), miss.values, color='#C44E52')",
	"axes[1].set_title('Missing values still in clean df')",
	"axes[1].set_xlabel('NaN count')",
	"axes[1].invert_yaxis()",
	"",
	"plt.tight_layout()",
	"plt.show()",
]))

cells.append(md("### 2.2 The coordinate sanity step"))

cells.append(code([
	"zero_lat = ((df_raw['restaurant_latitude'].abs() < 1) |",
	" (df_raw['delivery_location_latitude'].abs() < 1)).sum()",
	"zero_lon = ((df_raw['restaurant_longitude'].abs() < 1) |",
	" (df_raw['delivery_location_longitude'].abs() < 1)).sum()",
	"print(f'raw rows with |lat|<1: {zero_lat:,}')",
	"print(f'raw rows with |lon|<1: {zero_lon:,}')",
	"print('These were set to NaN, then imputed by the pipeline median.')",
	"print()",
	"print('restaurant_latitude distribution:')",
	"print(df_raw['restaurant_latitude'].describe().round(4))",
]))


# ============================================================ #
# Phase 3
# ============================================================ #
cells.append(md(
	"## Phase 3 \u2014 Feature engineering\n\n"
	"`src/features.py` computes:\n\n"
	"- `distance_km` (hybrid \u00d7 circuity 1.3)\n"
	"- `order_hour`, `day_of_week`, `is_weekend`, `is_rush_hour`\n"
	"- the binary label `is_late` from the SLA formula"
))

cells.append(code([
	"from src.features import build_feature_frame",
	"X, y, info = build_feature_frame(clean_df)",
	"",
	"print('Label info:')",
	"for k, v in info['label'].items():",
	" print(f' {k} = {v}')",
	"",
	"print(f'\\nX shape: {X.shape}')",
	"print(f'y late rate: {y.mean():.3%}')",
	"print('\\nFeature columns:')",
	"for c in X.columns:",
	" print(' ', c)",
]))

cells.append(md("### 3.1 Distance \u2014 flat-earth vs Manhattan vs hybrid"))

cells.append(code([
	"import importlib, src.features as F",
	"importlib.reload(F)",
	"",
	"sample = clean_df.dropna(",
	" subset=['restaurant_latitude', 'restaurant_longitude',",
	" 'delivery_location_latitude', 'delivery_location_longitude']",
	").sample(2000, random_state=42).copy()",
	"",
	"flat = F.flat_earth_km(",
	" sample['restaurant_latitude'], sample['restaurant_longitude'],",
	" sample['delivery_location_latitude'], sample['delivery_location_longitude'])",
	"manhattan = F.manhattan_km(",
	" sample['restaurant_latitude'], sample['restaurant_longitude'],",
	" sample['delivery_location_latitude'], sample['delivery_location_longitude'])",
	"hybrid = F.hybrid_km(",
	" sample['restaurant_latitude'], sample['restaurant_longitude'],",
	" sample['delivery_location_latitude'], sample['delivery_location_longitude'])",
	"",
	"fig, ax = plt.subplots(figsize=(7, 6))",
	"ax.scatter(flat, manhattan, s=8, alpha=0.4, color='#4C72B0', label='samples')",
	"lims = (0, max(flat.max(), manhattan.max()) * 1.05)",
	"ax.plot(lims, lims, '--', color='grey', label='y = x')",
	"ax.plot(lims, [2 * x for x in lims], ':', color='grey', label='y = 2x (grid max)')",
	"ax.set_xlabel('flat-earth km')",
	"ax.set_ylabel('Manhattan km')",
	"ax.set_title('Flat-earth vs Manhattan distance (n=2000)')",
	"ax.legend()",
	"plt.tight_layout()",
	"plt.show()",
	"",
	"print(f' flat-earth mean : {flat.mean():.3f} km')",
	"print(f' Manhattan mean : {manhattan.mean():.3f} km')",
	"print(f' hybrid mean : {hybrid.mean():.3f} km')",
	"print(f' Manhattan / flat ratio: {(manhattan / flat).mean():.3f}x')",
]))

cells.append(md("### 3.2 Distance distribution after circuity \u00d7 1.3"))

cells.append(code([
	"fig, ax = plt.subplots(figsize=(9, 4.5))",
	"d = X['distance_km'].dropna()",
	"ax.hist(d, bins=50, color='#4C72B0', edgecolor='white')",
	"ax.axvline(d.median(), color='black', linestyle='--',",
	" label=f'median {d.median():.1f} km')",
	"ax.set_xlabel('distance_km')",
	"ax.set_ylabel('orders')",
	"ax.set_title('Distribution of road distance (hybrid \u00d7 1.3 circuity)')",
	"ax.legend()",
	"plt.tight_layout()",
	"plt.show()",
]))

cells.append(md("### 3.3 Time-of-day features"))

cells.append(code([
	"fig, axes = plt.subplots(1, 2, figsize=(12, 4))",
	"",
	"hour_counts = X['order_hour'].value_counts().sort_index()",
	"axes[0].bar(hour_counts.index, hour_counts.values, color='#4C72B0')",
	"axes[0].set_title('Orders by hour-of-day')",
	"axes[0].set_xlabel('hour')",
	"axes[0].set_ylabel('orders')",
	"for h in [12, 13, 19, 20, 21]:",
	" axes[0].axvline(h - 0.5, color='red', alpha=0.15, linewidth=8)",
	"axes[0].text(13.5, axes[0].get_ylim()[1] * 0.92, 'rush hours',",
	" color='red', fontsize=9, ha='center')",
	"",
	"dow = X['day_of_week'].value_counts().sort_index()",
	"days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']",
	"axes[1].bar([days[int(d)] for d in dow.index], dow.values, color='#55A868')",
	"axes[1].set_title('Orders by day-of-week')",
	"axes[1].set_ylabel('orders')",
	"",
	"plt.tight_layout()",
	"plt.show()",
]))

cells.append(md("### 3.4 The SLA label definition"))

cells.append(code([
	"expected = (config.SLA_BASE_MIN + config.SLA_PER_KM_MIN * clean_df['distance_km'])",
	"cap = expected * (1 + config.SLA_TOLERANCE)",
	"y_local = (clean_df['time_taken'] > cap).astype(int)",
	"print(f'SLA formula: time_taken > ({config.SLA_BASE_MIN} + '",
	" f'{config.SLA_PER_KM_MIN} * distance_km) * (1 + {config.SLA_TOLERANCE})')",
	"print(f'Late rate: {y_local.mean():.3%} ({y_local.sum():,} of {len(y_local):,})')",
]))

cells.append(md("### 3.5 Leakage guard \u2014 the assertion that catches regressions"))

cells.append(code([
	"leaky = set(X.columns) & config.LEAKAGE_COLS",
	"print('LEAKAGE_COLS =', config.LEAKAGE_COLS)",
	"print('X columns intersected with LEAKY =', leaky if leaky else 'empty (OK)')",
	"assert not leaky, 'Leakage detected!'",
]))


# ============================================================ #
# Phase 4
# ============================================================ #
cells.append(md(
	"## Phase 4 \u2014 EDA\n\n"
	"`src/eda.py` produces 9 figures. We re-run them inline so the notebook is self-contained."
))

cells.append(code([
	"from src.features import add_distance, add_time_features, make_label",
	"df_eda = clean_df.copy()",
	"df_eda, _ = add_distance(df_eda)",
	"df_eda, _ = add_time_features(df_eda)",
	"y_eda, _ = make_label(df_eda)",
	"df_eda['is_late'] = y_eda.values",
	"print('EDA frame ready:', df_eda.shape)",
]))

cells.append(code([
	"fig, ax = plt.subplots(figsize=(6, 4.5))",
	"counts = y_eda.value_counts().sort_index()",
	"bars = ax.bar(['on time (0)', 'late (1)'], counts.values,",
	" color=['#55A868', '#C44E52'])",
	"for b, v in zip(bars, counts.values):",
	" ax.text(b.get_x() + b.get_width() / 2, v,",
	" f'{v:,}\\n{v / counts.sum():.1%}',",
	" ha='center', va='bottom', fontsize=11)",
	"ax.set_ylabel('orders')",
	"ax.set_title('Class balance (is_late)')",
	"plt.show()",
]))

cells.append(code([
	"fig, ax = plt.subplots(figsize=(9, 5))",
	"ax.hist(df_eda.loc[y_eda == 0, 'time_taken'], bins=40, alpha=0.7,",
	" label='on time', color='#55A868')",
	"ax.hist(df_eda.loc[y_eda == 1, 'time_taken'], bins=40, alpha=0.7,",
	" label='late', color='#C44E52')",
	"med_sla = (config.SLA_BASE_MIN + config.SLA_PER_KM_MIN * df_eda['distance_km']).median()",
	"cap = med_sla * (1 + config.SLA_TOLERANCE)",
	"ax.axvline(cap, color='black', linestyle='--',",
	" label=f'median SLA cap ({cap:.0f} min)')",
	"ax.set_xlabel('delivery time (min)')",
	"ax.set_ylabel('orders')",
	"ax.set_title('Delivery time distribution by class')",
	"ax.legend()",
	"plt.show()",
]))

cells.append(code([
	"for col, title in [",
	" ('traffic', 'Late rate by traffic density'),",
	" ('weather', 'Late rate by weather'),",
	" ('is_rush_hour', 'Late rate by rush hour'),",
	" ('city', 'Late rate by city'),",
	" ('festival', 'Late rate by festival'),",
	"]:",
	" grp = df_eda.groupby(col, dropna=False)['is_late'].mean().sort_values()",
	" fig, ax = plt.subplots(figsize=(8, 4))",
	" ax.barh(grp.index.astype(str), grp.values, color='#4C72B0')",
	" ax.set_xlim(0, 1)",
	" ax.set_xlabel('late rate')",
	" ax.set_title(title)",
	" for i, v in enumerate(grp.values):",
	" ax.text(v + 0.01, i, f'{v:.0%}', va='center', fontsize=9)",
	" plt.tight_layout()",
	" plt.show()",
]))

cells.append(code([
	"df_tmp = X[['distance_km']].copy()",
	"df_tmp['is_late'] = y.values",
	"df_tmp['bin'] = pd.qcut(df_tmp['distance_km'], q=10, duplicates='drop')",
	"grp = df_tmp.groupby('bin', observed=True)['is_late'].mean()",
	"",
	"fig, ax = plt.subplots(figsize=(10, 4.5))",
	"ax.plot(range(len(grp)), grp.values, marker='o', color='#4C72B0')",
	"ax.set_xticks(range(len(grp)))",
	"ax.set_xticklabels([f'{iv.left:.1f}-{iv.right:.1f}' for iv in grp.index],",
	" rotation=45, ha='right')",
	"ax.set_ylabel('late rate')",
	"ax.set_xlabel('distance_km (decile bins)')",
	"ax.set_title('Late rate by distance decile')",
	"ax.set_ylim(0, 1)",
	"plt.tight_layout()",
	"plt.show()",
]))

cells.append(code([
	"fig, ax = plt.subplots(figsize=(8, 6.5))",
	"corr = X[config.NUMERIC_FEATURES].corr(numeric_only=True)",
	"sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)",
	"ax.set_title('Numeric feature correlations')",
	"plt.tight_layout()",
	"plt.show()",
]))

cells.append(md(
	"### 4.1 Interactive map \u2014 restaurants vs deliveries (Plotly)\n\n"
	"Optional \u2014 only renders if `plotly` is installed."
))

cells.append(code([
	"try:",
	" import plotly.express as px",
	" sample_geo = clean_df.dropna(subset=[",
	" 'restaurant_latitude', 'restaurant_longitude',",
	" 'delivery_location_latitude', 'delivery_location_longitude'",
	" ]).sample(min(1500, len(clean_df)), random_state=42)",
	"",
	" fig_map = px.scatter_mapbox(",
	" sample_geo, lat='restaurant_latitude', lon='restaurant_longitude',",
	" opacity=0.4, color_discrete_sequence=['#4C72B0'])",
	" fig_map.add_trace(px.scatter_mapbox(",
	" sample_geo, lat='delivery_location_latitude', lon='delivery_location_longitude',",
	" opacity=0.4, color_discrete_sequence=['#C44E52']).data[0])",
	" fig_map.update_layout(",
	" mapbox_style='open-street-map', mapbox_zoom=9,",
	" mapbox_center={'lat': sample_geo['restaurant_latitude'].mean(),",
	" 'lon': sample_geo['restaurant_longitude'].mean()},",
	" margin={'r': 0, 't': 30, 'l': 0, 'b': 0},",
	" title='Restaurants (blue) vs delivery points (red) \u2014 sample')",
	" fig_map.show()",
	" print('(map rendered above)')",
	"except Exception as e:",
	" print('Plotly map skipped:', e)",
]))

cells.append(md("### 4.2 EDA notes (auto-generated)"))

cells.append(code([
	"by_traffic = df_eda.groupby('traffic', dropna=False)['is_late'].mean().sort_values(ascending=False)",
	"by_weather = df_eda.groupby('weather', dropna=False)['is_late'].mean().sort_values(ascending=False)",
	"by_rush = df_eda.groupby('is_rush_hour', dropna=False)['is_late'].mean()",
	"by_festival = df_eda.groupby('festival', dropna=False)['is_late'].mean()",
	"",
	"bullets = [",
	" f'Overall late rate is {y.mean():.1%} on n={len(y):,} orders.',",
	" (f'Traffic dominates: late rate from {by_traffic.iloc[-1]:.0%} '",
	" f'({by_traffic.index[-1]}) to {by_traffic.iloc[0]:.0%} '",
	" f'({by_traffic.index[0]}).'),",
	" 'Weather effects: ' + ', '.join(f'{k}={v:.0%}' for k, v in by_weather.items()) + '.',",
	" (f'Rush-hour vs not: {by_rush.get(True, float(\"nan\")):.0%} vs '",
	" f'{by_rush.get(False, float(\"nan\")):.0%}.'),",
	" (f'Festival vs not: {by_festival.get(\"Yes\", float(\"nan\")):.0%} vs '",
	" f'{by_festival.get(\"No\", float(\"nan\")):.0%}.'),",
	"]",
	"for b in bullets:",
	" print('\u2022', b)",
]))


# ============================================================ #
# Phase 5
# ============================================================ #
cells.append(md(
	"## Phase 5 \u2014 Preprocessing pipeline\n\n"
	"`src/pipeline.py` builds a `ColumnTransformer` with three branches "
	"(numeric, ordinal, categorical) plus a model factory. "
	"We exercise it here to show the shape of the transformed matrix."
))

cells.append(code([
	"from src.pipeline import build_preprocessor, build_estimator, make_model, split",
	"prep = build_preprocessor()",
	"print('Transformers:')",
	"for name, _, cols in prep.transformers:",
	" print(f' {name}: {list(cols)}')",
]))

cells.append(code([
	"X_train, X_test, y_train, y_test = split(X, y)",
	"print(f'train: {len(X_train):,} test: {len(X_test):,}')",
	"print(f'train late rate: {y_train.mean():.3%}')",
	"print(f'test late rate: {y_test.mean():.3%}')",
]))

cells.append(code([
	"prep_only = build_preprocessor()",
	"prep_only.fit(X_train)",
	"X_t = prep_only.transform(X_test)",
	"feat_names = prep_only.get_feature_names_out()",
	"print(f'Original X_train shape : {X_train.shape}')",
	"print(f'Transformed shape : {X_t.shape}')",
	"print('\\nFirst 10 transformed column names:')",
	"for n in feat_names[:10]:",
	" print(' ', n)",
	"print(f' ... ({len(feat_names)} total)')",
]))

cells.append(md("### 5.1 Branch-by-branch shape breakdown"))

cells.append(code([
	"def branch_summary(prep):",
	" out = []",
	" for name, transformer, cols in prep.transformers:",
	" if name == 'remainder':",
	" continue",
	" n_in = len(cols) if not isinstance(cols, list) else len(cols)",
	" sample = X_train.iloc[:50]",
	" transformed = transformer.transform(sample)",
	" n_out = transformed.shape[1]",
	" out.append((name, n_in, n_out))",
	" return out",
	"",
	"print(f'{\"branch\":<12} {\"cols in\":>10} {\"cols out\":>10}')",
	"for name, n_in, n_out in branch_summary(prep_only):",
	" print(f'{name:<12} {n_in:>10d} {n_out:>10d}')",
]))

cells.append(md("### 5.2 Fit each model family (no tuning, default params)"))

cells.append(code([
	"from sklearn.metrics import roc_auc_score, f1_score",
	"results = []",
	"for name in ['logreg', 'random_forest', 'hist_gbm']:",
	" est = build_estimator(name)",
	" est.fit(X_train, y_train)",
	" proba = est.predict_proba(X_test)[:, 1]",
	" pred = (proba >= 0.5).astype(int)",
	" auc = roc_auc_score(y_test, proba)",
	" f1 = f1_score(y_test, pred, pos_label=1, zero_division=0)",
	" results.append((name, auc, f1))",
	" print(f'{name:<15s} ROC-AUC={auc:.4f} F1={f1:.4f}')",
]))

cells.append(md("### 5.3 Pipeline summary"))

cells.append(code([
	"bad = set(X_train.columns) & config.LEAKAGE_COLS",
	"assert not bad, 'Leakage columns found!'",
	"print('X_train columns intersected with LEAKY = empty (OK)')",
	"print('\\nNumeric features :', config.NUMERIC_FEATURES)",
	"print('Ordinal features :', list(config.ORDINAL_FEATURES.keys()))",
	"print('Categorical features:', config.CATEGORICAL_FEATURES)",
]))


# ============================================================ #
# Wrap-up
# ============================================================ #
cells.append(md(
	"## Where to go next\n\n"
	"You now have a clean, preprocessed feature matrix ready for ML.\n\n"
	"**The ML phase is intentionally not included here** (per request). "
	"When you are ready, the next steps live in the main codebase:\n\n"
	"| Phase | File | Purpose |\n"
	"|---|---|---|\n"
	"| 6 | `src/train.py` | Baselines + tuned HistGBM |\n"
	"| 7 | (same) | Saves `model.joblib` + `metadata.json` |\n"
	"| 8 | `src/evaluate.py` | Threshold tuning, metrics, confusion matrix |\n"
	"| 9 | `src/explain.py` | Permutation importance, PDP, SHAP |\n"
	"| 10 | `src/calibrate.py` | Isotonic calibration, bootstrap CIs |\n"
	"| 11 | `src/report.py` | Plain-language `reports/findings.md` |\n"
	"| 12 | `app/streamlit_app.py` | Interactive UI |\n\n"
	"Run them in order with `python -m src.run_all` from the repo root."
))


# ============================================================ #
# Save
# ============================================================ #
nb.cells = cells
NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH.write_text(nbf.writes(nb), encoding="utf-8")
print(f"Wrote {NOTEBOOK_PATH} ({len(cells)} cells)")