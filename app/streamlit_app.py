"""Phase 12 -- Streamlit app for the 'Will It Be Late?' model.

Loads ``models/model.joblib`` and ``models/metadata.json`` and provides
input widgets for every feature, a probability + verdict display, and a
top-factors panel.

Run with::

 streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# make the src/ package importable when run from the repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
	sys.path.insert(0, str(ROOT))

from src import config # noqa: E402
from src.features import distance_km # noqa: E402

# --------------------------------------------------------------------------- #
# setup
# --------------------------------------------------------------------------- #
st.set_page_config(
	page_title="Will It Be Late?",
	page_icon="\U0001F69B",
	layout="wide",
)


@st.cache_resource
def load_assets():
	model = joblib.load(config.MODEL_PATH)
	meta = json.loads(config.METADATA_PATH.read_text())
	return model, meta


model, meta = load_assets()

# --------------------------------------------------------------------------- #
# header
# --------------------------------------------------------------------------- #
st.title("\U0001F69B Will It Be Late?")
st.markdown(
	"Predict whether a delivery will be late, given the order context. "
	"Probability is calibrated (isotonic) on the held-out test set."
)
threshold = float(meta.get("decision_threshold", 0.5))
metrics = meta.get("test_metrics_main_tuned", meta.get("test_metrics_main", {}))
cal = meta.get("calibration", {})

with st.sidebar:
	st.header("Model facts")
	st.metric("Test ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
	st.metric("Test F1 (late)", f"{metrics.get('f1_late', 0):.3f}")
	st.metric("Test recall (late)", f"{metrics.get('recall_late', 0):.3f}")
	st.metric("Decision threshold", f"{threshold:.2f}")
	st.metric("Brier (calibrated)", f"{cal.get('brier_final', float('nan')):.4f}")
	st.metric("Late rate (train)", f"{meta.get('late_rate', 0):.1%}")
	st.caption(
		f"Label: `{meta.get('label_strategy')}` with base={meta.get('sla_base_min')} min, "
		f"per-km={meta.get('sla_per_km_min')} min, tolerance={meta.get('sla_tolerance')}."
	)

# --------------------------------------------------------------------------- #
# input widgets
# --------------------------------------------------------------------------- #
st.header("Order context")

col1, col2, col3 = st.columns(3)

with col1:
	st.subheader("Order")
	order_date = st.date_input("Order date", value=date(2026, 1, 15))
	order_hour = st.slider("Order hour (24h)", 0, 23, 13)
	type_of_order = st.selectbox("Type of order", ["Meal", "Snack", "Drinks", "Buffet"], index=0)
	type_of_vehicle = st.selectbox(
		"Vehicle", ["motorcycle", "scooter", "electric_scooter", "bicycle", "car"], index=0
	)
	vehicle_condition = st.selectbox("Vehicle condition (0-3)", [0, 1, 2, 3], index=2)
	multiple_deliveries = st.number_input("Multiple deliveries (stops)", 0, 5, 0, step=1)

with col2:
	st.subheader("Context")
	weather = st.selectbox(
		"Weather", ["Sunny", "Cloudy", "Fog", "Windy", "Stormy", "Sandstorms", "Unknown"], index=0
	)
	traffic = st.select_slider(
		"Traffic density", options=["Low", "Medium", "High", "Jam"], value="Medium"
	)
	festival = st.selectbox("Festival day?", ["No", "Yes", "Unknown"], index=0)
	city = st.selectbox("City type", ["Urban", "Metropolitan", "Semi-Urban", "Unknown"], index=0)

with col3:
	st.subheader("Distance + rider")
	# distance can be set directly OR computed from coords; default to direct
	distance_mode = st.radio("Distance source", ["Direct (km)", "From coordinates"], index=0)
	if distance_mode == "Direct (km)":
		distance_km = st.slider("Distance (km)", 0.5, 30.0, 5.0, 0.1)
	else:
		st.caption("Restaurant and delivery coordinates (latitude, longitude):")
		rlat = st.number_input("Restaurant lat", -90.0, 90.0, 12.97, format="%.4f")
		rlon = st.number_input("Restaurant lon", -180.0, 180.0, 77.59, format="%.4f")
		dlat = st.number_input("Delivery lat", -90.0, 90.0, 12.98, format="%.4f")
		dlon = st.number_input("Delivery lon", -180.0, 180.0, 77.60, format="%.4f")
		distance_km_val = float(
			distance_km(np.array([rlat]), np.array([rlon]), np.array([dlat]), np.array([dlon]))[0]
		) * config.CIRCUITY_FACTOR
		distance_km = distance_km_val
		st.metric("Road distance (km, {} x{})".format(config.DISTANCE_MODE, config.CIRCUITY_FACTOR), f"{distance_km:.2f}")

	delivery_person_age = st.slider("Rider age", 18, 55, 28)
	delivery_person_ratings = st.slider("Rider rating", 3.0, 5.0, 4.5, 0.1)

# --------------------------------------------------------------------------- #
# build feature row
# --------------------------------------------------------------------------- #
day_of_week = order_date.weekday() # Monday=0 .. Sunday=6
is_weekend = 1 if day_of_week >= 5 else 0
is_rush_hour = 1 if order_hour in config.RUSH_HOURS else 0

row = {
	"distance_km": distance_km,
	"order_hour": order_hour,
	"day_of_week": day_of_week,
	"delivery_person_age": delivery_person_age,
	"delivery_person_ratings": delivery_person_ratings,
	"vehicle_condition": vehicle_condition,
	"multiple_deliveries": multiple_deliveries,
	"traffic": traffic,
	"weather": weather,
	"type_of_order": type_of_order,
	"type_of_vehicle": type_of_vehicle,
	"festival": festival,
	"city": city,
	"is_weekend": is_weekend,
	"is_rush_hour": is_rush_hour,
}
X_one = pd.DataFrame([row])

# --------------------------------------------------------------------------- #
# predict
# --------------------------------------------------------------------------- #
st.header("Prediction")
try:
	proba = float(model.predict_proba(X_one)[0, 1])
except Exception as e:
	st.error(f"Prediction failed: {e}")
	st.stop()

verdict_late = proba >= threshold

c1, c2, c3 = st.columns(3)
with c1:
	st.metric("P(late)", f"{proba:.1%}")
with c2:
	st.metric("Decision threshold", f"{threshold:.2f}")
with c3:
	st.metric("Verdict", "LIKELY LATE" if verdict_late else "LIKELY ON TIME",
			 delta=f"{proba - threshold:+.1%} vs threshold",
			 delta_color="inverse")

# probability bar
st.progress(min(max(proba, 0.0), 1.0), text=f"P(late) = {proba:.3f}")

# --------------------------------------------------------------------------- #
# top factors
# --------------------------------------------------------------------------- #
st.subheader("Top factors driving predictions (model-wide)")
factor_path = config.ROOT / "reports" / "findings_factors.md"
if factor_path.exists():
	lines = factor_path.read_text().splitlines()
	factors = [ln[2:].strip() for ln in lines if ln.startswith("- ")]
	for f in factors[:8]:
		st.markdown(f"- {f}")
else:
	st.caption("Run `python -m src.explain` first to generate findings_factors.md.")

# --------------------------------------------------------------------------- #
# SLA sanity check
# --------------------------------------------------------------------------- #
with st.expander("Why this label?"):
	expected = meta["sla_base_min"] + meta["sla_per_km_min"] * distance_km
	cap = expected * (1 + meta["sla_tolerance"])
	st.markdown(
		f"With distance = **{distance_km:.2f} km**, the SLA cap is "
		f"`{meta['sla_base_min']} + {meta['sla_per_km_min']}*{distance_km:.2f}) * "
		f"(1 + {meta['sla_tolerance']})` = **{cap:.1f} min**. "
		f"The model learns features that push actual delivery time above this cap."
	)

# --------------------------------------------------------------------------- #
# caveats
# --------------------------------------------------------------------------- #
st.caption(
	"Calibrated probabilities are best interpreted as the empirical late "
	"rate on past orders with the same context. The model is trained on a "
	"single dataset, single platform, single city mix; performance may not "
	"transfer to a different market or fleet."
)
