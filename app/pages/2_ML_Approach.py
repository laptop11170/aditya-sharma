"""ML Approach page.

Renders ``docs/ml-approach.md`` as styled HTML inside the Streamlit app.

Multi-page routing: this file is auto-detected by Streamlit at
``app/pages/2_ML_Approach.py`` and becomes the ``/ml_approach`` route.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# reuse the renderer from the architecture page
sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module # noqa: E402

_mod = import_module("1_System_Architecture")

st.set_page_config(
	page_title="ML Approach — Will It Be Late?",
	page_icon="\U0001F9EA",
	layout="wide",
)

# swap the doc path so the existing renderer picks up ml-approach.md
_orig_doc_path = _mod.DOC_PATH
_mod.DOC_PATH = Path(__file__).resolve().parents[2] / "docs" / "ml-approach.md"
try:
	_mod.main()
finally:
	_mod.DOC_PATH = _orig_doc_path
