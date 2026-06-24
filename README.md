# Will It Be Late?

A small machine-learning project that predicts whether a food-delivery order
will arrive **late** (yes/no) before it's delivered, using a public historical
dataset of past deliveries. It also explains **which factors matter most** and
**how much to trust** each prediction.

See [PRD_Will_It_Be_Late.md](PRD_Will_It_Be_Late.md) for the full design doc.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Data

Download a food-delivery dataset (e.g. Kaggle *Food Delivery Time Prediction*,
~45k rows) and place the CSV at `data/raw/deliveries.csv`.
See [data/README.md](data/README.md) for detailed instructions.

## Run

```bash
python -m src.run_all
```

Outputs:

- Trained model at `models/model.joblib`
- Metrics & label definition at `models/metadata.json`
- Figures at `reports/figures/`
- Plain-language report at `reports/findings.md`

## Optional — interactive app

```bash
streamlit run app/streamlit_app.py
```