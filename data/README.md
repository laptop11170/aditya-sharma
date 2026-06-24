# Data

The pipeline expects a CSV at **`data/raw/deliveries.csv`** with the columns
described in §6 of `PRD_Will_It_Be_Late.md`.

## Recommended dataset

Search Kaggle for **"food delivery time prediction"**. A widely-used one is the
*"Food Delivery Time Prediction"* / Zomato operations dataset (~45,000 rows,
~19 columns, Indian cities). Try uploads by `gauravmalik26`, `bhanupratapbiswas`,
or any equivalent that includes:

- restaurant and delivery lat/long
- traffic, weather, festival flags
- rider age, rating, vehicle condition
- order date and time
- actual `Time_taken(min)` (used only to build the `is_late` label, then dropped)

## How to place it

1. Download the CSV from Kaggle.
2. Rename it to `deliveries.csv` if necessary.
3. Move it to `data/raw/deliveries.csv` in this repo.

The pipeline is tolerant of column-name variations and prefixed values — see
`src/data_loader.py`. It standardises everything to canonical snake_case names
before cleaning and feature engineering.