# Retail Intelligence System

A small desktop app that loads retail transaction data and generates quick ML-based predictions (regression and classification) for sales amounts and whether a sale is "high".

## Features
- Load a CSV dataset (`customer_shopping_behavior.csv` or `retail_store_data.csv`) and map common column names to the model schema.
- Predict sales amount (Linear Regression).
- Predict high/low sale using multiple classifiers: Logistic Regression, Decision Tree, Random Forest, Neural Network.
- Clean inputs with defaults and safe handling for missing values.

## Prerequisites
- Python 3.8 or newer (tested with Python 3.10+ / 3.13)
- Recommended packages: `numpy`, `pandas`, `scikit-learn`

You can install dependencies with pip:

```bash
python -m pip install -r requirements.txt
# or, if you prefer a single command:
python -m pip install numpy pandas scikit-learn
```

If you don't have a `requirements.txt`, the command above installs the required packages directly.

## Dataset
Place your dataset file next to `retail_app.py` with one of these filenames:

- `customer_shopping_behavior.csv`
- `retail_store_data.csv`

The loader will attempt to map common columns from your CSV to the model inputs (e.g., `Purchase Amount (USD)` -> `unit_price`, `Category` -> `product_cat`, `Discount Applied` -> `discount`). If your CSV uses different column names and the automatic mapping does not work for you, edit `retail_app.py` or message me and I can add an explicit mapping step.

Important: the app no longer falls back to synthetic data — if no compatible CSV is found the program will raise a clear error. This ensures you always work with your real data.

## Run the app

From the repository root run:

```bash
python retail-store-behavior-analysis/retail_app.py
```

The window will load; pick a theme in the top-right, fill in values (defaults are provided), and press `Get Predictions from All 5 Models`.

## Troubleshooting
- `ValueError: Input X contains NaN` — the loader attempts to coerce and fill numeric columns. If the dataset has malformed numeric fields, inspect the CSV and fix or drop problematic rows. You can also open `retail_app.py` and adjust the mapping logic in `try_map_columns()`.
- Convergence warnings from `LogisticRegression` — the app increases `max_iter` to 2000. If you still see warnings, try a different solver (e.g., `solver='saga'`) or preprocess the data further.

## Next steps / Improvements
- Add an explicit mapping configuration (JSON) so fields are user-mapped instead of auto-mapped.
- Add a small visualization for predicted sales (meter or chart).
- Export predictions to CSV.

If you'd like, I can add a `requirements.txt` and a short `LICENSE` file next.

---
Created/maintained in this workspace: `retail-store-behavior-analysis/retail_app.py`
