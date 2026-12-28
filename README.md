# Used Car Price Prediction System (PKR)

AUTHORS: MUHAMMAD ABDULLAH HANIF , DAWOOD JAVED MALIK , HAFIZ AHMAD, ABDULLAH MALIK

A BS Artificial Intelligence project predicting used-car selling prices in **Pakistani Rupees (PKR)** using real-world vehicle data, an end-to-end **Scikit-learn Pipeline**, **Databricks MLflow trials**, and a **Streamlit** web application.

> **Important:** This project contains **no synthetic datasets, fake metrics, or hardcoded predictions**. You must supply a real Pakistani used-car CSV dataset (e.g., from Kaggle / PakWheels).

---

## Project Structure

```text
used car price predictor/
├── data/
│   └── raw/                  # Place your real-world CSV file here
├── models/                   # Saved best_model.joblib, metrics.json, metadata.json
├── notebooks/
│   └── databricks_trials.py  # Databricks notebook to run & log trials in MLflow
├── reports/
│   └── figures/              # Generated evaluation plots
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # Loads CSV, parses PKR prices & paint_condition
│   ├── preprocessing.py      # ColumnTransformer (Imputer + OHE + StandardScaler)
│   ├── train.py              # Split, tune 4 models, evaluate on test set, save joblib
│   └── utils.py              # PKR formatting & JSON helpers
├── app.py                    # Streamlit web application
├── requirements.txt
└── README.md
```

---

## Rubric & Requirement Checklist

| Requirement | Where It Lives |
| :--- | :--- |
| End-to-end Scikit-learn `Pipeline` | `src/train.py` (`build_model_configs`) |
| `ColumnTransformer` | `src/preprocessing.py` (`build_preprocessor`) |
| `SimpleImputer` | `median` (numeric) & `most_frequent` (categorical) |
| `OneHotEncoder` | `OneHotEncoder(handle_unknown="ignore")` |
| `StandardScaler` (where appropriate) | Applied to Ridge & Lasso; skipped for Random Forest & Gradient Boosting |
| 4 Regression Models | Ridge, Lasso, Random Forest, Gradient Boosting |
| Cross-validated tuning | `GridSearchCV` (Ridge/Lasso) & `RandomizedSearchCV` (RF/GB), k-fold CV (3-fold default locally via `--cv`, 5-fold on Databricks) |
| Held-out test evaluation | Untouched 20% test set reporting **MAE, RMSE, and R²** |
| Saved model reloads (`joblib`) | `models/best_model.joblib` saved & verified via reload |
| Runs locally on your laptop | `python -m src.train` and `streamlit run app.py` |
| Trials on Databricks | `notebooks/databricks_trials.py` (logs runs to Databricks MLflow) |
| `paint_condition` support | Uses CSV column or parses explicit mentions from listing text (never fakes values) |

---

## How to Run Locally (Your Laptop)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your real-world dataset
Download a real Pakistani used-car CSV (e.g., *PakWheels Used Cars* from Kaggle) and place it inside:
```text
data/raw/
```

### 3. Train, tune, and evaluate all 4 models
```bash
python -m src.train
```
This splits the data 80/20 **first**, tunes all 4 models strictly on the training set, evaluates once on the untouched held-out test set, saves `models/best_model.joblib`, verifies reloading, and generates plots in `reports/figures/`.

### 4. Launch the Streamlit web app
```bash
streamlit run app.py
```

---

## How to Run Trials on Databricks (MLflow)

1. Open **Databricks** (Free Edition or workspace).
2. Upload your real CSV file (`pakwheels.csv`) to a **Unity Catalog Volume** (e.g., `/Volumes/workspace/default/used_cars/pakwheels.csv`).
3. Import `notebooks/databricks_trials.py` as a Databricks notebook.
4. Set the `csv_path` widget at the top of the notebook to your uploaded CSV path.
5. Run all cells — every model's hyperparameters, 5-fold CV RMSE, held-out test MAE/RMSE/R², and `joblib` artifact will be logged in **Experiments (MLflow)**.

---

## Pitfalls Avoided (For Your Viva)
- **No data leakage:** Imputer, scaler, and encoder are fitted strictly inside the `Pipeline` after `train_test_split`.
- **No test-set tuning:** Hyperparameters and the winning model are chosen strictly using **k-fold CV RMSE** on the training set.
- **Balanced evaluation:** Always reports **MAE, RMSE, and R²** together rather than a single misleading number.

#
