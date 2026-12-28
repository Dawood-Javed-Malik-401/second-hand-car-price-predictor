# Databricks notebook source
# MAGIC %md
# MAGIC # Used Car Price Prediction (PKR) — Databricks MLflow Trials
# MAGIC
# MAGIC This notebook runs all 4 required Scikit-learn regression pipelines on **Databricks**
# MAGIC and logs every trial to **Databricks MLflow** for side-by-side comparison.
# MAGIC
# MAGIC **Before running:**
# MAGIC 1. Upload your real-world Pakistani used-car CSV (`pakwheels.csv`) to a **Unity Catalog Volume**
# MAGIC    (e.g., `/Volumes/workspace/default/used_cars/pakwheels.csv`).
# MAGIC 2. Set the `csv_path` widget at the top of the notebook (or update `DEFAULT_CSV_PATH`).
# MAGIC 3. Run all cells top to bottom.
# MAGIC
# MAGIC **Rubric Checklist:**
# MAGIC - Train/test split happens **before** any imputation, scaling, or encoding (no data leakage).
# MAGIC - Single end-to-end `Pipeline` with `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` (for linear models).
# MAGIC - 5-fold `GridSearchCV` (Ridge, Lasso) and `RandomizedSearchCV` (Random Forest, Gradient Boosting) strictly on the training set.
# MAGIC - Best model selected by CV RMSE (never using the held-out test set).
# MAGIC - Final held-out evaluation reports **MAE, RMSE, and R²**.
# MAGIC - Winning pipeline saved with `joblib`, logged to MLflow, and reloaded to verify predictions.

# COMMAND ----------

# Uncomment if running on a minimal Serverless environment without these packages:
# %pip install -q scikit-learn joblib mlflow

# COMMAND ----------

import os
import re
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration — Real Dataset Path & MLflow Experiment

# COMMAND ----------

# Prefer Unity Catalog Volumes on modern Databricks (Free Edition & Serverless).
DEFAULT_CSV_PATH = "/Volumes/workspace/default/used_cars/pakwheels.csv"
CV_FOLDS = 5

# Support Databricks widgets when running in a Databricks notebook, with local fallback.
try:
    dbutils.widgets.text("csv_path", DEFAULT_CSV_PATH, "Dataset CSV Path")  # noqa: F821
    CSV_PATH = dbutils.widgets.get("csv_path").strip()  # noqa: F821
except NameError:
    CSV_PATH = os.environ.get("CSV_PATH", "pakwheels.csv")

# Resolve a writable MLflow experiment path under the current Databricks user's workspace.
try:
    current_user = spark.sql("SELECT current_user()").first()[0]  # noqa: F821
    EXPERIMENT_NAME = f"/Users/{current_user}/used_car_price_prediction_pkr"
except Exception:
    EXPERIMENT_NAME = "used_car_price_prediction_pkr"

mlflow.set_experiment(EXPERIMENT_NAME)
print(f"CSV_PATH        : {CSV_PATH}")
print(f"EXPERIMENT_NAME : {EXPERIMENT_NAME}")
print(f"CV_FOLDS        : {CV_FOLDS}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load & Clean Real Data (Stateless Cleaning Only — Zero Leakage)

# COMMAND ----------

COLUMN_ALIASES = {
    "price": ["price", "selling_price", "price_pkr", "pkr_price", "amount"],
    "model_year": ["model_year", "year", "model year", "manufacturing_year", "reg_year"],
    "mileage": ["mileage", "kms_driven", "km_driven", "odometer", "mileage_km", "distance"],
    "engine_cc": ["engine_cc", "engine", "engine_capacity", "engine_size", "capacity", "cc"],
    "brand": ["brand", "make", "company", "manufacturer"],
    "model": ["model", "car_model", "model_name", "variant"],
    "fuel_type": ["fuel_type", "fuel", "engine_type"],
    "transmission": ["transmission", "gearbox", "trans"],
    "city": ["city", "registered_in", "registered_city"],
    "body_type": ["body_type", "body", "category"],
    "color": ["color", "colour", "exterior_color"],
    "assembly": ["assembly", "origin", "import_status"],
    "paint_condition": [
        "paint_condition", "body_condition", "exterior_condition",
        "paint", "condition", "car_condition",
    ],
    "description": ["description", "comments", "seller_comments", "details", "ad_description"],
}

NUMERIC_CANDIDATES = ["model_year", "mileage", "engine_cc"]
CATEGORICAL_CANDIDATES = [
    "brand", "model", "fuel_type", "transmission",
    "city", "body_type", "color", "assembly", "paint_condition",
]


def parse_pkr_price(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value) if value > 0 else np.nan
    text = str(value).strip().lower().replace(",", "")
    if not text or "call" in text or "ask" in text:
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return np.nan
    number = float(match.group(1))
    if "crore" in text or "cr" in text:
        return number * 10_000_000
    if "lac" in text or "lakh" in text:
        return number * 100_000
    return number if number > 0 else np.nan


def parse_numeric_text(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    match = re.search(r"(\d+(?:\.\d+)?)", str(value).strip().lower().replace(",", ""))
    return float(match.group(1)) if match else np.nan


def extract_paint_condition(text):
    if pd.isna(text):
        return np.nan
    t = str(text).lower()
    has_non_accidental = bool(
        re.search(r"\b(non[\s\-]?accident\w*|no\s+accident\w*|accident[\s\-]?free|never\s+accident\w*)\b", t)
    )
    has_accidental = (not has_non_accidental) and bool(
        re.search(r"\b(major\s+accident|accidental)\b", t)
    )
    if has_accidental:
        return "Accidental"
    if any(
        k in t
        for k in [
            "total genuine", "totel genuine", "100% genuine",
            "bumper to bumper genuine", "b2b genuine", "all genuine",
            "full genuine", "original paint", "orignal paint",
        ]
    ):
        if any(k in t for k in ["shower", "showered", "repaint", "repainted"]):
            return "Mostly Genuine (Partial Shower)"
        if any(k in t for k in ["touchup", "touch up", "touch-up", "touching"]):
            return "Mostly Genuine (Minor Touchups)"
        return "Total Genuine"
    if any(k in t for k in ["full shower", "fully shower", "outer shower", "repainted", "full repaint", "shower"]):
        return "Showered / Repainted"
    if any(k in t for k in ["touchup", "touch up", "touch-up", "touching", "piece touch", "minor touch"]):
        return "Minor Touchups"
    if any(k in t for k in ["genuine", "geniune", "genion"]):
        return "Mostly Genuine"
    return np.nan


if not Path(CSV_PATH).exists():
    raise FileNotFoundError(
        f"Dataset not found at '{CSV_PATH}'.\n"
        "Upload pakwheels.csv to a Unity Catalog Volume (e.g. /Volumes/workspace/default/used_cars/pakwheels.csv) "
        "and update the 'csv_path' widget."
    )

raw_df = pd.read_csv(CSV_PATH)
df = raw_df.rename(columns={c: c.strip().lower().replace(" ", "_") for c in raw_df.columns})

rename_dict = {}
for canonical, aliases in COLUMN_ALIASES.items():
    if canonical in df.columns:
        continue
    for alias in aliases:
        norm = alias.strip().lower().replace(" ", "_")
        if norm in df.columns and norm not in rename_dict:
            rename_dict[norm] = canonical
            break
df = df.rename(columns=rename_dict)

assert "price" in df.columns, f"No price column found. Columns: {list(raw_df.columns)}"

df["price"] = df["price"].apply(parse_pkr_price)
dedup_subset = [c for c in ["title", "model_year", "price", "mileage", "registered_in"] if c in df.columns]
df = df.drop_duplicates(subset=dedup_subset if dedup_subset else None).dropna(subset=["price"])
df = df[(df["price"] >= 50_000) & (df["price"] <= 500_000_000)]

if "title" in df.columns:
    parts = df["title"].fillna("").astype(str).str.strip().str.split()
    if "brand" not in df.columns:
        df["brand"] = parts.apply(lambda p: p[0].title() if len(p) >= 1 else np.nan)
    if "model" not in df.columns:
        df["model"] = parts.apply(lambda p: p[1].title() if len(p) >= 2 else np.nan)

for col in NUMERIC_CANDIDATES:
    if col in df.columns:
        df[col] = df[col].apply(parse_numeric_text)

# Clean obvious impossible numeric outliers (matches src/data_loader.py)
if "model_year" in df.columns:
    df.loc[(df["model_year"] < 1950) | (df["model_year"] > 2030), "model_year"] = np.nan
if "mileage" in df.columns:
    df.loc[(df["mileage"] < 0) | (df["mileage"] > 1_000_000), "mileage"] = np.nan
if "engine_cc" in df.columns:
    df.loc[(df["engine_cc"] < 100) | (df["engine_cc"] > 10_000), "engine_cc"] = np.nan

# Handle paint_condition strictly from real data (CSV column or listing description)
if "paint_condition" in df.columns:
    df["paint_condition"] = df["paint_condition"].astype(str).str.strip()
    df.loc[df["paint_condition"].isin(["", "nan", "None", "null", "N/A"]), "paint_condition"] = np.nan
elif "description" in df.columns:
    extracted = df["description"].apply(extract_paint_condition)
    if extracted.notna().sum() > 0:
        df["paint_condition"] = extracted

numeric_features = [c for c in NUMERIC_CANDIDATES if c in df.columns and df[c].notna().sum() > 0]
categorical_features = [c for c in CATEGORICAL_CANDIDATES if c in df.columns and df[c].notna().sum() > 0]

for col in categorical_features:
    df[col] = df[col].where(df[col].notna(), np.nan)
    mask = df[col].notna()
    df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

X = df[numeric_features + categorical_features].copy()
y = df["price"].astype(float).copy()

print(f"Cleaned rows: {len(df)} (from {len(raw_df)} raw)")
print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train / Held-Out Test Split (FIRST — Before Any Preprocessing!)

# COMMAND ----------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"Train rows: {len(X_train)} | Held-out Test rows: {len(X_test)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Preprocessing Helper (`ColumnTransformer`)

# COMMAND ----------

def build_preprocessor(numeric_cols, categorical_cols, scale_numeric=True):
    transformers = []
    if numeric_cols:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric_cols))
    if categorical_cols:
        paint_cols = [c for c in categorical_cols if c == "paint_condition"]
        other_cols = [c for c in categorical_cols if c != "paint_condition"]
        if other_cols:
            transformers.append((
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
                ]),
                other_cols,
            ))
        if paint_cols:
            transformers.append((
                "paint",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Not Specified")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
                ]),
                paint_cols,
            ))
    return ColumnTransformer(transformers=transformers, remainder="drop")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Run & Log All 4 Model Trials in Databricks MLflow

# COMMAND ----------

# Note: Avoid nested n_jobs=-1 inside both RandomForestRegressor and RandomizedSearchCV
# to prevent memory spikes on Databricks Free Edition / Serverless compute.
configs = {
    "Ridge Regression": {
        "pipeline": Pipeline([
            ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
            ("model", Ridge(random_state=42)),
        ]),
        "search_type": "grid",
        "params": {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
        "search_n_jobs": 1,
    },
    "Lasso Regression": {
        "pipeline": Pipeline([
            ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
            ("model", Lasso(max_iter=2000, tol=1e-2, random_state=42)),
        ]),
        "search_type": "grid",
        "params": {"model__alpha": [100.0, 500.0, 1000.0]},
        "search_n_jobs": 1,
    },
    "Random Forest": {
        "pipeline": Pipeline([
            ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
            ("model", RandomForestRegressor(random_state=42, n_jobs=-1, max_samples=0.6)),
        ]),
        "search_type": "random",
        "params": {
            "model__n_estimators": [60, 100, 150],
            "model__max_depth": [12, 16, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.3, 0.5],
        },
        "n_iter": 6,
        "search_n_jobs": 1,
    },
    "Gradient Boosting": {
        "pipeline": Pipeline([
            ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
            ("model", GradientBoostingRegressor(random_state=42)),
        ]),
        "search_type": "random",
        "params": {
            "model__n_estimators": [80, 120, 160],
            "model__learning_rate": [0.05, 0.08, 0.12],
            "model__max_depth": [3, 4],
            "model__subsample": [0.5, 0.8],
        },
        "n_iter": 6,
        "search_n_jobs": -1,
    },
}

effective_cv = min(CV_FOLDS, max(2, len(X_train) // 2))
input_example = X_train.iloc[:5]

summary_rows = []
best_cv_rmse = float("inf")
best_model_name = None
best_pipeline = None
best_run_id = None

for name, cfg in configs.items():
    t0 = time.time()
    with mlflow.start_run(run_name=name) as run:
        if cfg["search_type"] == "grid":
            search = GridSearchCV(
                cfg["pipeline"],
                cfg["params"],
                cv=effective_cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=cfg.get("search_n_jobs", 1),
            )
        else:
            search = RandomizedSearchCV(
                cfg["pipeline"],
                cfg["params"],
                n_iter=cfg.get("n_iter", 6),
                cv=effective_cv,
                scoring="neg_root_mean_squared_error",
                random_state=42,
                n_jobs=cfg.get("search_n_jobs", 1),
            )

        # Tune strictly on training data (zero test leakage)
        search.fit(X_train, y_train)
        cv_rmse = float(-search.best_score_)

        # Evaluate ONCE on untouched held-out test set
        y_pred = search.best_estimator_.predict(X_test)
        test_mae = float(mean_absolute_error(y_test, y_pred))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        test_r2 = float(r2_score(y_test, y_pred))
        elapsed = time.time() - t0

        # Log parameters, metrics, and full Pipeline artifact (with signature) to MLflow
        mlflow.log_param("search_type", cfg["search_type"])
        mlflow.log_param("cv_folds", effective_cv)
        mlflow.log_params({
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in search.best_params_.items()
        })
        mlflow.log_metric("cv_rmse_pkr", cv_rmse)
        mlflow.log_metric("test_mae_pkr", test_mae)
        mlflow.log_metric("test_rmse_pkr", test_rmse)
        mlflow.log_metric("test_r2", test_r2)
        mlflow.log_metric("train_time_sec", elapsed)
        mlflow.sklearn.log_model(
            search.best_estimator_,
            artifact_path="model",
            input_example=input_example,
        )

        summary_rows.append({
            "Model": name,
            "CV Folds": effective_cv,
            "CV RMSE (PKR)": round(cv_rmse),
            "Test MAE (PKR)": round(test_mae),
            "Test RMSE (PKR)": round(test_rmse),
            "Test R2": round(test_r2, 4),
            "Time (s)": round(elapsed, 1),
            "Best Params": str(search.best_params_),
        })

        # Select winning model strictly by CV RMSE (NOT test set!)
        if cv_rmse < best_cv_rmse:
            best_cv_rmse = cv_rmse
            best_model_name = name
            best_pipeline = search.best_estimator_
            best_run_id = run.info.run_id

summary_df = pd.DataFrame(summary_rows).sort_values("CV RMSE (PKR)")
try:
    display(summary_df)  # noqa: F821
except NameError:
    print(summary_df.to_string(index=False))

print(f"\nBest model selected by {effective_cv}-fold CV RMSE: {best_model_name} (run_id={best_run_id})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Save Best Pipeline with `joblib`, Log Artifact & Verify Reload

# COMMAND ----------

joblib_path = "/tmp/best_model.joblib"
joblib.dump(best_pipeline, joblib_path)

# Also attach the joblib file to the winning MLflow run so it persists beyond ephemeral /tmp
if best_run_id:
    with mlflow.start_run(run_id=best_run_id):
        mlflow.log_artifact(joblib_path, artifact_path="joblib_model")

reloaded_model = joblib.load(joblib_path)
sample_pred = reloaded_model.predict(X_test.iloc[[0]])[0]
print(f"Reload check -> Predicted: PKR {sample_pred:,.0f} | Actual: PKR {y_test.iloc[0]:,.0f}")
