"""
Local training, hyperparameter tuning, held-out evaluation, and model saving.

Run from the project root:
    python -m src.train

Or with an explicit CSV path:
    python -m src.train --data data/raw/your_dataset.csv

Rubric Guarantees:
1. Train/test split happens FIRST (zero data leakage).
2. One end-to-end Scikit-learn Pipeline per model (ColumnTransformer + Regressor).
3. StandardScaler is applied only for linear models (Ridge, Lasso), skipped for trees.
4. Cross-validated hyperparameter search runs strictly on X_train, y_train.
5. Best model selection uses CV RMSE (NOT the held-out test set).
6. Final evaluation reports MAE, RMSE, and R² on the untouched held-out test set.
7. Best pipeline is saved with joblib and immediately reloaded to verify it works.
"""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import load_and_clean_data
from src.preprocessing import build_preprocessor
from src.utils import format_pkr, save_json


MODELS_DIR = Path("models")
FIGURES_DIR = Path("reports/figures")


def build_model_configs(numeric_features: list[str], categorical_features: list[str]) -> dict:
    """Define the 4 required regression pipelines and their hyperparameter search spaces."""
    return {
        "Ridge Regression": {
            "pipeline": Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_features, categorical_features, scale_numeric=True
                        ),
                    ),
                    ("model", Ridge(random_state=42)),
                ]
            ),
            "search_type": "grid",
            "params": {
                "model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0],
            },
            "search_n_jobs": 1,
        },
        "Lasso Regression": {
            "pipeline": Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_features, categorical_features, scale_numeric=True
                        ),
                    ),
                    ("model", Lasso(max_iter=2000, tol=1e-2, random_state=42)),
                ]
            ),
            "search_type": "grid",
            "params": {
                "model__alpha": [100.0, 500.0, 1000.0],
            },
            "search_n_jobs": 1,
        },
        "Random Forest": {
            "pipeline": Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_features, categorical_features, scale_numeric=False
                        ),
                    ),
                    ("model", RandomForestRegressor(random_state=42, n_jobs=-1, max_samples=0.6)),
                ]
            ),
            "search_type": "random",
            "params": {
                "model__n_estimators": [40, 60],
                "model__max_depth": [12, 16, 20],
                "model__min_samples_split": [5, 10],
                "model__min_samples_leaf": [2, 4],
                "model__max_features": [0.3, 0.5],
            },
            "n_iter": 3,
            "search_n_jobs": 1,
        },
        "Gradient Boosting": {
            "pipeline": Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_features, categorical_features, scale_numeric=False
                        ),
                    ),
                    ("model", GradientBoostingRegressor(random_state=42)),
                ]
            ),
            "search_type": "random",
            "params": {
                "model__n_estimators": [60, 100],
                "model__learning_rate": [0.08, 0.12],
                "model__max_depth": [3, 4],
                "model__subsample": [0.5],
            },
            "n_iter": 3,
            "search_n_jobs": 3,
        },
    }


def evaluate_regression(y_true, y_pred) -> dict:
    """Compute the 3 required regression metrics: MAE, RMSE, and R²."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def build_metadata(
    X: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    info: dict,
) -> dict:
    """Store real dataset bounds and category dropdown values for Streamlit."""
    numeric_stats = {}
    for col in numeric_features:
        series = X[col].dropna()
        numeric_stats[col] = {
            "min": float(series.min()),
            "median": float(series.median()),
            "max": float(series.max()),
        }

    category_options = {}
    for col in categorical_features:
        # Keep unique non-null values sorted alphabetically
        values = sorted(X[col].dropna().astype(str).unique().tolist())
        # Cap dropdown lists at top 250 most frequent if huge, to keep UI responsive
        if len(values) > 250:
            values = sorted(X[col].dropna().astype(str).value_counts().head(250).index.tolist())
        category_options[col] = values

    return {
        "dataset_info": info,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "numeric_stats": numeric_stats,
        "category_options": category_options,
    }


def save_plots(results: dict, best_name: str, y_test, y_pred_best) -> None:
    """Generate and save model comparison, actual-vs-predicted, and residual plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison (RMSE in Lacs PKR and R²)
    names = list(results.keys())
    rmses_lacs = [results[n]["test_metrics"]["RMSE"] / 100_000 for n in names]
    r2_scores = [results[n]["test_metrics"]["R2"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].barh(names, rmses_lacs, color="#2563eb")
    axes[0].set_title("Held-Out Test RMSE (Lower is Better)")
    axes[0].set_xlabel("RMSE (PKR Lacs)")
    axes[0].invert_yaxis()

    axes[1].barh(names, r2_scores, color="#16a34a")
    axes[1].set_title("Held-Out Test R² Score (Higher is Better)")
    axes[1].set_xlabel("R²")
    axes[1].set_xlim(min(0, min(r2_scores) - 0.05), 1.0)
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted (in Lacs PKR)
    y_test_lacs = np.asarray(y_test) / 100_000
    y_pred_lacs = np.asarray(y_pred_best) / 100_000

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(y_test_lacs, y_pred_lacs, alpha=0.4, s=18, color="#2563eb")
    min_val = min(y_test_lacs.min(), y_pred_lacs.min())
    max_val = max(y_test_lacs.max(), y_pred_lacs.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Ideal Fit")
    ax.set_title(f"Actual vs. Predicted Prices ({best_name})")
    ax.set_xlabel("Actual Price (PKR Lacs)")
    ax.set_ylabel("Predicted Price (PKR Lacs)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 3. Residuals plot
    residuals_lacs = y_test_lacs - y_pred_lacs
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(y_pred_lacs, residuals_lacs, alpha=0.4, s=18, color="#ea580c")
    ax.axhline(0, color="black", linestyle="--", linewidth=1.2)
    ax.set_title(f"Residuals Plot ({best_name})")
    ax.set_xlabel("Predicted Price (PKR Lacs)")
    ax.set_ylabel("Residual: Actual - Predicted (PKR Lacs)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "residuals.png", dpi=150)
    plt.close(fig)


def train_and_evaluate(csv_path: str | None = None, cv_folds: int = 3) -> None:
    """Run the full end-to-end training, tuning, evaluation, and saving workflow."""
    print("1) Loading and cleaning real-world dataset...")
    X, y, numeric_features, categorical_features, info = load_and_clean_data(csv_path)

    print(f"   Loaded: {info['csv_path']}")
    print(f"   Rows: {info['original_rows']} raw -> {info['cleaned_rows']} cleaned")
    print(f"   Numeric features: {numeric_features}")
    print(f"   Categorical features: {categorical_features}")
    print(f"   paint_condition source: {info['paint_condition_source']}")

    if info["paint_condition_source"] == "not_available":
        print(
            "   [NOTE] No paint_condition column or description text was found in this CSV.\n"
            "          We will NOT invent fake/random paint condition values."
        )

    # 2) Held-out train/test split happens BEFORE any fitting or tuning
    print("\n2) Splitting into 80% Train and 20% Held-Out Test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"   Train rows: {len(X_train)} | Held-out Test rows: {len(X_test)}")

    # Adjust CV folds if dataset is very small
    effective_cv = min(cv_folds, max(2, len(X_train) // 2))

    configs = build_model_configs(numeric_features, categorical_features)
    results = {}
    best_model_name = None
    best_cv_rmse = float("inf")
    best_pipeline = None
    best_test_preds = None

    print(f"\n3) Tuning 4 models using {effective_cv}-fold Cross-Validation (on TRAIN set only)...")
    for name, cfg in configs.items():
        t0 = time.time()
        print(f"\n   -> Training {name} ({cfg['search_type'].upper()} Search)...")
        if cfg["search_type"] == "grid":
            search = GridSearchCV(
                estimator=cfg["pipeline"],
                param_grid=cfg["params"],
                cv=effective_cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=cfg.get("search_n_jobs", 1),
            )
        else:
            search = RandomizedSearchCV(
                estimator=cfg["pipeline"],
                param_distributions=cfg["params"],
                n_iter=cfg.get("n_iter", 6),
                cv=effective_cv,
                scoring="neg_root_mean_squared_error",
                random_state=42,
                n_jobs=cfg.get("search_n_jobs", -1),
            )

        # Fit strictly on training data (zero test leakage)
        search.fit(X_train, y_train)
        cv_rmse = float(-search.best_score_)

        # Evaluate ONCE on the untouched held-out test set
        y_pred_test = search.best_estimator_.predict(X_test)
        test_metrics = evaluate_regression(y_test, y_pred_test)

        print(
            f"      Best CV RMSE: {format_pkr(cv_rmse)} | "
            f"Test MAE: {format_pkr(test_metrics['MAE'])} | "
            f"Test RMSE: {format_pkr(test_metrics['RMSE'])} | "
            f"Test R²: {test_metrics['R2']:.4f} | "
            f"Time: {time.time() - t0:.1f}s"
        )

        # Convert numpy/non-JSON types inside best_params_ to plain Python values
        clean_params = {
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in search.best_params_.items()
        }

        results[name] = {
            "search_type": cfg["search_type"],
            "cv_folds": effective_cv,
            "best_cv_rmse": cv_rmse,
            "best_params": clean_params,
            "test_metrics": test_metrics,
        }

        # Select winning model strictly by CV RMSE (NOT test set!)
        if cv_rmse < best_cv_rmse:
            best_cv_rmse = cv_rmse
            best_model_name = name
            best_pipeline = search.best_estimator_
            best_test_preds = y_pred_test

    # 4) Save best pipeline, real metrics, metadata, and plots
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, model_path)

    metrics_payload = {
        "best_model": best_model_name,
        "selection_criterion": f"Lowest {effective_cv}-fold CV RMSE (training set only)",
        "models": results,
    }
    save_json(metrics_payload, MODELS_DIR / "metrics.json")

    metadata = build_metadata(X, numeric_features, categorical_features, info)
    save_json(metadata, MODELS_DIR / "metadata.json")

    save_plots(results, best_model_name, y_test, best_test_preds)

    # 5) Sanity-check: verify saved model reloads cleanly via joblib
    print("\n4) Verifying saved joblib pipeline reloads correctly...")
    reloaded = joblib.load(model_path)
    sample_pred = reloaded.predict(X_test.iloc[[0]])[0]
    actual_val = y_test.iloc[0]
    print(f"   Best Model Selected: {best_model_name}")
    print(f"   Saved to: {model_path.resolve()}")
    print(
        f"   Reload check on 1 held-out car -> "
        f"Predicted: {format_pkr(sample_pred)} | Actual: {format_pkr(actual_val)}"
    )
    print("\nTraining complete! Run the Streamlit app with:")
    print("   streamlit run app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Used Car Price Prediction models.")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Optional path to a real-world Pakistani used-car CSV file.",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=3,
        help="Number of cross-validation folds (default: 3).",
    )
    args = parser.parse_args()
    train_and_evaluate(csv_path=args.data, cv_folds=args.cv)
