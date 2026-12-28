"""
Streamlit Web Application — Used Car Price Prediction System (PKR)

Run locally:
    streamlit run app.py

This app strictly uses the real trained Scikit-learn Pipeline saved at:
    models/best_model.joblib
It NEVER displays hardcoded predictions or fake metrics.
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.utils import format_pkr, format_pkr_lacs_crores, load_json


MODEL_PATH = Path("models/best_model.joblib")
METRICS_PATH = Path("models/metrics.json")
METADATA_PATH = Path("models/metadata.json")
FIGURES_DIR = Path("reports/figures")


LABEL_MAP = {
    "model_year": "Model Year",
    "mileage": "Mileage (km)",
    "engine_cc": "Engine Capacity (cc)",
    "brand": "Brand / Make",
    "model": "Car Model",
    "fuel_type": "Fuel Type",
    "transmission": "Transmission",
    "city": "City",
    "body_type": "Body Type",
    "color": "Color",
    "assembly": "Assembly (Local / Imported)",
    "paint_condition": "Paint Condition",
}


st.set_page_config(
    page_title="Used Car Price Predictor (PKR)",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    """Load the saved joblib Pipeline, metrics, and metadata."""
    model = joblib.load(MODEL_PATH)
    metrics = load_json(METRICS_PATH)
    metadata = load_json(METADATA_PATH)
    return model, metrics, metadata


st.title("🚗 Used Car Price Prediction System (PKR)")
st.caption(
    "BS Artificial Intelligence Project · End-to-End Scikit-learn Pipeline · "
    "Cross-Validated Hyperparameter Tuning · Held-Out Evaluation"
)

if not (MODEL_PATH.exists() and METRICS_PATH.exists() and METADATA_PATH.exists()):
    st.warning("No trained model found yet.")
    st.markdown(
        """
        ### How to train with real-world data (no fake data is used)
        1. Download a real Pakistani used-car CSV dataset (e.g., PakWheels dataset from Kaggle).
        2. Save the CSV inside `data/raw/` (e.g., `data/raw/pakistani_used_cars.csv`).
        3. Run the training script in your terminal:
           ```bash
           python -m src.train
           ```
        4. Refresh this page to make predictions and inspect real evaluation metrics.

        *(You can also run the same tuning trials on Databricks using `notebooks/databricks_trials.py`.)*
        """
    )
    st.stop()


model, metrics_data, metadata = load_artifacts()
best_model_name = metrics_data["best_model"]
numeric_features = metadata["numeric_features"]
categorical_features = metadata["categorical_features"]
numeric_stats = metadata["numeric_stats"]
category_options = metadata["category_options"]
dataset_info = metadata["dataset_info"]

tab_predict, tab_metrics, tab_about = st.tabs(
    ["Price Predictor", "Model Performance", "Project & Viva Guide"]
)

# ---------------------------------------------------------------------------
# TAB 1: Price Predictor
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Enter Vehicle Details")
    st.write(
        f"Predictions are generated live by the saved **`{best_model_name}`** "
        "Scikit-learn `Pipeline` (`models/best_model.joblib`)."
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        user_input = {}

        # Numeric inputs populated from real dataset bounds
        for idx, col in enumerate(numeric_features):
            stats = numeric_stats[col]
            label = LABEL_MAP.get(col, col.replace("_", " ").title())
            target_col = col1 if idx % 2 == 0 else col2

            min_val = int(stats["min"])
            max_val = int(stats["max"])
            default_val = int(stats["median"])
            step = 1 if col == "model_year" else 500 if col == "mileage" else 100

            with target_col:
                user_input[col] = st.number_input(
                    label,
                    min_value=min_val,
                    max_value=max_val,
                    value=default_val,
                    step=step,
                )

        # Categorical inputs populated from real dataset categories
        for idx, col in enumerate(categorical_features):
            options = category_options.get(col, [])
            label = LABEL_MAP.get(col, col.replace("_", " ").title())
            target_col = col2 if idx % 2 == 0 else col1

            with target_col:
                user_input[col] = st.selectbox(label, options=options)

        submitted = st.form_submit_button("Predict Price (PKR)", type="primary")

    if submitted:
        input_df = pd.DataFrame([user_input])
        try:
            predicted_price = float(model.predict(input_df)[0])
            predicted_price = max(0.0, predicted_price)

            st.success("Prediction Complete")
            m1, m2 = st.columns(2)
            m1.metric("Estimated Price (PKR)", format_pkr(predicted_price))
            m2.metric("Pakistani Units", format_pkr_lacs_crores(predicted_price))

            with st.expander("View exact input row sent to Pipeline.predict()"):
                st.dataframe(input_df, use_container_width=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    if dataset_info.get("paint_condition_source") == "not_available":
        st.info(
            "Note: Your current CSV did not contain a `paint_condition` column or "
            "description text. No fake paint condition values were generated."
        )

# ---------------------------------------------------------------------------
# TAB 2: Model Performance
# ---------------------------------------------------------------------------
with tab_metrics:
    st.subheader("Held-Out Test Set Evaluation (20% Unseen Data)")
    st.write(
        f"**Best Model Selected:** `{best_model_name}`  \n"
        f"**Selection Criterion:** {metrics_data.get('selection_criterion', 'Lowest CV RMSE')}"
    )

    rows = []
    for name, info in metrics_data["models"].items():
        tm = info["test_metrics"]
        rows.append(
            {
                "Model": name,
                "Search": info["search_type"].upper(),
                "CV RMSE (PKR)": round(info["best_cv_rmse"]),
                "Test MAE (PKR)": round(tm["MAE"]),
                "Test RMSE (PKR)": round(tm["RMSE"]),
                "Test R²": round(tm["R2"], 4),
                "Best Hyperparameters": str(info["best_params"]),
            }
        )

    results_df = pd.DataFrame(rows).sort_values("CV RMSE (PKR)")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.subheader("Evaluation Plots")
    comp_plot = FIGURES_DIR / "model_comparison.png"
    avp_plot = FIGURES_DIR / "actual_vs_predicted.png"
    res_plot = FIGURES_DIR / "residuals.png"

    if comp_plot.exists():
        st.image(str(comp_plot), caption="Model Comparison (RMSE & R²)", use_container_width=True)

    p1, p2 = st.columns(2)
    if avp_plot.exists():
        with p1:
            st.image(str(avp_plot), caption="Actual vs Predicted Prices", use_container_width=True)
    if res_plot.exists():
        with p2:
            st.image(str(res_plot), caption="Residuals Plot", use_container_width=True)


with tab_about:
    st.subheader("Dataset Summary")
    st.write(f"- **Source CSV:** `{dataset_info['csv_path']}`")
    st.write(
        f"- **Rows:** `{dataset_info['original_rows']}` raw → "
        f"`{dataset_info['cleaned_rows']}` cleaned (`{dataset_info['dropped_rows']}` dropped)"
    )
    st.write(
        f"- **Price Range:** {format_pkr(dataset_info['price_min_pkr'])} "
        f"to {format_pkr(dataset_info['price_max_pkr'])} "
        f"(Median: {format_pkr(dataset_info['price_median_pkr'])})"
    )
    st.write(f"- **Numeric Features:** `{numeric_features}`")
    st.write(f"- **Categorical Features:** `{categorical_features}`")
    st.write(f"- **`paint_condition` Source:** `{dataset_info['paint_condition_source']}`")

    st.subheader("ML Pipeline Design (Zero Data Leakage)")
    cv_folds_used = next(iter(metrics_data["models"].values()), {}).get("cv_folds", 3)
    st.markdown(
        f"""
        1. **Split First:** `train_test_split(test_size=0.20, random_state=42)` separates the held-out test set *before* any imputation, scaling, or encoding.
        2. **`ColumnTransformer` Inside `Pipeline`:**
           - **Numerical columns:** `SimpleImputer(strategy="median")` + `StandardScaler()` *(applied for Ridge & Lasso; skipped for tree models Random Forest & Gradient Boosting)*.
           - **Categorical columns:** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`, with `paint_condition` using `SimpleImputer(strategy="constant", fill_value="Not Specified")`.
        3. **Cross-Validated Tuning:** {cv_folds_used}-fold `GridSearchCV` (Ridge, Lasso) and `RandomizedSearchCV` (Random Forest, Gradient Boosting) run strictly on the training set.
        4. **Model Selection:** Best model is chosen by **lowest {cv_folds_used}-fold CV RMSE**, never by peeking at the test set.
        5. **Held-Out Evaluation:** Reported once on the untouched test set using **MAE, RMSE, and R²**.
        6. **Persistence:** Full `Pipeline` saved with `joblib` to `models/best_model.joblib` and reloaded directly in Streamlit.
        7. **Databricks Trials:** All 4 models can also be run and tracked in **Databricks MLflow** via `notebooks/databricks_trials.py`.
        """
    )
