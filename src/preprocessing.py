"""
Scikit-learn preprocessing pipeline using ColumnTransformer.

Why this matters (for your viva):
- SimpleImputer handles missing values inside the pipeline (no data leakage).
- OneHotEncoder(handle_unknown="ignore") converts categories into binary columns
  and safely handles unseen categories at prediction time.
- StandardScaler scales numerical features for linear regularized models
  (Ridge and Lasso). Tree-based models (Random Forest, Gradient Boosting) do NOT
  require scaling because they split on thresholds.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """
    Build a ColumnTransformer for numerical and categorical features.

    Parameters
    ----------
    numeric_features : list[str]
        Numerical columns (e.g., model_year, mileage, engine_cc).
    categorical_features : list[str]
        Categorical columns (e.g., brand, model, fuel_type, transmission, paint_condition).
    scale_numeric : bool, default=True
        If True, adds StandardScaler() to the numeric pipeline (recommended for Ridge/Lasso).
        If False, skips scaling (appropriate for Random Forest / Gradient Boosting).
    """
    transformers = []

    if numeric_features:
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps=num_steps), numeric_features))

    if categorical_features:
        # Handle paint_condition separately with "Not Specified" so unmentioned
        # listings are NOT wrongly imputed as the most frequent paint label.
        paint_cols = [c for c in categorical_features if c == "paint_condition"]
        other_cat_cols = [c for c in categorical_features if c != "paint_condition"]

        if other_cat_cols:
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
                ]
            )
            transformers.append(("cat", cat_pipeline, other_cat_cols))

        if paint_cols:
            paint_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Not Specified")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
                ]
            )
            transformers.append(("paint", paint_pipeline, paint_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
