"""
Data loading and basic cleaning for real-world Pakistani used-car datasets.

IMPORTANT:
- This script NEVER generates synthetic or random data.
- Place your real CSV file (e.g. from Kaggle / PakWheels) inside: data/raw/
- Only basic stateless cleaning happens here (parsing PKR text, dropping invalid
  target rows, dropping duplicates and ID/URL columns).
- Imputing, scaling, and encoding happen strictly INSIDE the Scikit-learn
  Pipeline after train_test_split() to prevent data leakage.
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd


# Common column-name variations found across PakWheels / Kaggle CSV datasets.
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
        "paint_condition",
        "body_condition",
        "exterior_condition",
        "paint",
        "condition",
        "car_condition",
    ],
    "description": ["description", "comments", "seller_comments", "details", "ad_description"],
}

NUMERIC_CANDIDATES = ["model_year", "mileage", "engine_cc"]
CATEGORICAL_CANDIDATES = [
    "brand",
    "model",
    "fuel_type",
    "transmission",
    "city",
    "body_type",
    "color",
    "assembly",
    "paint_condition",
]


def find_raw_csv(raw_dir: str | Path = "data/raw") -> Path:
    """Find the first CSV file inside data/raw/ or the project root."""
    folder = Path(raw_dir)
    if folder.exists():
        csv_files = sorted(folder.glob("*.csv"))
        if csv_files:
            return csv_files[0]

    # Fallback: check project root (e.g., if user dropped pakwheels.csv there)
    root_csvs = sorted(Path(".").glob("*.csv"))
    if root_csvs:
        return root_csvs[0]

    raise FileNotFoundError(
        f"No CSV dataset found in '{folder.resolve()}' or project root.\n"
        "Please download a real-world Pakistani used-car CSV (e.g., PakWheels "
        "dataset from Kaggle) and place it inside data/raw/ before running training."
    )


def parse_pkr_price(value) -> float:
    """
    Convert common Pakistani price strings into numeric PKR.
    Examples:
      'PKR 25.5 lacs' -> 2550000.0
      '1.2 Crore'     -> 12000000.0
      '3,450,000'     -> 3450000.0
      'Call for price'-> np.nan
    """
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
    if number <= 0:
        return np.nan
    return number


def parse_numeric_text(value) -> float:
    """Extract numeric value from strings like '85,000 km' or '1300 cc'."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)

    text = str(value).strip().lower().replace(",", "")
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    return float(match.group(1)) if match else np.nan


def extract_paint_condition_from_text(text) -> str | float:
    """
    Extract explicitly mentioned paint condition from real listing description text.
    Handles negations like 'non accidental' / 'no accident' properly.
    Returns np.nan if not mentioned (never invents fake labels).
    """
    if pd.isna(text):
        return np.nan
    t = str(text).lower()

    # Check negated accidental phrases FIRST so we don't misclassify 'non accidental'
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
            "total genuine",
            "totel genuine",
            "100% genuine",
            "bumper to bumper genuine",
            "b2b genuine",
            "all genuine",
            "full genuine",
            "original paint",
            "orignal paint",
        ]
    ):
        # If seller also mentions partial shower / touchups, classify accurately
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


def extract_brand_model_from_title(df: pd.DataFrame) -> pd.DataFrame:
    """Extract clean brand and model names from a listing 'title' column."""
    if "title" not in df.columns:
        return df

    titles = df["title"].fillna("").astype(str).str.strip()
    parts = titles.str.split()

    if "brand" not in df.columns:
        df["brand"] = parts.apply(lambda p: p[0].title() if len(p) >= 1 else np.nan)
    if "model" not in df.columns:
        df["model"] = parts.apply(lambda p: p[1].title() if len(p) >= 2 else np.nan)
    return df


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename known column aliases to clean, consistent project names."""
    cleaned_map = {col: col.strip().lower().replace(" ", "_") for col in df.columns}
    df = df.rename(columns=cleaned_map)

    rename_dict = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            normalized_alias = alias.strip().lower().replace(" ", "_")
            if normalized_alias in df.columns and normalized_alias not in rename_dict:
                rename_dict[normalized_alias] = canonical
                break

    if rename_dict:
        df = df.rename(columns=rename_dict)
    return df


def load_and_clean_data(csv_path: str | Path | None = None):
    """
    Load real CSV data, standardize columns, clean target prices (PKR),
    and return:
      X (DataFrame), y (Series), numeric_features (list), categorical_features (list), info (dict)
    """
    path = Path(csv_path) if csv_path else find_raw_csv()
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path.resolve()}")

    raw_df = pd.read_csv(path)
    original_rows = len(raw_df)

    df = _standardize_columns(raw_df.copy())

    if "price" not in df.columns:
        raise ValueError(
            "Could not find a target 'price' column in your CSV.\n"
            f"Found columns: {list(raw_df.columns)}"
        )

    # Parse target price into numeric PKR
    df["price"] = df["price"].apply(parse_pkr_price)

    # Drop duplicate listings and rows with invalid/missing price
    dedup_subset = [c for c in ["title", "model_year", "price", "mileage", "registered_in"] if c in df.columns]
    df = df.drop_duplicates(subset=dedup_subset if dedup_subset else None)
    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0]

    # Extract brand and model from 'title' if missing
    df = extract_brand_model_from_title(df)

    # Parse numeric features if present
    for col in NUMERIC_CANDIDATES:
        if col in df.columns:
            df[col] = df[col].apply(parse_numeric_text)

    # Clean obvious impossible year / mileage / engine values
    if "model_year" in df.columns:
        df.loc[(df["model_year"] < 1950) | (df["model_year"] > 2030), "model_year"] = np.nan
    if "mileage" in df.columns:
        df.loc[(df["mileage"] < 0) | (df["mileage"] > 1_000_000), "mileage"] = np.nan
    if "engine_cc" in df.columns:
        df.loc[(df["engine_cc"] < 100) | (df["engine_cc"] > 10_000), "engine_cc"] = np.nan

    # Remove extreme bad price entries (e.g., typo listings below 50k PKR or above 50 Crore)
    df = df[(df["price"] >= 50_000) & (df["price"] <= 500_000_000)]

    # Handle paint_condition strictly using REAL data
    paint_source = "not_available"
    if "paint_condition" in df.columns:
        df["paint_condition"] = df["paint_condition"].astype(str).str.strip()
        df.loc[df["paint_condition"].isin(["", "nan", "None", "null", "N/A"]), "paint_condition"] = np.nan
        paint_source = "csv_column"
    elif "description" in df.columns:
        extracted = df["description"].apply(extract_paint_condition_from_text)
        if extracted.notna().sum() > 0:
            df["paint_condition"] = extracted
            paint_source = "extracted_from_description"

    # Keep only recognized, non-empty feature columns
    numeric_features = [c for c in NUMERIC_CANDIDATES if c in df.columns and df[c].notna().sum() > 0]
    categorical_features = [
        c for c in CATEGORICAL_CANDIDATES if c in df.columns and df[c].notna().sum() > 0
    ]

    # Clean string whitespace in categorical columns
    for col in categorical_features:
        df[col] = df[col].where(df[col].notna(), np.nan)
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    feature_cols = numeric_features + categorical_features
    if not feature_cols:
        raise ValueError(
            "No usable feature columns matched the expected schema.\n"
            f"Found columns: {list(raw_df.columns)}"
        )

    X = df[feature_cols].copy()
    y = df["price"].astype(float).copy()

    info = {
        "csv_path": str(path),
        "original_rows": int(original_rows),
        "cleaned_rows": int(len(df)),
        "dropped_rows": int(original_rows - len(df)),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "paint_condition_source": paint_source,
        "missing_values": {col: int(X[col].isna().sum()) for col in feature_cols},
        "price_min_pkr": float(y.min()),
        "price_median_pkr": float(y.median()),
        "price_max_pkr": float(y.max()),
    }

    return X, y, numeric_features, categorical_features, info
