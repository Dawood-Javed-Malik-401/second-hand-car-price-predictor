"""
Web Backend — Used Car Price Prediction System (PKR)

Run locally:
    python server.py

Serves the bespoke automotive valuation web interface (`web/`) backed 100% by
the real trained Scikit-learn Pipeline (`models/best_model.joblib`), real
held-out evaluation metrics (`models/metrics.json`), and real dataset metadata
(`models/metadata.json`). Zero synthetic data or hardcoded predictions.
"""

from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from src.utils import format_pkr, format_pkr_lacs_crores, load_json


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"
WEB_DIR = BASE_DIR / "public"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

app = Flask(__name__, static_folder=None)

_MODEL = None
_METRICS: dict[str, Any] = {}
_METADATA: dict[str, Any] = {}
_BRAND_MODELS: dict[str, list[str]] = {}


def _build_brand_models(metadata: dict[str, Any]) -> dict[str, list[str]]:
    """Build real Brand -> Models mapping from the dataset CSV if available."""
    if "brand_models" in metadata and isinstance(metadata["brand_models"], dict):
        return metadata["brand_models"]

    valid_brands = set(metadata.get("category_options", {}).get("brand", []))
    valid_models = set(metadata.get("category_options", {}).get("model", []))

    csv_candidates = [
        BASE_DIR / metadata.get("dataset_info", {}).get("csv_path", "pakwheels.csv"),
        BASE_DIR / "pakwheels.csv",
        BASE_DIR / "data" / "raw" / "pakwheels.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if not csv_path:
        return {}

    try:
        df = pd.read_csv(csv_path, usecols=lambda c: c.strip().lower() in {"title", "brand", "model"})
        cols = {c.strip().lower(): c for c in df.columns}
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        if "brand" in cols and "model" in cols:
            pairs = zip(df[cols["brand"]].dropna(), df[cols["model"]].dropna())
            for b, m in pairs:
                bs, ms = str(b).strip().title(), str(m).strip().title()
                if (not valid_brands or bs in valid_brands) and (not valid_models or ms in valid_models):
                    counts[bs][ms] += 1
        elif "title" in cols:
            for title in df[cols["title"]].dropna().astype(str):
                parts = title.strip().split()
                if len(parts) >= 2:
                    bs, ms = parts[0].title(), parts[1].title()
                    if (not valid_brands or bs in valid_brands) and (not valid_models or ms in valid_models):
                        counts[bs][ms] += 1

        return {
            brand: [m for m, _ in sorted(m_counts.items(), key=lambda x: (-x[1], x[0]))]
            for brand, m_counts in counts.items()
            if m_counts
        }
    except Exception:
        return {}


def _ensure_loaded() -> None:
    global _MODEL, _METRICS, _METADATA, _BRAND_MODELS
    if _MODEL is None:
        if not (MODEL_PATH.exists() and METRICS_PATH.exists() and METADATA_PATH.exists()):
            raise RuntimeError(
                "Trained artifacts not found in models/. Run `python -m src.train` first."
            )
        _MODEL = joblib.load(MODEL_PATH)
        _METRICS = load_json(METRICS_PATH)
        _METADATA = load_json(METADATA_PATH)
        _BRAND_MODELS = _build_brand_models(_METADATA)


@app.get("/api/bootstrap")
def get_bootstrap():
    """Return real model metrics, dataset stats, valid dropdown options, and Brand -> Models map."""
    _ensure_loaded()
    best_name = _METRICS["best_model"]
    best_model_info = _METRICS["models"][best_name]
    return jsonify(
        {
            "best_model": best_name,
            "selection_criterion": _METRICS.get("selection_criterion", ""),
            "best_metrics": best_model_info["test_metrics"],
            "best_cv_rmse": best_model_info["best_cv_rmse"],
            "models": _METRICS["models"],
            "dataset_info": _METADATA["dataset_info"],
            "numeric_features": _METADATA["numeric_features"],
            "categorical_features": _METADATA["categorical_features"],
            "numeric_stats": _METADATA["numeric_stats"],
            "category_options": _METADATA["category_options"],
            "brand_models": _BRAND_MODELS,
        }
    )


@app.post("/api/predict")
def predict_price():
    """Run live inference on the reloaded joblib Pipeline + real sensitivity curves."""
    _ensure_loaded()
    payload = request.get_json(silent=True) or {}
    feature_order = _METADATA["numeric_features"] + _METADATA["categorical_features"]

    try:
        row = {}
        for col in feature_order:
            if col not in payload:
                raise ValueError(f"Missing required field: {col}")
            row[col] = float(payload[col]) if col in _METADATA["numeric_features"] else str(payload[col])

        input_df = pd.DataFrame([row])
        pred = float(max(0.0, _MODEL.predict(input_df)[0]))

        best_name = _METRICS["best_model"]
        test_mae = float(_METRICS["models"][best_name]["test_metrics"]["MAE"])
        low_pkr = max(50_000.0, pred - test_mae)
        high_pkr = pred + test_mae

        # Real mileage sensitivity curve predicted live by the same Pipeline
        mileage_points = [15_000, 45_000, 80_000, 125_000, 175_000, 240_000]
        curve_rows = [dict(row, mileage=float(km)) for km in mileage_points]
        curve_preds = _MODEL.predict(pd.DataFrame(curve_rows))
        mileage_curve = [
            {
                "mileage": km,
                "label": f"{km // 1000}k km",
                "price_pkr": float(max(0.0, p)),
                "price_lacs": round(float(max(0.0, p)) / 100_000, 2),
            }
            for km, p in zip(mileage_points, curve_preds)
        ]

        return jsonify(
            {
                "predicted_pkr": round(pred),
                "formatted_pkr": format_pkr(pred),
                "pakistani_units": format_pkr_lacs_crores(pred),
                "test_mae_pkr": round(test_mae),
                "range_low_pkr": round(low_pkr),
                "range_high_pkr": round(high_pkr),
                "range_low_units": format_pkr_lacs_crores(low_pkr),
                "range_high_units": format_pkr_lacs_crores(high_pkr),
                "model_used": best_name,
                "mileage_curve": mileage_curve,
            }
        )
    except Exception as exc:
        return jsonify({"detail": f"Prediction error: {exc}"}), 400


@app.get("/")
@app.get("/api/index.py")
def serve_index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/styles.css")
def serve_css():
    return send_from_directory(WEB_DIR, "styles.css", mimetype="text/css")


@app.get("/app.js")
def serve_js():
    return send_from_directory(WEB_DIR, "app.js", mimetype="application/javascript")


@app.get("/assets/<path:filename>")
def serve_assets(filename: str):
    return send_from_directory(WEB_DIR / "assets", filename)


@app.get("/figures/<path:filename>")
def serve_figures(filename: str):
    return send_from_directory(FIGURES_DIR, filename)


if __name__ == "__main__":
    _ensure_loaded()
    print("PakVal server running at http://127.0.0.1:8000")
    app.run(host="127.0.0.1", port=8000, debug=False)
