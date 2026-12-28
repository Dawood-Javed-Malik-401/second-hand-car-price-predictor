"""
FastAPI Backend — Used Car Price Prediction System (PKR)

Run locally:
    python server.py
  or:
    uvicorn server:app --reload --port 8000

Serves the bespoke automotive valuation web interface (`public/`) backed 100% by
the real trained Scikit-learn Pipeline (`models/best_model.joblib`), real
held-out evaluation metrics (`models/metrics.json`), and real dataset metadata
(`models/metadata.json`). Zero synthetic data or hardcoded predictions.
"""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.utils import format_pkr, format_pkr_lacs_crores, load_json


BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"
FIGURES_DIR = BASE_DIR / "reports" / "figures"


def _resolve_models_dir() -> Path:
    """Find models/ across local dev and Vercel serverless /var/task layouts."""
    candidates = [
        BASE_DIR / "models",
        Path.cwd() / "models",
        Path("/var/task/models"),
    ]
    for path in candidates:
        if (path / "metrics.json").exists() and (path / "metadata.json").exists():
            return path
    return BASE_DIR / "models"


app = FastAPI(
    title="PakVal — Used Car Price Prediction API (PKR)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_MODEL = None
_METRICS: dict[str, Any] = {}
_METADATA: dict[str, Any] = {}


def _ensure_json_loaded() -> None:
    """Load metrics.json and metadata.json only (fast, no joblib needed)."""
    global _METRICS, _METADATA
    if _METRICS and _METADATA:
        return
    models_dir = _resolve_models_dir()
    metrics_path = models_dir / "metrics.json"
    metadata_path = models_dir / "metadata.json"
    if not (metrics_path.exists() and metadata_path.exists()):
        raise RuntimeError(
            f"Metadata files not found in {models_dir}. Run `python -m src.train` first."
        )
    _METRICS = load_json(metrics_path)
    _METADATA = load_json(metadata_path)


def _ensure_model_loaded() -> None:
    """Lazily load the trained Scikit-learn Pipeline from models/best_model.joblib."""
    global _MODEL
    _ensure_json_loaded()
    if _MODEL is not None:
        return
    models_dir = _resolve_models_dir()
    model_path = models_dir / "best_model.joblib"
    if not model_path.exists():
        raise RuntimeError(
            f"Trained model not found at {model_path}. Run `python -m src.train` first."
        )
    _MODEL = joblib.load(model_path)


class PredictRequest(BaseModel):
    model_year: float
    mileage: float
    engine_cc: float
    brand: str
    model: str
    fuel_type: str
    transmission: str
    city: str
    body_type: str
    color: str
    assembly: str
    paint_condition: str


@app.get("/api/bootstrap")
def get_bootstrap() -> dict[str, Any]:
    """Return real model metrics, dataset stats, dropdown options, and Brand -> Models map."""
    try:
        _ensure_json_loaded()
        best_name = _METRICS["best_model"]
        best_model_info = _METRICS["models"][best_name]
        return {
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
            "brand_models": _METADATA.get("brand_models", {}),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Bootstrap error: {exc}") from exc


@app.post("/api/predict")
def predict_price(req: PredictRequest) -> dict[str, Any]:
    """Run live inference on the reloaded joblib Pipeline + real mileage sensitivity curve."""
    try:
        _ensure_model_loaded()
        payload = req.model_dump()
        feature_order = _METADATA["numeric_features"] + _METADATA["categorical_features"]
        row = {col: payload[col] for col in feature_order}

        input_df = pd.DataFrame([row])
        pred = float(max(0.0, _MODEL.predict(input_df)[0]))

        best_name = _METRICS["best_model"]
        test_mae = float(_METRICS["models"][best_name]["test_metrics"]["MAE"])
        low_pkr = max(50_000.0, pred - test_mae)
        high_pkr = pred + test_mae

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

        return {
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
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc


if (PUBLIC_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(PUBLIC_DIR / "assets")), name="assets")

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


@app.get("/")
def serve_index():
    return FileResponse(PUBLIC_DIR / "index.html")


@app.get("/styles.css")
def serve_css():
    return FileResponse(PUBLIC_DIR / "styles.css", media_type="text/css")


@app.get("/app.js")
def serve_js():
    return FileResponse(PUBLIC_DIR / "app.js", media_type="application/javascript")


if __name__ == "__main__":
    import uvicorn

    _ensure_model_loaded()
    print("PakVal FastAPI server running at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
