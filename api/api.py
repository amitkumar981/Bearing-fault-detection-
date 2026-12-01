from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

# This file is stored in <project_root>/api/api.py.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

# Make the existing source package importable when Uvicorn is started from
# the project root with "api.api:app".
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from inference import predict_mat_bytes  # noqa: E402


PARAMS_PATH = PROJECT_ROOT / "params.yaml"
MAX_UPLOAD_BYTES = 256 * 1024 * 1024


def load_params() -> Dict[str, Any]:
    """Load project params.yaml."""
    if not PARAMS_PATH.is_file():
        raise FileNotFoundError(f"Configuration file not found: {PARAMS_PATH}")

    with PARAMS_PATH.open("r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    if not isinstance(params, dict):
        raise ValueError("params.yaml must contain a YAML mapping.")
    return params


def validate_fitted_model(model: Any) -> None:
    """Confirm the saved artifact is a fitted binary classifier."""
    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(model)

    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model must implement predict_proba().")

    classes = set(np.asarray(model.classes_).tolist())
    if not {0, 1}.issubset(classes):
        raise ValueError(
            "The saved model must contain class 0=healthy and class 1=faulty."
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load configuration and fitted model once when the API starts."""
    app.state.params = None
    app.state.model = None
    app.state.model_error = None
    app.state.threshold = 0.5

    try:
        params = load_params()
        artifact_path = PROJECT_ROOT / params["paths"]["model_artifact"]

        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Fitted model artifact not found: {artifact_path}. "
                "Run the model_training stage first."
            )

        model = joblib.load(artifact_path)
        validate_fitted_model(model)

        app.state.params = params
        app.state.model = model
        app.state.threshold = float(
            params.get("evaluation", {}).get("threshold", 0.5)
        )

    except Exception as exc:
        # Keep the service and its diagnostic endpoints available. Inference
        # endpoints will return HTTP 503 with this startup error.
        app.state.model_error = f"{type(exc).__name__}: {exc}"

    yield


app = FastAPI(
    title="Paderborn Bearing Fault Detection API",
    description=(
        "End-to-end MAT inference: metadata lookup, signal loading, windowing, "
        "time/frequency features, envelope ratios and fitted-model prediction."
    ),
    version="2.1.0",
    lifespan=lifespan,
)


class WindowPrediction(BaseModel):
    window_no: int
    start_time_s: float
    end_time_s: float
    predicted_class: int
    predicted_label: str
    fault_probability: float


class MatPredictionResponse(BaseModel):
    recording_id: str
    filename: str
    bearing_id: Optional[str] = None
    speed_setting_rpm: float
    sampling_rate_hz: float
    channel: str
    input_samples: int
    input_windows: int
    scored_windows: int
    windows_excluded_by_envelope_guard: int
    recording_mean_fault_probability: float
    recording_predicted_class: int
    recording_predicted_label: str
    decision_threshold: float
    aggregation_rule: str
    window_predictions: List[WindowPrediction]


@app.get("/", tags=["General"])
def root() -> Dict[str, str]:
    """Basic service information."""
    return {
        "service": "Paderborn Bearing Fault Detection API",
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model-info",
        "prediction": "POST /predict/mat",
    }


@app.get("/health", tags=["General"])
def health() -> Dict[str, str]:
    """Check API and fitted-model readiness."""
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "reason": app.state.model_error or "Model is not loaded.",
            },
        )
    return {"status": "ready", "model": "loaded"}


@app.get("/model-info", tags=["General"])
def model_info() -> Dict[str, Any]:
    """Return model configuration and input-signal settings."""
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail=app.state.model_error or "Model is not loaded.",
        )

    params = app.state.params
    return {
        "model_name": params["model"]["name"],
        "features": params["model"]["features"],
        "sampling_rate_hz": params["preprocessing"]["fs_hz"],
        "window_seconds": params["preprocessing"]["window_seconds"],
        "channel": params["data"]["channel"],
        "rpm_source": "metadata/recording_registry.csv",
        "decision_threshold": app.state.threshold,
        "class_mapping": {"0": "healthy", "1": "faulty"},
    }


@app.post(
    "/predict/mat",
    response_model=MatPredictionResponse,
    tags=["Inference"],
)
async def predict_mat(file: UploadFile = File(...)) -> MatPredictionResponse:
    """Upload a Paderborn MAT file and return window and recording predictions."""
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "reason": app.state.model_error or "Model is not loaded.",
            },
        )

    filename = file.filename or ""
    if not filename.lower().endswith(".mat"):
        raise HTTPException(
            status_code=415,
            detail="Only Paderborn MATLAB .mat files are supported.",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Uploaded file exceeds the 256 MB limit.",
        )

    try:
        result = predict_mat_bytes(
            file_bytes=content,
            filename=filename,
            project_root=PROJECT_ROOT,
            params=app.state.params,
            model=app.state.model,
            threshold=app.state.threshold,
        )
        return MatPredictionResponse(**result)

    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {type(exc).__name__}: {exc}",
        ) from exc
    finally:
        await file.close()