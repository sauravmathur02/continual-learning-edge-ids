"""FastAPI REST Service for Continual Learning Edge Intrusion Detection."""

import sys
import logging
from pathlib import Path
from typing import Optional
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.edge.config import BENCHMARK_CLASSES
from src.edge.schemas import (
    HealthResponse,
    ModelInfoResponse,
    SinglePredictRequest,
    SinglePredictResponse,
    BatchPredictResponse,
    MetricsResponse,
)
from src.edge.inference import (
    engine,
    CheckpointNotFoundError,
    CheckpointIntegrityError,
    FeatureValidationError,
)
from src.edge.metrics import global_metrics
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.API")

app = FastAPI(
    title="Continual Learning Edge IDS Inference API",
    description="High-throughput REST API for adaptive edge network intrusion detection with Elastic Weight Consolidation.",
    version="1.0.0",
)

# CORS middleware for local UI development and testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# --- Custom Exception Handlers (Prevent Path/Traceback Leakage) ---

@app.exception_handler(CheckpointNotFoundError)
async def checkpoint_not_found_handler(request, exc):
    global_metrics.record_failure()
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"detail": str(exc), "error_type": "CheckpointNotFound"},
    )


@app.exception_handler(CheckpointIntegrityError)
async def checkpoint_integrity_handler(request, exc):
    global_metrics.record_failure()
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Checkpoint integrity verification failed.", "error_type": "CheckpointIntegrityError"},
    )


@app.exception_handler(FeatureValidationError)
async def feature_validation_handler(request, exc):
    global_metrics.record_failure()
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": str(exc), "error_type": "FeatureValidationError"},
    )


# --- API Routes ---

@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def get_health():
    """Returns application health, PyTorch runtime device, and active checkpoint."""
    try:
        active_id = engine.default_checkpoint_id
        meta = engine.get_checkpoint_meta(active_id)
        return HealthResponse(
            status="healthy",
            ready=True,
            torch_version=torch.__version__,
            device=str(engine.device),
            active_checkpoint_id=active_id,
            feature_configuration=meta["config"],
            input_dimension=meta["input_dim"],
        )
    except Exception as e:
        logger.error(f"Health check failure: {e}")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy", "ready": False, "detail": "Engine failed health check."},
        )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model Registry"])
async def get_model_info(checkpoint_id: Optional[str] = Query(None, description="Optional registered checkpoint ID")):
    """Returns verified metadata and cryptographic provenance for a registered model checkpoint."""
    try:
        canon_id = engine.resolve_checkpoint_id(checkpoint_id)
        meta = engine.get_checkpoint_meta(canon_id)

        prep_meta = engine.preprocessor_meta.get(f"preprocessor_{meta['input_dim']}", {})
        prep_filename = f"preprocessor_{meta['input_dim']}_features.joblib"
        prep_sha = prep_meta.get("sha256", "verified_on_disk")

        return ModelInfoResponse(
            checkpoint_id=canon_id,
            model_strategy=meta["strategy"],
            seed=meta["seed"],
            feature_configuration=meta["config"],
            input_dimension=meta["input_dim"],
            model_architecture="IDSNet (PyTorch MLP, LayerNorm, ReLU, Dropout 0.2)",
            parameter_count=meta["num_parameters"],
            ewc_lambda=meta["lambda_reg"] if meta["strategy"] == "ewc" else None,
            checkpoint_sha256=meta["sha256"],
            preprocessor_filename=prep_filename,
            preprocessor_sha256=prep_sha,
            inference_device=str(engine.device),
            supported_classes=BENCHMARK_CLASSES,
        )
    except CheckpointNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        logger.error(f"Model info retrieval error: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to retrieve model info.")


@app.get("/checkpoints", tags=["Model Registry"])
async def list_checkpoints():
    """Returns list of all registered continual learning checkpoints with metadata."""
    checkpoints = []
    for canon_id, meta in engine.registry_by_id.items():
        item = dict(meta)
        item["checkpoint_id"] = canon_id
        checkpoints.append(item)
    return {
        "total": len(checkpoints),
        "default_checkpoint_id": engine.default_checkpoint_id,
        "checkpoints": checkpoints,
    }


@app.post("/predict", response_model=SinglePredictResponse, tags=["Inference"])
async def predict_single_flow(request: SinglePredictRequest):
    """Classifies a single network flow vector into one of the 6 benchmark intrusion classes."""
    try:
        pred_class, pred_idx, probs, latency_ms, canon_id, dev = engine.predict_single(
            features=request.features,
            checkpoint_id=request.checkpoint_id,
        )
        global_metrics.record_success(
            num_flows=1,
            latency_ms=latency_ms,
            class_counts={pred_class: 1},
            is_batch=False,
        )
        return SinglePredictResponse(
            checkpoint_id=canon_id,
            predicted_class=pred_class,
            predicted_class_index=pred_idx,
            class_probabilities=probs,
            latency_ms=latency_ms,
            device=dev,
        )
    except FeatureValidationError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except CheckpointNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        global_metrics.record_failure()
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Inference execution failed.")


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
async def predict_batch_flows(
    file: UploadFile = File(..., description="CIC-IDS2017-compatible network flow CSV file"),
    checkpoint_id: Optional[str] = Form(None, description="Optional registered checkpoint identifier"),
):
    """Executes high-throughput batch classification on an uploaded network traffic CSV."""
    if not file.filename.endswith(".csv"):
        global_metrics.record_failure()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file must be a .csv file.")

    try:
        csv_bytes = await file.read()
    except Exception as e:
        global_metrics.record_failure()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Failed to read file: {e}")

    try:
        batch_summary, total_latency_ms, canon_id, dev = engine.predict_batch_csv(
            csv_file_bytes=csv_bytes,
            checkpoint_id=checkpoint_id,
        )
        global_metrics.record_success(
            num_flows=batch_summary["total_flows"],
            latency_ms=total_latency_ms,
            class_counts=batch_summary["predicted_class_distribution"],
            is_batch=True,
        )
        return BatchPredictResponse(**batch_summary)
    except FeatureValidationError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except CheckpointNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        global_metrics.record_failure()
        if "exceeds limit" in str(e):
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(e))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        global_metrics.record_failure()
        logger.error(f"Batch prediction failure: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Batch inference failed.")


@app.get("/metrics", response_model=MetricsResponse, tags=["Monitoring"])
async def get_metrics():
    """Returns thread-safe in-memory process-local operational metrics and latency percentiles."""
    return global_metrics.get_metrics()


# Mount production React build if dist exists
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

if FRONTEND_DIST.exists():
    from fastapi.responses import RedirectResponse

    @app.get("/", include_in_schema=False)
    async def root_redirect():
        return RedirectResponse(url="/ui")

    @app.get("/ui", include_in_schema=False)
    @app.get("/ui/", include_in_schema=False)
    @app.get("/ui/{full_path:path}", include_in_schema=False)
    async def serve_ui(full_path: str = ""):
        index_file = FRONTEND_DIST / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frontend index not found")


