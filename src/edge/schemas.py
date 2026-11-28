"""Pydantic Request and Response Schemas for Edge Inference Service."""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, ConfigDict


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = Field(..., description="Service health status ('healthy' or 'unhealthy')")
    ready: bool = Field(..., description="Whether the inference engine is loaded and ready")
    torch_version: str = Field(..., description="Installed PyTorch runtime version")
    device: str = Field(..., description="Active inference device ('cpu' or 'cuda')")
    active_checkpoint_id: str = Field(..., description="Default active checkpoint identifier")
    feature_configuration: str = Field(..., description="'no_port' (76 feats) or 'with_port' (77 feats)")
    input_dimension: int = Field(..., description="Expected input feature dimension")


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str = Field(..., description="Authoritative checkpoint identifier")
    model_strategy: str = Field(..., description="Continual learning strategy ('naive' or 'ewc')")
    seed: int = Field(..., description="Training random seed (42, 123, 999)")
    feature_configuration: str = Field(..., description="'no_port' or 'with_port'")
    input_dimension: int = Field(..., description="Input feature dimension (76 or 77)")
    model_architecture: str = Field(..., description="Neural network architecture description")
    parameter_count: int = Field(..., description="Total trainable model parameters")
    ewc_lambda: Optional[float] = Field(None, description="EWC stiffness parameter (5000.0 for Model B)")
    checkpoint_sha256: str = Field(..., description="Verified SHA-256 digest of model checkpoint")
    preprocessor_filename: str = Field(..., description="Matching frozen preprocessor filename")
    preprocessor_sha256: str = Field(..., description="Matching frozen preprocessor SHA-256 digest")
    inference_device: str = Field(..., description="Inference execution device")
    supported_classes: List[str] = Field(..., description="Ordered 6 benchmark intrusion classes")


class SinglePredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: Optional[str] = Field(
        None,
        description="Optional registered checkpoint identifier. If omitted, uses default model."
    )
    features: Dict[str, Optional[float]] = Field(
        ...,
        description="Dictionary mapping exact feature names to numeric values (or None for imputation)."
    )


class SinglePredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str = Field(..., description="Checkpoint identifier used for prediction")
    predicted_class: str = Field(..., description="Predicted intrusion class name")
    predicted_class_index: int = Field(..., description="Canonical integer class index (0..5)")
    class_probabilities: Dict[str, float] = Field(
        ...,
        description="Softmax probability distribution across all 6 unconstrained classes"
    )
    latency_ms: float = Field(..., description="Total inference latency in milliseconds")
    device: str = Field(..., description="Device on which inference was executed")


class BatchPredictionRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_index: int = Field(..., description="0-based CSV row index")
    predicted_class: str = Field(..., description="Predicted intrusion class name")
    predicted_class_index: int = Field(..., description="Canonical integer class index (0..5)")
    class_probabilities: Dict[str, float] = Field(..., description="Softmax probabilities")
    ground_truth_label: Optional[str] = Field(None, description="Original label if present in CSV")


class BatchPredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str = Field(..., description="Checkpoint identifier used for batch prediction")
    total_flows: int = Field(..., description="Total number of flows processed")
    predicted_class_distribution: Dict[str, int] = Field(
        ...,
        description="Histogram of predicted classes across the batch"
    )
    predictions: List[BatchPredictionRow] = Field(
        ...,
        description="Row-level predictions and probabilities"
    )
    total_latency_ms: float = Field(..., description="Total batch processing latency in milliseconds")
    average_latency_per_flow_ms: float = Field(..., description="Average latency per flow in milliseconds")
    throughput_flows_per_sec: float = Field(..., description="Throughput in flows per second")
    device: str = Field(..., description="Device on which inference was executed")


class LatencyMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


class MetricsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_prediction_requests: int
    successful_requests: int
    failed_requests: int
    total_flows_processed: int
    batch_requests_count: int
    latency: LatencyMetrics
    predictions_by_class: Dict[str, int]
    uptime_seconds: float
    note: str = Field(
        "In-memory process-local operational metrics; resets when service restarts.",
        description="Metric scope notice"
    )

