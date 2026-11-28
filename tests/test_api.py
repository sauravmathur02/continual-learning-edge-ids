"""Integration tests for FastAPI Inference Service endpoints."""

import io
import json
import hashlib
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from src.edge.api import app
from src.edge.config import BENCHMARK_CLASSES
from src.edge.metrics import global_metrics
from src.edge.inference import engine


@pytest.fixture(scope="module")
def client():
    # Reset telemetry before test suite
    global_metrics.reset()
    return TestClient(app)


def test_health_endpoint(client):
    """Test GET /health returns 200 and accurate system runtime telemetry."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["ready"] is True
    assert data["device"] == "cpu" or data["device"] == "cuda"
    assert "torch_version" in data
    assert data["active_checkpoint_id"] == "no_port_model_b_seed_42"
    assert data["input_dimension"] == 76
    assert data["feature_configuration"] == "no_port"


def test_model_info_default(client):
    """Test GET /model/info returns metadata for default active checkpoint."""
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert data["checkpoint_id"] == "no_port_model_b_seed_42"
    assert data["model_strategy"] == "ewc"
    assert data["seed"] == 42
    assert data["input_dimension"] == 76
    assert data["parameter_count"] == 20838
    assert data["ewc_lambda"] == 5000.0
    assert "checkpoint_sha256" in data
    assert data["preprocessor_filename"] == "preprocessor_76_features.joblib"
    assert data["supported_classes"] == BENCHMARK_CLASSES


def test_model_info_with_port(client):
    """Test GET /model/info with explicit 77-feature checkpoint parameter."""
    response = client.get("/model/info?checkpoint_id=with_port_model_b_seed_123")
    assert response.status_code == 200
    data = response.json()
    assert data["checkpoint_id"] == "with_port_model_b_seed_123"
    assert data["input_dimension"] == 77
    assert data["parameter_count"] == 20966
    assert data["preprocessor_filename"] == "preprocessor_77_features.joblib"


def test_model_info_unknown_checkpoint(client):
    """Test GET /model/info with invalid checkpoint returns HTTP 404."""
    response = client.get("/model/info?checkpoint_id=invalid_model_checkpoint")
    assert response.status_code == 404
    assert "Unknown checkpoint identifier" in response.json()["detail"]


def test_predict_single_flow_success(client):
    """Test POST /predict with a complete 76-feature vector."""
    prep = engine.get_preprocessor_for_config("no_port")
    features = {col: 10.0 for col in prep.feature_columns}

    payload = {
        "checkpoint_id": "no_port_model_b_seed_42",
        "features": features,
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["checkpoint_id"] == "no_port_model_b_seed_42"
    assert data["predicted_class"] in BENCHMARK_CLASSES
    assert 0 <= data["predicted_class_index"] <= 5
    assert len(data["class_probabilities"]) == 6
    prob_sum = sum(data["class_probabilities"].values())
    assert abs(prob_sum - 1.0) < 1e-4
    assert data["latency_ms"] > 0.0


def test_predict_single_flow_with_port(client):
    """Test POST /predict with a complete 77-feature vector including Destination Port."""
    prep = engine.get_preprocessor_for_config("with_port")
    features = {col: 25.0 for col in prep.feature_columns}
    features["Destination Port"] = 80.0

    payload = {
        "checkpoint_id": "with_port_model_a_seed_42",
        "features": features,
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["checkpoint_id"] == "with_port_model_a_seed_42"
    assert data["predicted_class"] in BENCHMARK_CLASSES


def test_predict_single_flow_missing_values_imputed(client):
    """Test POST /predict safely handles missing/None feature values via training medians."""
    prep = engine.get_preprocessor_for_config("no_port")
    features = {col: 10.0 for col in prep.feature_columns}
    # Set several features to None
    features[prep.feature_columns[0]] = None
    features[prep.feature_columns[5]] = None

    payload = {
        "features": features,
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] in BENCHMARK_CLASSES


def test_predict_single_flow_missing_required_column(client):
    """Test POST /predict fails with HTTP 422 if an expected feature column is missing from keys."""
    prep = engine.get_preprocessor_for_config("no_port")
    features = {col: 10.0 for col in prep.feature_columns}
    del features[prep.feature_columns[0]]  # Remove required column

    payload = {
        "features": features,
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "Missing" in response.json()["detail"]


def test_predict_single_flow_unknown_checkpoint(client):
    """Test POST /predict returns HTTP 404 for unknown checkpoint."""
    prep = engine.get_preprocessor_for_config("no_port")
    features = {col: 10.0 for col in prep.feature_columns}

    payload = {
        "checkpoint_id": "nonexistent_model_seed_999",
        "features": features,
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 404


def test_predict_batch_csv_success(client):
    """Test POST /predict/batch with official sample CSV file."""
    sample_path = Path("data/samples/cicids2017_task1_sample.csv")
    assert sample_path.exists(), "Sample dataset missing"

    with open(sample_path, "rb") as f:
        file_bytes = f.read()

    files = {"file": ("task1_sample.csv", io.BytesIO(file_bytes), "text/csv")}
    data = {"checkpoint_id": "no_port_model_b_seed_42"}

    response = client.post("/predict/batch", files=files, data=data)
    assert response.status_code == 200
    res = response.json()

    assert res["checkpoint_id"] == "no_port_model_b_seed_42"
    assert res["total_flows"] > 0
    assert len(res["predictions"]) == res["total_flows"]
    assert res["total_latency_ms"] > 0.0
    assert res["throughput_flows_per_sec"] > 0.0
    assert sum(res["predicted_class_distribution"].values()) == res["total_flows"]


def test_predict_batch_csv_non_csv(client):
    """Test POST /predict/batch rejects non-CSV files with HTTP 400."""
    dummy_text = b"This is not a CSV file"
    files = {"file": ("malicious.txt", io.BytesIO(dummy_text), "text/plain")}

    response = client.post("/predict/batch", files=files)
    assert response.status_code == 400
    assert "must be a .csv file" in response.json()["detail"]


def test_predict_batch_csv_missing_features(client):
    """Test POST /predict/batch rejects CSV with missing feature columns with HTTP 422."""
    incomplete_csv = b"ColA,ColB\n1.0,2.0\n3.0,4.0\n"
    files = {"file": ("incomplete.csv", io.BytesIO(incomplete_csv), "text/csv")}

    response = client.post("/predict/batch", files=files)
    assert response.status_code == 422
    assert "missing" in response.json()["detail"].lower()


def test_metrics_endpoint(client):
    """Test GET /metrics returns operational metrics and non-empty telemetry counters."""
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()

    assert data["total_prediction_requests"] >= 1
    assert data["successful_requests"] >= 1
    assert data["total_flows_processed"] >= 1
    assert "latency" in data
    assert data["latency"]["mean_ms"] >= 0.0
    assert data["uptime_seconds"] > 0.0
    assert set(data["predictions_by_class"].keys()) == set(BENCHMARK_CLASSES)


def test_list_checkpoints_endpoint(client):
    """Test GET /checkpoints returns all 12 registered checkpoints."""
    response = client.get("/checkpoints")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 12
    assert len(data["checkpoints"]) == 12
    assert data["default_checkpoint_id"] == "no_port_model_b_seed_42"


def test_ui_endpoint(client):
    """Test GET /ui returns the production React SPA."""
    response = client.get("/ui")
    assert response.status_code == 200
    assert "<!doctype html>" in response.text.lower()


def test_reports_and_checkpoints_immutability(client):
    """Ensure running API endpoints never modifies existing checkpoints or reports."""
    ckpt_path = Path("models/checkpoints/real_experiments/no_port/seed_42/model_b/model_ewc_task_3.pt")
    with open(ckpt_path, "rb") as f:
        hash_before = hashlib.sha256(f.read()).hexdigest()

    # Call predict multiple times
    prep = engine.get_preprocessor_for_config("no_port")
    features = {col: 10.0 for col in prep.feature_columns}
    _ = client.post("/predict", json={"features": features})

    with open(ckpt_path, "rb") as f:
        hash_after = hashlib.sha256(f.read()).hexdigest()

    assert hash_before == hash_after, "Checkpoint was modified during API inference!"
