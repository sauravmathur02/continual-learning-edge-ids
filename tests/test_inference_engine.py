"""Unit tests for Edge Inference Engine, model loading, and preprocessing integrity."""

import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from src.edge.inference import (
    EdgeInferenceEngine,
    CheckpointNotFoundError,
    CheckpointIntegrityError,
    FeatureValidationError,
)
from src.edge.config import BENCHMARK_CLASSES, GLOBAL_IDX_TO_CLASS


@pytest.fixture(scope="module")
def inference_engine():
    return EdgeInferenceEngine()


def test_load_real_76_feature_checkpoint(inference_engine):
    """Test loading a real registered 76-feature checkpoint (Model B, Seed 42)."""
    model = inference_engine.get_model("no_port_model_b_seed_42")
    assert isinstance(model, torch.nn.Module)
    assert model.training is False  # Must be in eval mode
    assert model.feature_extractor[0].in_features == 76
    assert model.classifier.out_features == 6


def test_load_real_77_feature_checkpoint(inference_engine):
    """Test loading a real registered 77-feature checkpoint (Model B, Seed 42)."""
    model = inference_engine.get_model("with_port_model_b_seed_42")
    assert isinstance(model, torch.nn.Module)
    assert model.training is False
    assert model.feature_extractor[0].in_features == 77
    assert model.classifier.out_features == 6


def test_checkpoint_preprocessor_association(inference_engine):
    """Test correct preprocessor association for both feature configurations."""
    meta_76 = inference_engine.get_checkpoint_meta("no_port_model_a_seed_123")
    assert meta_76["config"] == "no_port"
    prep_76 = inference_engine.get_preprocessor_for_config(meta_76["config"])
    assert len(prep_76.feature_columns) == 76
    assert "Destination Port" not in prep_76.feature_columns

    meta_77 = inference_engine.get_checkpoint_meta("with_port_model_a_seed_123")
    assert meta_77["config"] == "with_port"
    prep_77 = inference_engine.get_preprocessor_for_config(meta_77["config"])
    assert len(prep_77.feature_columns) == 77
    assert "Destination Port" in prep_77.feature_columns


def test_six_class_mapping(inference_engine):
    """Test that all predictions strictly adhere to canonical 6-class mapping."""
    assert len(BENCHMARK_CLASSES) == 6
    assert BENCHMARK_CLASSES[0] == "BENIGN"
    assert BENCHMARK_CLASSES[1] == "DoS Hulk"
    assert BENCHMARK_CLASSES[2] == "PortScan"
    assert BENCHMARK_CLASSES[3] == "DDoS"
    assert BENCHMARK_CLASSES[4] == "FTP-Patator"
    assert BENCHMARK_CLASSES[5] == "SSH-Patator"


def test_single_flow_prediction(inference_engine):
    """Test single-flow prediction on valid feature dictionary."""
    prep_76 = inference_engine.get_preprocessor_for_config("no_port")
    # Build clean test vector
    features = {col: 100.0 for col in prep_76.feature_columns}

    pred_class, pred_idx, probs, latency, canon_id, dev = inference_engine.predict_single(
        features=features,
        checkpoint_id="no_port_model_b_seed_42",
    )

    assert pred_class in BENCHMARK_CLASSES
    assert pred_idx == BENCHMARK_CLASSES.index(pred_class)
    assert len(probs) == 6
    assert abs(sum(probs.values()) - 1.0) < 1e-4
    assert latency > 0.0
    assert dev == "cpu" or dev == "cuda"


def test_single_flow_missing_and_infinite_values(inference_engine):
    """Test that missing values and infinities are safely handled via training medians."""
    prep_76 = inference_engine.get_preprocessor_for_config("no_port")
    features = {col: 100.0 for col in prep_76.feature_columns}

    # Inject None, NaN, and positive/negative infinity
    cols = prep_76.feature_columns
    features[cols[0]] = None
    features[cols[1]] = float("nan")
    features[cols[2]] = float("inf")
    features[cols[3]] = float("-inf")

    pred_class, pred_idx, probs, latency, _, _ = inference_engine.predict_single(
        features=features,
        checkpoint_id="no_port_model_b_seed_42",
    )
    assert pred_class in BENCHMARK_CLASSES
    assert all(np.isfinite(list(probs.values())))


def test_single_flow_missing_required_column(inference_engine):
    """Test that completely omitting a required column raises FeatureValidationError."""
    prep_76 = inference_engine.get_preprocessor_for_config("no_port")
    features = {col: 100.0 for col in prep_76.feature_columns}
    # Delete one required column
    del features[prep_76.feature_columns[0]]

    with pytest.raises(FeatureValidationError):
        inference_engine.predict_single(features=features, checkpoint_id="no_port_model_b_seed_42")


def test_unknown_checkpoint_id(inference_engine):
    """Test that requesting an unregistered checkpoint ID raises CheckpointNotFoundError."""
    with pytest.raises(CheckpointNotFoundError):
        inference_engine.resolve_checkpoint_id("unregistered_model_checkpoint_999")


def test_batch_csv_prediction_with_sample(inference_engine):
    """Test batch CSV prediction using official sample dataset."""
    sample_path = Path("data/samples/cicids2017_task1_sample.csv")
    assert sample_path.exists(), "Sample dataset missing"

    with open(sample_path, "rb") as f:
        csv_bytes = f.read()

    summary, latency, canon_id, dev = inference_engine.predict_batch_csv(
        csv_file_bytes=csv_bytes,
        checkpoint_id="no_port_model_b_seed_42",
        batch_size=1024,
    )

    assert summary["total_flows"] > 0
    assert summary["checkpoint_id"] == "no_port_model_b_seed_42"
    assert len(summary["predictions"]) == summary["total_flows"]
    assert sum(summary["predicted_class_distribution"].values()) == summary["total_flows"]
    assert summary["throughput_flows_per_sec"] > 0.0

