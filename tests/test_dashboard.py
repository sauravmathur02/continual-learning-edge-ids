"""Tests for Streamlit Dashboard components, data loaders, SHA-256 verification, and frozen preprocessors."""

import os
import json
import hashlib
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

from src.dashboard.components import (
    load_phase3_results,
    load_model_comparison_df,
    load_class_distribution_df,
    load_checkpoint_registry,
    load_shared_port_ablation,
    load_preprocessor_meta,
    verify_checkpoint_sha256,
    plot_rmatrix_heatmap,
    plot_retention_curves,
    plot_confusion_matrix_heatmap,
    CLASSES,
)
from src.data.preprocessor import IDSDataPreprocessor


def test_dashboard_data_loaders():
    """Verify that dashboard data loaders retrieve Phase 3 artifacts without error."""
    results = load_phase3_results()
    assert isinstance(results, dict)
    assert "dataset_manifest_hash" in results
    assert "evaluation_results" in results

    comp_df = load_model_comparison_df()
    assert isinstance(comp_df, pd.DataFrame)
    assert len(comp_df) == 4
    assert "Model A (Naive Sequential)" in comp_df["Model"].values
    assert "Model B (EWC Sequential)" in comp_df["Model"].values

    dist_df = load_class_distribution_df()
    assert isinstance(dist_df, pd.DataFrame)
    assert len(dist_df) == 12
    assert set(dist_df["Class"]) == set(CLASSES)

    registry = load_checkpoint_registry()
    assert isinstance(registry, list)
    assert len(registry) == 12

    ablation = load_shared_port_ablation()
    assert isinstance(ablation, dict)
    assert ablation.get("evaluation_samples") == 248421


def test_checkpoint_sha256_verification():
    """Verify live SHA-256 digest computation against recorded checkpoints."""
    registry = load_checkpoint_registry()
    assert len(registry) == 12

    for r in registry:
        rel_path = r["rel_path"]
        expected_hash = r["sha256"]
        is_valid, actual_hash, size = verify_checkpoint_sha256(rel_path, expected_hash)
        assert is_valid is True, f"Hash mismatch for {rel_path}: {actual_hash} != {expected_hash}"
        assert size == r["byte_size"], f"Size mismatch for {rel_path}"

    # Test missing file handling
    is_valid, msg, size = verify_checkpoint_sha256("non_existent_checkpoint.pt", "dummy_hash")
    assert is_valid is False
    assert msg == "File Not Found"
    assert size == 0

    # Test corrupted hash detection
    first_path = registry[0]["rel_path"]
    is_valid, actual_hash, size = verify_checkpoint_sha256(first_path, "corrupted_hash_value_12345")
    assert is_valid is False
    assert actual_hash != "corrupted_hash_value_12345"


def test_frozen_preprocessors_export_integrity():
    """Verify exported 76 and 77-feature preprocessors and their metadata."""
    scalers_dir = Path("models/scalers")
    p76_path = scalers_dir / "preprocessor_76_features.joblib"
    p77_path = scalers_dir / "preprocessor_77_features.joblib"
    meta_path = scalers_dir / "preprocessor_metadata.json"

    assert p76_path.exists(), f"Missing {p76_path}"
    assert p77_path.exists(), f"Missing {p77_path}"
    assert meta_path.exists(), f"Missing {meta_path}"

    # Check metadata
    with open(meta_path, "r") as f:
        meta = json.load(f)
    assert meta["task_1_training_rows"] == 463024
    assert meta["preprocessor_76"]["feature_count"] == 76
    assert meta["preprocessor_77"]["feature_count"] == 77
    assert meta["preprocessor_76"]["includes_destination_port"] is False
    assert meta["preprocessor_77"]["includes_destination_port"] is True

    # Check 76-feature preprocessor behavior
    prep_76 = IDSDataPreprocessor.load(p76_path)
    assert prep_76.is_fitted is True
    assert prep_76.is_frozen is True
    assert len(prep_76.feature_columns) == 76
    assert "Destination Port" not in prep_76.feature_columns

    # Check 77-feature preprocessor behavior
    prep_77 = IDSDataPreprocessor.load(p77_path)
    assert prep_77.is_fitted is True
    assert prep_77.is_frozen is True
    assert len(prep_77.feature_columns) == 77
    assert "Destination Port" in prep_77.feature_columns

    # Test dummy transformation with missing/infinite values
    dummy_data = {col: [1.0, np.nan, np.inf] for col in prep_77.feature_columns}
    dummy_df = pd.DataFrame(dummy_data)

    X_77, _ = prep_77.transform(dummy_df)
    assert X_77.shape == (3, 77)
    assert np.isfinite(X_77).all(), "Transformation produced non-finite values"

    dummy_data_76 = {col: [1.0, np.nan, np.inf] for col in prep_76.feature_columns}
    dummy_df_76 = pd.DataFrame(dummy_data_76)
    X_76, _ = prep_76.transform(dummy_df_76)
    assert X_76.shape == (3, 76)
    assert np.isfinite(X_76).all(), "Transformation produced non-finite values"


def test_dashboard_report_immutability():
    """Confirm that dashboard loading does not alter underlying experiment reports."""
    rep_path = Path("experiments/reports/corrected_phase3_results.json")
    with open(rep_path, "rb") as f:
        hash_before = hashlib.sha256(f.read()).hexdigest()

    # Trigger loading multiple times
    _ = load_phase3_results()
    _ = load_phase3_results()

    with open(rep_path, "rb") as f:
        hash_after = hashlib.sha256(f.read()).hexdigest()

    assert hash_before == hash_after, "Report file was modified during reading!"


def test_plotly_chart_builders():
    """Verify that Plotly visualization helpers generate valid chart objects."""
    r_mat = [[0.98, 0.80, 0.97], [0.79, 0.98, 0.97], [0.78, 0.78, 0.97]]
    fig_r = plot_rmatrix_heatmap(r_mat, "Test R-Matrix")
    assert fig_r is not None
    assert "Test R-Matrix" in fig_r.layout.title.text

    fig_ret = plot_retention_curves(r_mat, r_mat, "Test Retention")
    assert fig_ret is not None

    cm_dummy = pd.DataFrame(np.eye(6, dtype=int) * 100, index=CLASSES, columns=CLASSES)
    fig_cm = plot_confusion_matrix_heatmap(cm_dummy, "Test Confusion Matrix")
    assert fig_cm is not None
