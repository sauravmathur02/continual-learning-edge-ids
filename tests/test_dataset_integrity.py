"""Comprehensive unit and integration tests for dataset integrity audit requirements."""

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.schema import (
    REQUIRED_BENCHMARK_FILES,
    BENCHMARK_CLASSES,
    CANONICAL_BENIGN,
    CANONICAL_DOS_HULK,
    CANONICAL_PORTSCAN,
    CANONICAL_DDOS,
    CANONICAL_FTP_PATATOR,
    CANONICAL_SSH_PATATOR,
    get_unique_feature_names,
    is_leakage_column,
)
from src.data.preprocessor import IDSDataPreprocessor
from src.data.task_manager import ContinualTaskManager
from src.data.sample_generator import generate_synthetic_ids_data, generate_full_benchmark_pool
from src.continual.metrics import compute_classification_metrics


def test_duplicate_column_detection_and_elimination():
    """Verifies that identical duplicate columns (e.g. Fwd Header Length.1) are eliminated."""
    # Create sample DataFrame with identical duplicate column
    df = pd.DataFrame({
        "Flow Duration": [100.0, 200.0, 300.0],
        "Fwd Header Length": [20.0, 32.0, 40.0],
        "Fwd Header Length.1": [20.0, 32.0, 40.0],  # Identical duplicate column
        "Total Fwd Packets": [2.0, 5.0, 10.0],
        "Label": [CANONICAL_BENIGN, CANONICAL_DOS_HULK, CANONICAL_BENIGN],
    })

    cleaned = IDSDataPreprocessor.clean_raw_dataframe(df)
    assert "Fwd Header Length" in cleaned.columns
    assert "Fwd Header Length.1" not in cleaned.columns
    assert len(cleaned.columns) == 4  # Flow Duration, Fwd Header Length, Total Fwd Packets, Label


def test_dynamic_feature_dimensions():
    """Verifies dynamic calculation of feature dimensions with and without Destination Port."""
    features_no_port = get_unique_feature_names(include_destination_port=False)
    features_with_port = get_unique_feature_names(include_destination_port=True)

    # In canonical cleaned CIC-IDS2017:
    # 79 raw columns - 1 Label - 1 duplicate (Fwd Header Length.1) - 1 Port = 76 features
    # With port: 76 + 1 = 77 features
    assert len(features_no_port) == 76
    assert len(features_with_port) == 77
    assert "Destination Port" not in features_no_port
    assert "Destination Port" in features_with_port
    assert "Fwd Header Length.1" not in features_no_port
    assert "Fwd Header Length.1" not in features_with_port

    # Test preprocessor dynamic dimensions matching
    prep_no_port = IDSDataPreprocessor(include_destination_port=False)
    synthetic_df = generate_synthetic_ids_data(num_samples_per_class=20, task_id=1, random_seed=42)
    clean_no_port = IDSDataPreprocessor.clean_raw_dataframe(synthetic_df, include_destination_port=False)
    prep_no_port.fit(clean_no_port)
    assert len(prep_no_port.feature_columns) == 76

    prep_with_port = IDSDataPreprocessor(include_destination_port=True)
    clean_with_port = IDSDataPreprocessor.clean_raw_dataframe(synthetic_df, include_destination_port=True)
    prep_with_port.fit(clean_with_port)
    assert len(prep_with_port.feature_columns) == 77


def test_repeated_observation_policy_default_preserve():
    """Verifies that repeated observations are preserved by default and deduplicated in sensitivity mode."""
    pool = generate_full_benchmark_pool(samples_per_class=25, dirty_fraction=0.0, random_seed=42)
    # Inject 5 duplicate rows
    dupes = pool.iloc[0:5].copy()
    pool_with_dupes = pd.concat([pool, dupes], ignore_index=True)

    # Default policy: remove_duplicates=False preserves all repeated observations
    clean_default = IDSDataPreprocessor.clean_raw_dataframe(pool_with_dupes, remove_duplicates=False)
    assert len(clean_default) == len(pool_with_dupes)

    # Sensitivity mode: remove_duplicates=True removes exact duplicates
    clean_sensitivity = IDSDataPreprocessor.clean_raw_dataframe(pool_with_dupes, remove_duplicates=True)
    assert len(clean_sensitivity) == len(pool)


def test_conflicting_label_detection_and_split_isolation():
    """Verifies detection of conflicting-label feature vectors and strict zero-leakage split grouping."""
    pool = generate_full_benchmark_pool(samples_per_class=30, dirty_fraction=0.0, random_seed=42)

    # Inject an identical feature vector with conflicting labels (BENIGN and DoS Hulk)
    conflicting_row = pool[pool["Label"] == CANONICAL_BENIGN].iloc[0:1].copy()
    conflicting_row["Label"] = CANONICAL_DOS_HULK
    pool_with_conflict = pd.concat([pool, conflicting_row], ignore_index=True)

    tm = ContinualTaskManager(test_size=0.15, val_size=0.15, random_seed=42)
    tasks = tm.build_global_partitions_and_tasks(pool_with_conflict)

    # Verify conflicting label was detected and recorded
    assert tm.conflicting_label_stats["num_conflicting_patterns"] >= 1
    assert tm.conflicting_label_stats["total_affected_flows"] >= 2

    # Verify that zero cross-split leakage occurred despite the conflicting label
    assert len(tm.train_hashes.intersection(tm.val_hashes)) == 0
    assert len(tm.train_hashes.intersection(tm.test_hashes)) == 0
    assert len(tm.val_hashes.intersection(tm.test_hashes)) == 0


def test_immutable_partitioning_70_15_15_ratios():
    """Verifies consistent 70/15/15 train/val/test global immutable partitioning."""
    pool = generate_full_benchmark_pool(samples_per_class=100, dirty_fraction=0.0, random_seed=42)
    tm = ContinualTaskManager(test_size=0.15, val_size=0.15, random_seed=42)
    assert tm.test_size == 0.15
    assert tm.val_size == 0.15

    tasks = tm.build_global_partitions_and_tasks(pool)

    # Check task class proportions were calculated
    for task_id in [1, 2, 3]:
        assert task_id in tm.task_class_counts
        assert task_id in tm.task_class_proportions
        proportions = tm.task_class_proportions[task_id]
        assert sum(proportions.values()) == pytest.approx(1.0, abs=0.01)

    # Verify task class weights calculation for training
    w1 = tm.get_task_class_weights(1)
    assert isinstance(w1, torch.Tensor)
    assert w1.shape == (6,)
    # Task 1 classes (BENIGN index 0, DoS Hulk index 1) must have positive weights
    assert w1[0] > 0
    assert w1[1] > 0
    # Inactive classes must have weight 0
    assert w1[2] == 0 and w1[3] == 0 and w1[4] == 0 and w1[5] == 0


def test_per_class_metrics_reporting():
    """Verifies that compute_classification_metrics returns per-class precision, recall, and F1."""
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 0, 2, 2])  # one error on class 1

    metrics = compute_classification_metrics(y_true, y_pred, active_classes=[0, 1, 2])

    assert "per_class_precision" in metrics
    assert "per_class_recall" in metrics
    assert "per_class_f1" in metrics

    # Class 0: True=2, Pred=3 (precision=2/3=0.667, recall=2/2=1.0)
    assert metrics["per_class_recall"][0] == 1.0
    # Class 2: Perfect (precision=1.0, recall=1.0, f1=1.0)
    assert metrics["per_class_f1"][2] == 1.0
    # Class 1: True=2, Pred=1 (recall=1/2=0.5)
    assert metrics["per_class_recall"][1] == 0.5


def test_dataset_reconciliation_exact_counts():
    """Verifies physical lines and parsed data rows match the documented 2,830,743 count."""
    raw_dir = Path("data/raw")
    if not raw_dir.exists() or len(list(raw_dir.glob("*.csv"))) < 8:
        pytest.skip("Full 8 raw CSVs not present for full reconciliation test.")

    total_data_rows = 0
    total_physical_lines = 0

    for p in sorted(raw_dir.glob("*.csv")):
        with open(p, "rb") as f:
            total_physical_lines += sum(1 for _ in f)
        total_data_rows += len(pd.read_csv(p, usecols=[0]))

    # Physical lines: 2,830,743 data rows + 8 headers = 2,830,751 physical lines
    assert total_physical_lines == 2830751
    assert total_data_rows == 2830743

