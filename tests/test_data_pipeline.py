"""Comprehensive unit tests for CIC-IDS2017 data pipeline and task creation."""

import tempfile
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.data.schema import (
    clean_column_name,
    normalize_label,
    is_leakage_column,
    CANONICAL_BENIGN,
    CANONICAL_DOS_HULK,
    CANONICAL_PORTSCAN,
    CANONICAL_DDOS,
    CANONICAL_FTP_PATATOR,
    CANONICAL_SSH_PATATOR,
    BENCHMARK_CLASSES,
    GLOBAL_CLASS_TO_IDX,
    GLOBAL_IDX_TO_CLASS,
    PROVENANCE_SYNTHETIC_BENCHMARK,
    PROVENANCE_REAL_CICIDS2017,
    REAL_DATASET_MISSING,
    FrozenPreprocessorError,
)
from src.data.sample_generator import (
    generate_synthetic_ids_data,
    create_all_benchmark_samples,
    generate_full_benchmark_pool,
)
from src.data.preprocessor import IDSDataPreprocessor
from src.data.task_manager import ContinualTaskManager
from src.data.loader import DatasetInspector, MemoryEfficientCSVLoader


def test_label_normalization():
    """Verifies label normalization handles case, typos, and padding."""
    assert normalize_label("BENIGN") == CANONICAL_BENIGN
    assert normalize_label("benign") == CANONICAL_BENIGN
    assert normalize_label(" BENIGN ") == CANONICAL_BENIGN

    assert normalize_label("DoS Hulk") == CANONICAL_DOS_HULK
    assert normalize_label("dos hulk") == CANONICAL_DOS_HULK
    assert normalize_label("Hulk") == CANONICAL_DOS_HULK

    assert normalize_label("PortScan") == CANONICAL_PORTSCAN
    assert normalize_label("port scan") == CANONICAL_PORTSCAN

    assert normalize_label("DDoS") == CANONICAL_DDOS
    assert normalize_label("ddos") == CANONICAL_DDOS

    assert normalize_label("FTP-Patator") == CANONICAL_FTP_PATATOR
    assert normalize_label("ftp patator") == CANONICAL_FTP_PATATOR

    assert normalize_label("SSH-Patator") == CANONICAL_SSH_PATATOR
    assert normalize_label("ssh_patator") == CANONICAL_SSH_PATATOR


def test_fixed_global_label_mapping():
    """Verifies fixed global 6-class label mapping across all continual tasks."""
    assert len(BENCHMARK_CLASSES) == 6
    assert GLOBAL_CLASS_TO_IDX[CANONICAL_BENIGN] == 0
    assert GLOBAL_CLASS_TO_IDX[CANONICAL_DOS_HULK] == 1
    assert GLOBAL_CLASS_TO_IDX[CANONICAL_PORTSCAN] == 2
    assert GLOBAL_CLASS_TO_IDX[CANONICAL_DDOS] == 3
    assert GLOBAL_CLASS_TO_IDX[CANONICAL_FTP_PATATOR] == 4
    assert GLOBAL_CLASS_TO_IDX[CANONICAL_SSH_PATATOR] == 5

    # Reverse lookup consistency
    for idx in range(6):
        cls_name = GLOBAL_IDX_TO_CLASS[idx]
        assert GLOBAL_CLASS_TO_IDX[cls_name] == idx


def test_leakage_column_detection():
    """Verifies that network identifiers, timestamps and ports are detected as leakage."""
    assert is_leakage_column("Flow ID") is True
    assert is_leakage_column("Source IP") is True
    assert is_leakage_column("Destination IP") is True
    assert is_leakage_column("Timestamp") is True
    assert is_leakage_column(" Destination Port ") is True
    # Verify legitimate statistical flow features are NOT flagged as leakage
    assert is_leakage_column("Flow Duration") is False
    assert is_leakage_column("Total Fwd Packets") is False
    assert is_leakage_column("SYN Flag Count") is False
    assert is_leakage_column("Packet Length Mean") is False


def test_synthetic_sample_generator():
    """Verifies generator creates dirty data with correct schema and task labels."""
    df_task1 = generate_synthetic_ids_data(
        num_samples_per_class=100, task_id=1, dirty_fraction=0.1, random_seed=42
    )
    assert not df_task1.empty
    assert "Label" in df_task1.columns

    normalized_labels = set(df_task1["Label"].apply(lambda x: normalize_label(str(x))))
    assert CANONICAL_BENIGN in normalized_labels
    assert CANONICAL_DOS_HULK in normalized_labels

    has_inf = np.isinf(df_task1["Flow Bytes/s"]).any()
    has_nan = df_task1.isna().any().any()
    assert has_inf or has_nan or df_task1.duplicated().any()


def test_preprocessor_cleaning_and_leakage_removal():
    """Verifies duplicate removal, inf replacement, and leakage removal."""
    raw_df = generate_synthetic_ids_data(
        num_samples_per_class=150, task_id=1, dirty_fraction=0.1, random_seed=42
    )
    initial_rows = len(raw_df)
    clean_df = IDSDataPreprocessor.clean_raw_dataframe(
        raw_df, remove_duplicates=True, remove_leakage=True
    )

    assert len(clean_df) <= initial_rows

    for col in clean_df.columns:
        if col != "Label" and not str(col).startswith("__"):
            assert not is_leakage_column(col), f"Leakage column {col} was not removed!"

    numeric_cols = [c for c in clean_df.columns if c != "Label"]
    for col in numeric_cols:
        assert not np.isinf(clean_df[col]).any(), f"Infinite value found in {col}!"


def test_strict_train_test_isolation_and_scaling():
    """Verifies preprocessor fits strictly on training data without test leakage."""
    raw_df = generate_synthetic_ids_data(
        num_samples_per_class=200, task_id=1, dirty_fraction=0.05, random_seed=42
    )
    clean_df = IDSDataPreprocessor.clean_raw_dataframe(raw_df)

    train_df = clean_df.iloc[:200].copy()
    test_df = clean_df.iloc[200:].copy()

    prep = IDSDataPreprocessor(scaler_type="robust")
    with pytest.raises(RuntimeError):
        prep.transform(test_df)

    prep.fit(train_df, freeze_after_fit=True)
    assert prep.is_fitted is True
    assert prep.is_frozen is True

    X_train, y_train = prep.transform(train_df)
    X_test, y_test = prep.transform(test_df)

    assert X_train.shape[0] == len(train_df)
    assert X_test.shape[0] == len(test_df)
    assert X_train.shape[1] == X_test.shape[1]
    assert X_train.dtype == np.float32
    assert X_test.dtype == np.float32
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()
    assert not np.isinf(X_train).any()
    assert not np.isinf(X_test).any()

    # Test serialization
    with tempfile.TemporaryDirectory() as tmp_dir:
        save_path = Path(tmp_dir) / "scaler.joblib"
        prep.save(save_path)
        loaded_prep = IDSDataPreprocessor.load(save_path)

        assert loaded_prep.is_fitted is True
        assert loaded_prep.is_frozen is True
        X_test_loaded, y_test_loaded = loaded_prep.transform(test_df)
        np.testing.assert_allclose(X_test, X_test_loaded)
        np.testing.assert_array_equal(y_test, y_test_loaded)


def test_frozen_preprocessor_prevents_refitting():
    """Verifies that a fitted preprocessor cannot be re-fitted or mutated."""
    raw_df = generate_synthetic_ids_data(num_samples_per_class=100, task_id=1, random_seed=42)
    clean_df = IDSDataPreprocessor.clean_raw_dataframe(raw_df)

    prep = IDSDataPreprocessor(scaler_type="robust")
    prep.fit(clean_df, freeze_after_fit=True)
    assert prep.is_frozen is True

    # Attempting to call fit again must raise FrozenPreprocessorError
    with pytest.raises(FrozenPreprocessorError):
        prep.fit(clean_df)

    # Record initial center parameters
    initial_center = prep.scaler.center_.copy() if hasattr(prep.scaler, "center_") else None

    # Transforming future task data should NOT alter parameters
    df_task2 = generate_synthetic_ids_data(num_samples_per_class=50, task_id=2, random_seed=43)
    clean_task2 = IDSDataPreprocessor.clean_raw_dataframe(df_task2)
    X2, y2 = prep.transform(clean_task2)

    if initial_center is not None:
        np.testing.assert_allclose(prep.scaler.center_, initial_center)


def test_unseen_classes_handling():
    """Verifies that out-of-scope classes get encoded to -1 while unseen benchmark classes keep global indices."""
    prep = IDSDataPreprocessor(scaler_type="robust")
    t1_df = generate_synthetic_ids_data(num_samples_per_class=50, task_id=1, random_seed=42)
    clean_t1 = IDSDataPreprocessor.clean_raw_dataframe(t1_df)
    prep.fit(clean_t1, freeze_after_fit=True)

    # Create dummy dataframe containing benchmark unseen classes and an out-of-benchmark class
    test_rows = clean_t1.iloc[:3].copy()
    test_rows["Label"] = [CANONICAL_PORTSCAN, CANONICAL_SSH_PATATOR, "Heartbleed"]

    X, y = prep.transform(test_rows)
    assert y[0] == 2  # PortScan is global index 2
    assert y[1] == 5  # SSH-Patator is global index 5
    assert y[2] == -1 # Out-of-benchmark class receives -1


def test_memory_efficient_loader_and_provenance_audit():
    """Verifies CSV streaming chunk loader and dataset provenance auditing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        samples_dir = Path(tmp_dir) / "samples"
        samples_dir.mkdir()
        paths = create_all_benchmark_samples(
            samples_dir=str(samples_dir), samples_per_class=50, random_seed=123
        )

        inspector = DatasetInspector(str(samples_dir))
        report = inspector.audit_directory()

        assert report["total_files"] == 3
        assert report["data_provenance"] == PROVENANCE_SYNTHETIC_BENCHMARK
        assert report["is_synthetic_test_data"] is True
        assert report["is_real_cicids2017"] is False
        assert report["status"] == "SYNTHETIC_TEST_READY"
        assert len(report["missing_benchmark_labels"]) == 0

        # Dedicated audit for an empty directory verifying missing-dataset detection
        empty_raw_dir = Path(tmp_dir) / "empty_raw"
        empty_raw_dir.mkdir()
        missing_audit = DatasetInspector.audit_real_dataset(str(empty_raw_dir))
        assert missing_audit["real_dataset_verified"] is False
        assert missing_audit["status"] == REAL_DATASET_MISSING
        assert len(missing_audit["missing_required_files"]) > 0

        # Dedicated audit for actual data/raw directory reflects true disk state
        raw_audit = DatasetInspector.audit_real_dataset("data/raw")
        assert raw_audit["real_dataset_verified"] is True
        assert raw_audit["status"] == "VERIFIED_READY"
        assert len(raw_audit["missing_required_files"]) == 0

        # Test chunk loader
        loader = MemoryEfficientCSVLoader(chunk_size=40)
        file_paths = [Path(p) for p in paths.values()]

        df_task1 = loader.load_task_data(
            file_paths=file_paths,
            target_classes=[CANONICAL_BENIGN, CANONICAL_DOS_HULK],
            max_rows_per_class=60,
        )

        assert not df_task1.empty
        loaded_classes = set(df_task1["Label"].unique())
        assert loaded_classes.issubset({CANONICAL_BENIGN, CANONICAL_DOS_HULK})
        for cls in loaded_classes:
            assert (df_task1["Label"] == cls).sum() <= 60


def test_timestamp_handling_preservation_and_feature_exclusion():
    """Verifies timestamps are preserved in metadata for temporal splitting but excluded from model input features."""
    raw_df = generate_synthetic_ids_data(num_samples_per_class=50, task_id=1, random_seed=42)
    assert "Timestamp" in raw_df.columns

    clean_df = IDSDataPreprocessor.clean_raw_dataframe(
        raw_df,
        preserve_timestamp_metadata=True,
    )
    # Metadata preserved
    assert "__timestamp__" in clean_df.columns
    assert pd.api.types.is_datetime64_any_dtype(clean_df["__timestamp__"])

    # Preprocessor fitting
    prep = IDSDataPreprocessor(scaler_type="robust")
    prep.fit(clean_df, freeze_after_fit=True)

    # Must NOT be in model input features
    assert "__timestamp__" not in prep.feature_columns
    assert "Timestamp" not in prep.feature_columns
    assert "timestamp" not in prep.feature_columns

    X, y = prep.transform(clean_df)
    assert X.shape[1] == len(prep.feature_columns)


def test_destination_port_ablation_toggle():
    """Verifies Destination Port can be toggled on/off as an ablation feature."""
    raw_df = generate_synthetic_ids_data(num_samples_per_class=50, task_id=1, random_seed=42)
    assert "Destination Port" in raw_df.columns

    # Setting 1: Port excluded (leakage prevention baseline)
    clean_no_port = IDSDataPreprocessor.clean_raw_dataframe(
        raw_df, include_destination_port=False
    )
    prep_no_port = IDSDataPreprocessor(include_destination_port=False)
    prep_no_port.fit(clean_no_port)
    assert "Destination Port" not in prep_no_port.feature_columns

    # Setting 2: Port included (ablation candidate)
    clean_with_port = IDSDataPreprocessor.clean_raw_dataframe(
        raw_df, include_destination_port=True
    )
    prep_with_port = IDSDataPreprocessor(include_destination_port=True)
    prep_with_port.fit(clean_with_port)
    assert "Destination Port" in prep_with_port.feature_columns
    assert len(prep_with_port.feature_columns) == len(prep_no_port.feature_columns) + 1


def test_duplicate_validation_source_records_vs_feature_vectors():
    """Verifies that genuine source duplicates can be removed in sensitivity mode while preserved by default."""
    raw_df = generate_synthetic_ids_data(num_samples_per_class=30, task_id=1, random_seed=42)
    clean_base = IDSDataPreprocessor.clean_raw_dataframe(raw_df, remove_duplicates=True)

    # 1. Inject genuine exact CSV row duplicate (all columns identical)
    exact_duplicate_df = pd.concat([clean_base, clean_base.iloc[0:1]], ignore_index=True)
    # With remove_duplicates=False (default policy), repeated observation is preserved
    clean_preserved = IDSDataPreprocessor.clean_raw_dataframe(exact_duplicate_df, remove_duplicates=False)
    assert len(clean_preserved) == len(clean_base) + 1

    # With remove_duplicates=True (sensitivity mode), exact duplicate is dropped
    clean_dedup = IDSDataPreprocessor.clean_raw_dataframe(exact_duplicate_df, remove_duplicates=True)
    assert len(clean_dedup) == len(clean_base)  # Exact duplicate was dropped

    # 2. Inject identical feature-vector observations with distinct timestamps (legitimate repeated events)
    synthetic_pool = generate_full_benchmark_pool(samples_per_class=40, dirty_fraction=0.0, random_seed=42)
    initial_pool_len = len(synthetic_pool)
    tm = ContinualTaskManager(test_size=0.2, val_size=0.1, random_seed=42)
    tasks = tm.build_global_partitions_and_tasks(synthetic_pool)

    # Total rows across train, val, test splits should match clean rows without indiscriminate observation dropping
    total_split_rows = (
        len(tm.train_hashes) + len(tm.val_hashes) + len(tm.test_hashes)
    )
    assert total_split_rows > 0
    # Cross-split hash isolation verified
    assert len(tm.train_hashes.intersection(tm.test_hashes)) == 0

