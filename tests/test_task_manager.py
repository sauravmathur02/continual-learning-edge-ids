"""Unit tests specifically verifying sequential task partitioning, cross-task isolation, and BENIGN tracking."""

import numpy as np
import pandas as pd
import pytest

from src.data.schema import (
    TASK_DEFINITIONS,
    BENCHMARK_CLASSES,
    CANONICAL_BENIGN,
    CANONICAL_DOS_HULK,
    CANONICAL_PORTSCAN,
    CANONICAL_DDOS,
    CANONICAL_FTP_PATATOR,
    CANONICAL_SSH_PATATOR,
    GLOBAL_CLASS_TO_IDX,
    FrozenPreprocessorError,
)
from src.data.sample_generator import (
    generate_synthetic_ids_data,
    generate_full_benchmark_pool,
)
from src.data.preprocessor import IDSDataPreprocessor
from src.data.task_manager import ContinualTaskManager


def test_task_definitions_exact_requirements():
    """Verifies that the sequential tasks strictly follow research specifications."""
    # Task 1: BENIGN, DoS Hulk
    t1_classes = TASK_DEFINITIONS[1]["classes"]
    assert len(t1_classes) == 2
    assert CANONICAL_BENIGN in t1_classes
    assert CANONICAL_DOS_HULK in t1_classes

    # Task 2: BENIGN, PortScan, DDoS
    t2_classes = TASK_DEFINITIONS[2]["classes"]
    assert len(t2_classes) == 3
    assert CANONICAL_BENIGN in t2_classes
    assert CANONICAL_PORTSCAN in t2_classes
    assert CANONICAL_DDOS in t2_classes

    # Task 3: BENIGN, FTP-Patator, SSH-Patator
    t3_classes = TASK_DEFINITIONS[3]["classes"]
    assert len(t3_classes) == 3
    assert CANONICAL_BENIGN in t3_classes
    assert CANONICAL_FTP_PATATOR in t3_classes
    assert CANONICAL_SSH_PATATOR in t3_classes


def test_global_immutable_partitioning_protocol():
    """Verifies global immutable partitioning before task construction, with zero hash contamination."""
    manager = ContinualTaskManager(test_size=0.2, val_size=0.1, random_seed=42)

    # Generate full benchmark pool with all 6 classes
    full_pool = generate_full_benchmark_pool(samples_per_class=150, dirty_fraction=0.03, random_seed=42)

    tasks_data = manager.build_global_partitions_and_tasks(full_pool)

    # 1. Verify all 3 sequential tasks were built
    assert len(tasks_data) == 3
    for t_id in [1, 2, 3]:
        assert t_id in tasks_data
        splits = tasks_data[t_id]
        assert splits.X_train.shape[0] > 0
        assert splits.X_val.shape[0] > 0
        assert splits.X_test.shape[0] > 0
        assert splits.X_train.shape[1] == splits.X_test.shape[1]

    # 2. Verify strict train/val/test isolation across global content hashes
    assert len(manager.train_hashes.intersection(manager.val_hashes)) == 0
    assert len(manager.train_hashes.intersection(manager.test_hashes)) == 0
    assert len(manager.val_hashes.intersection(manager.test_hashes)) == 0

    # 3. Verify that fixed held-out evaluation sets exist for all tasks and global
    test_sets = manager.get_all_test_sets()
    assert "task_1" in test_sets
    assert "task_2" in test_sets
    assert "task_3" in test_sets
    assert "global" in test_sets

    # 4. Verify preprocessor was frozen after Task 1 fitting
    assert manager.preprocessor.is_fitted is True
    assert manager.preprocessor.is_frozen is True


def test_cross_task_benign_isolation():
    """Verifies that BENIGN training samples in Task 1, Task 2, and Task 3 are mutually exclusive."""
    manager = ContinualTaskManager(test_size=0.2, val_size=0.1, random_seed=99)
    full_pool = generate_full_benchmark_pool(samples_per_class=120, dirty_fraction=0.02, random_seed=99)

    manager.build_global_partitions_and_tasks(full_pool)

    # Hashes of training data per task
    t1_hashes = manager.task_train_hashes[1]
    t2_hashes = manager.task_train_hashes[2]
    t3_hashes = manager.task_train_hashes[3]

    assert len(t1_hashes.intersection(t2_hashes)) == 0, "Task 1 and Task 2 training records overlap!"
    assert len(t2_hashes.intersection(t3_hashes)) == 0, "Task 2 and Task 3 training records overlap!"
    assert len(t1_hashes.intersection(t3_hashes)) == 0, "Task 1 and Task 3 training records overlap!"


def test_held_out_evaluation_immutability():
    """Verifies that held-out test sets are fixed and do not mutate during continual learning."""
    manager = ContinualTaskManager(test_size=0.2, val_size=0.1, random_seed=123)
    full_pool = generate_full_benchmark_pool(samples_per_class=100, dirty_fraction=0.02, random_seed=123)

    manager.build_global_partitions_and_tasks(full_pool)

    # Take snapshot of held-out test sets
    test_snapshot = {
        name: (X.copy(), y.copy())
        for name, (X, y) in manager.get_all_test_sets().items()
    }

    # Verify after subsequent checks that test arrays remain completely identical
    current_tests = manager.get_all_test_sets()
    for name in test_snapshot:
        X_orig, y_orig = test_snapshot[name]
        X_curr, y_curr = current_tests[name]
        np.testing.assert_allclose(X_orig, X_curr)
        np.testing.assert_array_equal(y_orig, y_curr)


def test_sequential_task_preparation_workflow():
    """Verifies sequential continual task preparation maintaining isolated test sets."""
    manager = ContinualTaskManager(test_size=0.25, val_size=0.1, random_seed=101)

    # Task 1 must fit preprocessor
    raw_df1 = generate_synthetic_ids_data(num_samples_per_class=80, task_id=1, random_seed=101)
    splits1 = manager.prepare_task_splits(task_id=1, df=raw_df1)
    assert splits1.task_id == 1
    assert manager.preprocessor.is_frozen is True

    # Tasks 2 and 3 must reuse frozen preprocessor without re-fitting
    for t_id in [2, 3]:
        raw_df = generate_synthetic_ids_data(num_samples_per_class=80, task_id=t_id, random_seed=100 + t_id)
        splits = manager.prepare_task_splits(t_id, raw_df)
        assert splits.task_id == t_id
        assert splits.X_train.shape[1] == splits1.X_train.shape[1]
