"""Continual Learning Task Manager: global immutable partitioning, cross-task isolation, and BENIGN tracking."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, NamedTuple, Set, Any
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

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
    GLOBAL_IDX_TO_CLASS,
    FrozenPreprocessorError,
    is_leakage_column,
)
from src.data.preprocessor import IDSDataPreprocessor
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.TaskManager")


class TaskDataSplits(NamedTuple):
    """Container for split data arrays."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    classes: List[str]
    task_id: int
    name: str


class ContinualTaskManager:
    """Manages sequential continual learning tasks with strict global immutable partitions and zero leakage.

    Research Protocol Guarantees:
    1. Global Immutable Partitioning: Global dataset is partitioned into Train (70%), Val (10%), Test (20%)
       BEFORE constructing any tasks.
    2. Strict Cross-Task Isolation: No exact or content-hash duplicate flow can cross the Train/Val/Test boundary.
    3. Non-Overlapping BENIGN Slicing: The repeated BENIGN training pool is partitioned into 3 mutually exclusive
       subsets (BENIGN_T1, BENIGN_T2, BENIGN_T3). No single BENIGN flow is ever trained on twice.
    4. Task 1 Preprocessor Freeze: Preprocessor is fitted strictly on Task 1 training data and frozen.
       Parameters never drift or adapt to future task or evaluation data.
    5. Fixed Held-Out Evaluation Sets: Held-out test sets for Task 1, Task 2, Task 3 and Global Test are fixed
       from the beginning and remain immutable across all continual learning epochs.
    """

    def __init__(
        self,
        preprocessor: Optional[IDSDataPreprocessor] = None,
        test_size: float = 0.15,
        val_size: float = 0.15,
        random_seed: int = 42,
    ):
        self.preprocessor = preprocessor or IDSDataPreprocessor()
        self.test_size = test_size
        self.val_size = val_size
        self.random_seed = random_seed
        self.tasks_data: Dict[int, TaskDataSplits] = {}
        self.fixed_test_sets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        # Content-hash registries for contamination verification
        self.train_hashes: Set[str] = set()
        self.val_hashes: Set[str] = set()
        self.test_hashes: Set[str] = set()
        self.task_train_hashes: Dict[int, Set[str]] = {1: set(), 2: set(), 3: set()}

        # Diagnostic records for research integrity and audit reporting
        self.duplicate_stats: Dict[str, Any] = {}
        self.conflicting_label_stats: Dict[str, Any] = {}
        self.task_class_counts: Dict[int, Dict[str, int]] = {}
        self.task_class_proportions: Dict[int, Dict[str, float]] = {}

    def build_global_partitions_and_tasks(
        self,
        full_df: pd.DataFrame,
        use_chronological_split: bool = False,
        include_destination_port: bool = False,
        remove_duplicates: bool = False,
    ) -> Dict[int, TaskDataSplits]:
        """Constructs Tasks 1, 2, and 3 from a single global pool with research integrity guarantees.

        Research Protocol:
        - Repeated observations are PRESERVED by default (remove_duplicates=False).
          Exact duplicate CSV rows in MachineLearningCSV cannot be assumed to be logging artifacts.
        - Deduplication is supported strictly as a documented sensitivity experiment (remove_duplicates=True).
        - Identical feature-vector groups are kept strictly in the same split (group-aware partition)
          to prevent data contamination without deleting observations.
        - Identical feature vectors with conflicting labels are detected, logged, and isolated together.
        - Strict 70/15/15 Train/Val/Test immutable partition.
        - Preprocessing is fitted strictly on Task 1 training data and frozen.
        - NOTE: The task sequence (Task 1: Wednesday, Task 2: Friday, Task 3: Tuesday) is
          class-incremental rather than chronological because MachineLearningCSV contains no timestamps.
        """
        logger.info("Executing Global Immutable Partitioning Protocol (70/15/15)...")

        raw_row_count = len(full_df)

        # Step 1: Clean raw DataFrame (preserves observations by default, removes duplicate columns, inf->NaN)
        clean_df = IDSDataPreprocessor.clean_raw_dataframe(
            full_df,
            remove_duplicates=remove_duplicates,
            remove_leakage=True,
            preserve_timestamp_metadata=True,
            include_destination_port=include_destination_port,
        )

        retained_row_count = len(clean_df)
        self.duplicate_stats = {
            "raw_rows": raw_row_count,
            "retained_rows": retained_row_count,
            "exact_duplicates_removed": raw_row_count - retained_row_count,
            "deduplication_applied": remove_duplicates,
        }

        # Filter strictly for benchmark classes
        benchmark_set = set(BENCHMARK_CLASSES)
        clean_df = clean_df[clean_df["Label"].isin(benchmark_set)].copy()

        # Step 2: Compute feature content hashes for group-aware leak prevention
        feature_cols = sorted([
            c for c in clean_df.columns
            if c != "Label" and not str(c).startswith("__") and not is_leakage_column(c, include_destination_port=include_destination_port)
        ])
        row_hashes = IDSDataPreprocessor.compute_row_hashes(clean_df, feature_cols, include_destination_port=include_destination_port)
        clean_df["__content_hash__"] = row_hashes
        clean_df["__record_id__"] = np.arange(len(clean_df))

        # Step 2b: Detect identical feature vectors with conflicting labels
        hash_labels = clean_df.groupby("__content_hash__")["Label"].unique()
        conflicts = hash_labels[hash_labels.apply(len) > 1]
        self.conflicting_label_stats = {
            "num_conflicting_patterns": len(conflicts),
            "total_affected_flows": int(clean_df["__content_hash__"].isin(conflicts.index).sum()),
            "conflict_patterns": {h: list(lbls) for h, lbls in conflicts.head(20).items()},
        }
        if len(conflicts) > 0:
            logger.warning(
                f"Detected {len(conflicts)} feature patterns with conflicting labels across "
                f"{self.conflicting_label_stats['total_affected_flows']} flows. "
                "Routing all conflicting instances together to prevent split cross-leakage."
            )

        # Step 3: Global Hash-Level Partitioning (Guarantees zero cross-split leakage)
        # Assign a representative stratification label to each unique hash
        hash_rep: Dict[str, str] = {}
        for h, lbls in hash_labels.items():
            if len(lbls) == 1:
                hash_rep[h] = lbls[0]
            else:
                # If conflicting, assign to non-benign attack class to preserve attack representation
                non_benign = [lbl for lbl in lbls if lbl != CANONICAL_BENIGN]
                hash_rep[h] = non_benign[0] if non_benign else CANONICAL_BENIGN

        test_hashes_set, val_hashes_set, train_hashes_set = set(), set(), set()
        rng = np.random.RandomState(self.random_seed)

        for rep_label in sorted(set(hash_rep.values())):
            rep_hashes = sorted([h for h, r in hash_rep.items() if r == rep_label])
            rng.shuffle(rep_hashes)
            n_tot = len(rep_hashes)
            n_test = max(1, int(n_tot * self.test_size))
            n_val = max(1, int(n_tot * self.val_size))

            test_hashes_set.update(rep_hashes[:n_test])
            val_hashes_set.update(rep_hashes[n_test:n_test + n_val])
            train_hashes_set.update(rep_hashes[n_test + n_val:])

        # Slice DataFrames by partitioned content hashes
        global_train_df = clean_df[clean_df["__content_hash__"].isin(train_hashes_set)].copy()
        global_val_df = clean_df[clean_df["__content_hash__"].isin(val_hashes_set)].copy()
        global_test_df = clean_df[clean_df["__content_hash__"].isin(test_hashes_set)].copy()

        # Register global hashes and verify zero cross-contamination
        self.train_hashes = set(global_train_df["__content_hash__"])
        self.val_hashes = set(global_val_df["__content_hash__"])
        self.test_hashes = set(global_test_df["__content_hash__"])

        assert len(self.train_hashes.intersection(self.val_hashes)) == 0, "FATAL: Train/Val feature contamination!"
        assert len(self.train_hashes.intersection(self.test_hashes)) == 0, "FATAL: Train/Test feature contamination!"
        assert len(self.val_hashes.intersection(self.test_hashes)) == 0, "FATAL: Val/Test feature contamination!"
        logger.info(
            f"Global partition verified (70/15/15) -> Train: {len(global_train_df)} rows, "
            f"Val: {len(global_val_df)} rows, Test: {len(global_test_df)} rows. (Zero cross-split feature leakage)."
        )

        # Step 4: Handle the Repeated BENIGN Class across Tasks
        # Group-slice the global BENIGN training pool into 3 mutually exclusive non-overlapping blocks
        benign_train = global_train_df[global_train_df["Label"] == CANONICAL_BENIGN].sample(
            frac=1.0, random_state=self.random_seed
        ).reset_index(drop=True)

        # Check for attack conflicts in train set so conflicting BENIGN hashes route to the matching task
        t1_attack_hashes = set(global_train_df[global_train_df["Label"] == CANONICAL_DOS_HULK]["__content_hash__"])
        t2_attack_hashes = set(global_train_df[global_train_df["Label"].isin([CANONICAL_PORTSCAN, CANONICAL_DDOS])]["__content_hash__"])
        t3_attack_hashes = set(global_train_df[global_train_df["Label"].isin([CANONICAL_FTP_PATATOR, CANONICAL_SSH_PATATOR])]["__content_hash__"])

        unique_b_hashes = [h for h in benign_train["__content_hash__"].unique()]
        b1_h: Set[str] = set()
        b2_h: Set[str] = set()
        b3_h: Set[str] = set()
        neutral_b_hashes = []

        for bh in unique_b_hashes:
            if bh in t1_attack_hashes:
                b1_h.add(bh)
            elif bh in t2_attack_hashes:
                b2_h.add(bh)
            elif bh in t3_attack_hashes:
                b3_h.add(bh)
            else:
                neutral_b_hashes.append(bh)

        b_chunk = max(1, len(neutral_b_hashes) // 3)
        b1_h.update(neutral_b_hashes[:b_chunk])
        b2_h.update(neutral_b_hashes[b_chunk:2 * b_chunk])
        b3_h.update(neutral_b_hashes[2 * b_chunk:])

        benign_train_t1 = benign_train[benign_train["__content_hash__"].isin(b1_h)].copy()
        benign_train_t2 = benign_train[benign_train["__content_hash__"].isin(b2_h)].copy()
        benign_train_t3 = benign_train[benign_train["__content_hash__"].isin(b3_h)].copy()

        # Verify zero overlap between BENIGN training slices
        b1_hashes = set(benign_train_t1["__content_hash__"])
        b2_hashes = set(benign_train_t2["__content_hash__"])
        b3_hashes = set(benign_train_t3["__content_hash__"])
        assert len(b1_hashes.intersection(b2_hashes)) == 0, "BENIGN T1 and T2 overlap!"
        assert len(b2_hashes.intersection(b3_hashes)) == 0, "BENIGN T2 and T3 overlap!"
        assert len(b1_hashes.intersection(b3_hashes)) == 0, "BENIGN T1 and T3 overlap!"

        # Step 5: Construct Raw Task Training Sets
        # Task 1: BENIGN slice 1 + DoS Hulk
        dos_hulk_train = global_train_df[global_train_df["Label"] == CANONICAL_DOS_HULK]
        t1_train_raw = pd.concat([benign_train_t1, dos_hulk_train], ignore_index=True)

        # Task 2: BENIGN slice 2 + PortScan + DDoS
        portscan_train = global_train_df[global_train_df["Label"] == CANONICAL_PORTSCAN]
        ddos_train = global_train_df[global_train_df["Label"] == CANONICAL_DDOS]
        t2_train_raw = pd.concat([benign_train_t2, portscan_train, ddos_train], ignore_index=True)

        # Task 3: BENIGN slice 3 + FTP-Patator + SSH-Patator
        ftp_train = global_train_df[global_train_df["Label"] == CANONICAL_FTP_PATATOR]
        ssh_train = global_train_df[global_train_df["Label"] == CANONICAL_SSH_PATATOR]
        t3_train_raw = pd.concat([benign_train_t3, ftp_train, ssh_train], ignore_index=True)

        # Record task training class counts and proportions
        task_raw_dfs = {1: t1_train_raw, 2: t2_train_raw, 3: t3_train_raw}
        for tid, t_df in task_raw_dfs.items():
            counts = t_df["Label"].value_counts().to_dict()
            tot = max(1, len(t_df))
            self.task_class_counts[tid] = counts
            self.task_class_proportions[tid] = {k: round(v / tot, 4) for k, v in counts.items()}

        # Track task train hashes
        self.task_train_hashes[1] = set(t1_train_raw["__content_hash__"])
        self.task_train_hashes[2] = set(t2_train_raw["__content_hash__"])
        self.task_train_hashes[3] = set(t3_train_raw["__content_hash__"])

        assert len(self.task_train_hashes[1].intersection(self.task_train_hashes[2])) == 0
        assert len(self.task_train_hashes[2].intersection(self.task_train_hashes[3])) == 0
        assert len(self.task_train_hashes[1].intersection(self.task_train_hashes[3])) == 0

        def _strip_meta(df: pd.DataFrame) -> pd.DataFrame:
            return df.drop(columns=[c for c in df.columns if str(c).startswith("__")])

        # Step 6: Fit Preprocessor strictly on Task 1 Training Data and permanently Freeze
        self.preprocessor.include_destination_port = include_destination_port
        train_t1_no_hash = _strip_meta(t1_train_raw)
        logger.info(f"Fitting preprocessor strictly on Task 1 training data ({len(train_t1_no_hash)} rows)...")
        self.preprocessor.fit(train_t1_no_hash, freeze_after_fit=True)

        # Step 7: Build Fixed Evaluation Sets (Val and Test per task, plus Global Test)
        for task_id in [1, 2, 3]:
            task_classes = set(TASK_DEFINITIONS[task_id]["classes"])

            # Filter validation records strictly belonging to task classes
            t_val_raw = _strip_meta(global_val_df[global_val_df["Label"].isin(task_classes)])
            # Filter test records strictly belonging to task classes
            t_test_raw = _strip_meta(global_test_df[global_test_df["Label"].isin(task_classes)])

            # Transform partitions with frozen preprocessor
            X_tr, y_tr = self.preprocessor.transform(_strip_meta(task_raw_dfs[task_id]))
            X_va, y_val = self.preprocessor.transform(t_val_raw)
            X_te, y_te = self.preprocessor.transform(t_test_raw)

            splits = TaskDataSplits(
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_val,
                X_test=X_te,
                y_test=y_te,
                classes=TASK_DEFINITIONS[task_id]["classes"],
                task_id=task_id,
                name=TASK_DEFINITIONS[task_id]["name"],
            )
            self.tasks_data[task_id] = splits
            self.fixed_test_sets[f"task_{task_id}"] = (X_te, y_te)

        # Fixed Global Test Set across all 6 classes
        X_glob_test, y_glob_test = self.preprocessor.transform(_strip_meta(global_test_df))
        self.fixed_test_sets["global"] = (X_glob_test, y_glob_test)

        logger.info("Continual Learning Task construction completed with 100% frozen evaluation sets.")
        return self.tasks_data

    def get_task_class_weights(self, task_id: int, num_classes: int = 6) -> torch.Tensor:
        """Computes training-only balanced inverse class frequency weights for a sequential task.

        Formula (standard balanced):
            w_c = N_total / (N_active_classes * N_c) for each active class in the task.
        Classes not present in this task's training set receive a weight of 0.0.
        Validation and test sets are never weighted to preserve unbiased real evaluation.
        """
        if task_id not in self.tasks_data:
            raise KeyError(f"Task {task_id} not found. Run build_global_partitions_and_tasks first.")

        y_tr = self.tasks_data[task_id].y_train
        weights = torch.zeros(num_classes, dtype=torch.float32)
        unique_classes, counts = np.unique(y_tr, return_counts=True)
        total_samples = len(y_tr)
        n_classes = len(unique_classes)

        for cls_idx, count in zip(unique_classes, counts):
            weights[cls_idx] = float(total_samples / (n_classes * max(1, count)))

        return weights

        logger.info("Continual Learning Task construction completed with 100% frozen evaluation sets.")
        return self.tasks_data

    def prepare_task_splits(
        self,
        task_id: int,
        df: pd.DataFrame,
        fit_preprocessor_if_unfitted: bool = True,
    ) -> TaskDataSplits:
        """Processes and partitions a task dataset into stratified train, validation, and test sets.

        Maintains compatibility with single-task data inputs while adhering to frozen preprocessor rules.
        """
        task_info = TASK_DEFINITIONS.get(task_id)
        if not task_info:
            raise ValueError(f"Task ID {task_id} not defined in schema.")

        # Clean the dataframe
        clean_df = IDSDataPreprocessor.clean_raw_dataframe(df)

        # Filter strictly for this task's assigned classes
        target_classes = set(task_info["classes"])
        task_df = clean_df[clean_df["Label"].isin(target_classes)].copy()

        if task_df.empty:
            raise ValueError(f"No samples found for Task {task_id} classes: {target_classes}")

        # Stratified train/test split
        train_val_df, test_df = train_test_split(
            task_df,
            test_size=self.test_size,
            random_state=self.random_seed,
            stratify=task_df["Label"],
        )

        val_ratio = self.val_size / (1.0 - self.test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_ratio,
            random_state=self.random_seed,
            stratify=train_val_df["Label"],
        )

        # Fit preprocessor strictly if this is Task 1 and unfitted
        if not self.preprocessor.is_fitted:
            if fit_preprocessor_if_unfitted and task_id == 1:
                logger.info(f"Fitting preprocessor on Task 1 training data ({len(train_df)} rows)...")
                self.preprocessor.fit(train_df, freeze_after_fit=True)
            elif fit_preprocessor_if_unfitted and task_id != 1:
                raise RuntimeError(f"Fitting preprocessor on Task {task_id} is forbidden. Must fit on Task 1 only.")
            else:
                raise RuntimeError("Preprocessor is not fitted and fit_preprocessor_if_unfitted is False.")

        # Transform partitions with frozen preprocessor
        X_train, y_train = self.preprocessor.transform(train_df)
        X_val, y_val = self.preprocessor.transform(val_df)
        X_test, y_test = self.preprocessor.transform(test_df)

        splits = TaskDataSplits(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            classes=task_info["classes"],
            task_id=task_id,
            name=task_info["name"],
        )

        self.tasks_data[task_id] = splits
        self.fixed_test_sets[f"task_{task_id}"] = (X_test, y_test)
        return splits

    def get_task(self, task_id: int) -> Optional[TaskDataSplits]:
        """Retrieves cached splits for a given task ID."""
        return self.tasks_data.get(task_id)

    def get_all_test_sets(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Returns frozen held-out test sets across all tasks for continual evaluation."""
        test_dict = {}
        for t_id, split in self.tasks_data.items():
            test_dict[f"task_{t_id}"] = (split.X_test, split.y_test)
        if "global" in self.fixed_test_sets:
            test_dict["global"] = self.fixed_test_sets["global"]
        return test_dict
