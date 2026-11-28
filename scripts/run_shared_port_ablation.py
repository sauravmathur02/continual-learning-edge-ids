"""Executes Destination Port Ablation on the EXACT shared 76-feature partition.

Guarantees 100% sample-level comparability:
- Partitions are established once using 76-feature group hashes (Train: 1,131,592, Val: 249,212, Test: 248,421).
- The exact same row indices and records are used for both 76-feature and 77-feature experiments.
- Evaluates Model A and Model B across seeds 42, 123, 999 on the EXACT same 248,421 test flows.
- Checkpoints saved to models/checkpoints/real_experiments/with_port/
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schema import (
    REQUIRED_BENCHMARK_FILES,
    BENCHMARK_CLASSES,
    GLOBAL_CLASS_TO_IDX,
    clean_column_name,
    normalize_label,
    is_leakage_column,
    TASK_DEFINITIONS,
)
from src.data.preprocessor import IDSDataPreprocessor
from src.data.task_manager import ContinualTaskManager, TaskDataSplits
from src.models.mlp import IDSNet
from src.continual.naive_sequential import NaiveSequentialLearner
from src.continual.ewc_sequential import EWCLearner
from src.continual.reproducibility import compute_mean_std
from src.utils.seed import seed_everything
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.SharedPortAblation")

REPORTS_DIR = Path("experiments/reports")
CHECKPOINTS_BASE = Path("models/checkpoints/real_experiments/with_port")


def main():
    logger.info("=" * 75)
    logger.info("RUNNING DESTINATION PORT ABLATION ON SHARED IMMUTABLE PARTITION")
    logger.info("=" * 75)

    raw_dir = Path("data/raw")
    raw_dfs = [pd.read_csv(raw_dir / fn, low_memory=False) for fn in sorted(REQUIRED_BENCHMARK_FILES)]
    full_raw = pd.concat(raw_dfs, ignore_index=True)
    full_raw.columns = [clean_column_name(c) for c in full_raw.columns]
    if "Fwd Header Length.1" in full_raw.columns:
        full_raw = full_raw.drop(columns=["Fwd Header Length.1"])
    lbl_col = [c for c in full_raw.columns if c.lower() == "label"][0]
    full_raw["Label"] = full_raw[lbl_col].apply(lambda x: normalize_label(str(x)))
    bench_df = full_raw[full_raw["Label"].isin(set(BENCHMARK_CLASSES))].copy()

    # Step 1: Clean raw DataFrame preserving Destination Port
    clean_df = IDSDataPreprocessor.clean_raw_dataframe(
        bench_df,
        remove_duplicates=False,
        remove_leakage=True,
        preserve_timestamp_metadata=True,
        include_destination_port=True,  # Retains Destination Port in clean_df
    )
    clean_df = clean_df[clean_df["Label"].isin(set(BENCHMARK_CLASSES))].copy()

    # Step 2: Establish common 76-feature content hashes (excluding Destination Port from the hash key)
    feature_cols_76 = sorted([
        c for c in clean_df.columns
        if c != "Label" and not str(c).startswith("__") and not is_leakage_column(c, include_destination_port=False)
    ])
    row_hashes = IDSDataPreprocessor.compute_row_hashes(clean_df, feature_cols_76, include_destination_port=False)
    clean_df["__content_hash__"] = row_hashes

    # Step 3: Global hash-level partitioning (identical to primary 76-feature split)
    hash_labels = clean_df.groupby("__content_hash__")["Label"].unique()
    hash_rep = {}
    for h, lbls in hash_labels.items():
        if len(lbls) == 1:
            hash_rep[h] = lbls[0]
        else:
            non_benign = [lbl for lbl in lbls if lbl != "BENIGN"]
            hash_rep[h] = non_benign[0] if non_benign else "BENIGN"

    test_hashes_set, val_hashes_set, train_hashes_set = set(), set(), set()
    rng = np.random.RandomState(42)

    for rep_label in sorted(set(hash_rep.values())):
        rep_hashes = sorted([h for h, r in hash_rep.items() if r == rep_label])
        rng.shuffle(rep_hashes)
        n_tot = len(rep_hashes)
        n_test = max(1, int(n_tot * 0.15))
        n_val = max(1, int(n_tot * 0.15))

        test_hashes_set.update(rep_hashes[:n_test])
        val_hashes_set.update(rep_hashes[n_test : n_test + n_val])
        train_hashes_set.update(rep_hashes[n_test + n_val :])

    global_train_df = clean_df[clean_df["__content_hash__"].isin(train_hashes_set)].copy()
    global_val_df = clean_df[clean_df["__content_hash__"].isin(val_hashes_set)].copy()
    global_test_df = clean_df[clean_df["__content_hash__"].isin(test_hashes_set)].copy()

    logger.info(
        f"Shared Partition: Train={len(global_train_df)}, Val={len(global_val_df)}, Test={len(global_test_df)}"
    )
    assert len(global_train_df) == 1131592, f"Train row mismatch! {len(global_train_df)}"
    assert len(global_val_df) == 249212, f"Val row mismatch! {len(global_val_df)}"
    assert len(global_test_df) == 248421, f"Test row mismatch! {len(global_test_df)}"

    # Step 4: Disjoint BENIGN slicing (identical to primary 76-feature split)
    benign_train = global_train_df[global_train_df["Label"] == "BENIGN"].sample(
        frac=1.0, random_state=42
    ).reset_index(drop=True)

    t1_attack_hashes = set(global_train_df[global_train_df["Label"] == "DoS Hulk"]["__content_hash__"])
    t2_attack_hashes = set(global_train_df[global_train_df["Label"].isin(["PortScan", "DDoS"])]["__content_hash__"])
    t3_attack_hashes = set(global_train_df[global_train_df["Label"].isin(["FTP-Patator", "SSH-Patator"])]["__content_hash__"])

    unique_b_hashes = [h for h in benign_train["__content_hash__"].unique()]
    b1_h, b2_h, b3_h = set(), set(), set()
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
    b2_h.update(neutral_b_hashes[b_chunk : 2 * b_chunk])
    b3_h.update(neutral_b_hashes[2 * b_chunk :])

    benign_train_t1 = benign_train[benign_train["__content_hash__"].isin(b1_h)].copy()
    benign_train_t2 = benign_train[benign_train["__content_hash__"].isin(b2_h)].copy()
    benign_train_t3 = benign_train[benign_train["__content_hash__"].isin(b3_h)].copy()

    # Raw task training sets
    t1_train_raw = pd.concat([benign_train_t1, global_train_df[global_train_df["Label"] == "DoS Hulk"]], ignore_index=True)
    t2_train_raw = pd.concat([benign_train_t2, global_train_df[global_train_df["Label"].isin(["PortScan", "DDoS"])]], ignore_index=True)
    t3_train_raw = pd.concat([benign_train_t3, global_train_df[global_train_df["Label"].isin(["FTP-Patator", "SSH-Patator"])]], ignore_index=True)

    task_raw_dfs = {1: t1_train_raw, 2: t2_train_raw, 3: t3_train_raw}

    def _strip_meta(df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=[c for c in df.columns if str(c).startswith("__")])

    # Step 5: Fit 77-feature preprocessor on Task 1 training data and permanently freeze
    preprocessor_77 = IDSDataPreprocessor(include_destination_port=True)
    train_t1_no_hash = _strip_meta(t1_train_raw)
    logger.info(f"Fitting 77-feature preprocessor strictly on Task 1 training data ({len(train_t1_no_hash)} rows)...")
    preprocessor_77.fit(train_t1_no_hash, freeze_after_fit=True)

    # Step 6: Transform partitions to create 77-feature task splits
    tasks_data_77 = {}
    test_sets_77 = {}

    for task_id in [1, 2, 3]:
        task_classes = set(TASK_DEFINITIONS[task_id]["classes"])
        t_val_raw = _strip_meta(global_val_df[global_val_df["Label"].isin(task_classes)])
        t_test_raw = _strip_meta(global_test_df[global_test_df["Label"].isin(task_classes)])

        X_tr, y_tr = preprocessor_77.transform(_strip_meta(task_raw_dfs[task_id]))
        X_va, y_va = preprocessor_77.transform(t_val_raw)
        X_te, y_te = preprocessor_77.transform(t_test_raw)

        splits = TaskDataSplits(
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            X_test=X_te,
            y_test=y_te,
            classes=TASK_DEFINITIONS[task_id]["classes"],
            task_id=task_id,
            name=TASK_DEFINITIONS[task_id]["name"],
        )
        tasks_data_77[task_id] = splits
        test_sets_77[f"task_{task_id}"] = (X_te, y_te)

    X_glob_test, y_glob_test = preprocessor_77.transform(_strip_meta(global_test_df))
    test_sets_77["global"] = (X_glob_test, y_glob_test)

    input_dim = X_tr.shape[1]
    logger.info(f"Input feature dimension: {input_dim}")
    assert input_dim == 77, f"Expected 77 features, got {input_dim}"
    assert len(X_glob_test) == 248421, f"Expected 248,421 test flows, got {len(X_glob_test)}"

    # Step 7: Train Model A and Model B for 3 seeds on 77 features
    seeds = [42, 123, 999]
    results_model_a = []
    results_model_b = []
    best_lambda = 5000.0

    for seed in seeds:
        logger.info(f"\n================ RUNNING SHARED-PARTITION SEED {seed} (with_port, dim=77) ================")
        seed_everything(seed)

        base_model = IDSNet(
            input_dim=input_dim,
            hidden_dims=[128, 64, 32],
            num_classes=6,
            dropout_rate=0.2,
            normalization="layer_norm",
        )

        # 1. Model A (Naive)
        model_a = base_model.duplicate()
        ckpt_dir_a = CHECKPOINTS_BASE / f"seed_{seed}" / "model_a"
        naive_learner = NaiveSequentialLearner(
            model=model_a,
            learning_rate=0.003,
            epochs_per_task=3,
            batch_size=256,
            device=torch.device("cpu"),
            checkpoints_dir=str(ckpt_dir_a),
        )
        t0_a = time.time()
        summary_a = naive_learner.run_sequence(tasks_data_77, test_sets_77, use_class_weighting=True)
        elapsed_a = time.time() - t0_a

        res_a = {
            "seed": seed,
            "average_accuracy": summary_a["average_accuracy"],
            "backward_transfer": summary_a["backward_transfer"],
            "average_forgetting": summary_a["average_forgetting"],
            "global_accuracy": summary_a["global_accuracies"][-1],
            "global_macro_f1": summary_a["global_f1_scores"][-1],
            "R_matrix": summary_a["R_matrix"],
            "elapsed_sec": round(elapsed_a, 2),
            "final_confusion_matrix": summary_a["global_confusion_matrices"][-1],
        }
        results_model_a.append(res_a)
        logger.info(
            f"[Seed {seed}] Model A (Naive, With Port) -> Avg Acc: {res_a['average_accuracy']*100:.2f}%, "
            f"Forgetting: {res_a['average_forgetting']*100:.2f}%, Global F1: {res_a['global_macro_f1']:.4f} ({elapsed_a:.1f}s)"
        )

        # 2. Model B (EWC)
        model_b = base_model.duplicate()
        ckpt_dir_b = CHECKPOINTS_BASE / f"seed_{seed}" / "model_b"
        ewc_learner = EWCLearner(
            model=model_b,
            lambda_reg=best_lambda,
            learning_rate=0.003,
            epochs_per_task=3,
            batch_size=256,
            device=torch.device("cpu"),
            checkpoints_dir=str(ckpt_dir_b),
            fisher_sample_size=5000,
        )
        t0_b = time.time()
        summary_b = ewc_learner.run_sequence(tasks_data_77, test_sets_77, use_class_weighting=True)
        elapsed_b = time.time() - t0_b

        res_b = {
            "seed": seed,
            "average_accuracy": summary_b["average_accuracy"],
            "backward_transfer": summary_b["backward_transfer"],
            "average_forgetting": summary_b["average_forgetting"],
            "global_accuracy": summary_b["global_accuracies"][-1],
            "global_macro_f1": summary_b["global_f1_scores"][-1],
            "R_matrix": summary_b["R_matrix"],
            "elapsed_sec": round(elapsed_b, 2),
            "final_confusion_matrix": summary_b["global_confusion_matrices"][-1],
        }
        results_model_b.append(res_b)
        logger.info(
            f"[Seed {seed}] Model B (EWC, With Port)   -> Avg Acc: {res_b['average_accuracy']*100:.2f}%, "
            f"Forgetting: {res_b['average_forgetting']*100:.2f}%, Global F1: {res_b['global_macro_f1']:.4f} ({elapsed_b:.1f}s)"
        )

    def aggregate_metrics(res_list):
        return {
            "average_accuracy": compute_mean_std([r["average_accuracy"] for r in res_list]),
            "backward_transfer": compute_mean_std([r["backward_transfer"] for r in res_list]),
            "average_forgetting": compute_mean_std([r["average_forgetting"] for r in res_list]),
            "global_accuracy": compute_mean_std([r["global_accuracy"] for r in res_list]),
            "global_macro_f1": compute_mean_std([r["global_macro_f1"] for r in res_list]),
            "mean_r_matrix": np.mean([np.array(r["R_matrix"]) for r in res_list], axis=0).tolist(),
            "mean_confusion_matrix": np.mean([np.array(r["final_confusion_matrix"]) for r in res_list], axis=0).round().astype(int).tolist(),
        }

    agg_a = aggregate_metrics(results_model_a)
    agg_b = aggregate_metrics(results_model_b)

    output_data = {
        "status": "complete",
        "protocol": "shared_76_feature_partition",
        "input_dim": 77,
        "evaluation_samples": 248421,
        "raw_model_a": results_model_a,
        "raw_model_b": results_model_b,
        "aggregate_model_a": agg_a,
        "aggregate_model_b": agg_b,
    }

    out_json = REPORTS_DIR / "shared_port_ablation_results.json"
    with open(out_json, "w") as f:
        json.dump(output_data, f, indent=2)
    logger.info(f"Saved shared partition ablation results to {out_json}")


if __name__ == "__main__":
    main()

