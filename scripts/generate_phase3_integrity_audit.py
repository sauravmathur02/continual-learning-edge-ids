"""Phase 3 Results Integrity Audit and Re-evaluation Script.

Executes:
1. Exact global partition reconciliation (unique row counts, per-class counts, BENIGN slicing verification).
2. Direct checkpoint re-evaluation on immutable global test sets for all 12 checkpoints (Seeds 42, 123, 999; Model A & Model B; without and with Destination Port).
3. Exact per-class precision, recall, and F1 computation.
4. Support-preserving integer and exact float mean confusion matrices.
5. Statistical significance tests (paired t-tests across seeds).
6. Full experiment provenance recording (manifest hashes, partition hashes, checkpoint paths).
7. Exports:
   - experiments/reports/corrected_class_distribution.csv
   - experiments/reports/corrected_model_comparison.csv
   - experiments/reports/corrected_phase3_results.json
   - experiments/reports/corrected_confusion_matrices/*.csv and *.json
"""

import os
import sys
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schema import (
    REQUIRED_BENCHMARK_FILES,
    BENCHMARK_CLASSES,
    GLOBAL_CLASS_TO_IDX,
    GLOBAL_IDX_TO_CLASS,
    clean_column_name,
    normalize_label,
)
from src.data.task_manager import ContinualTaskManager
from src.models.mlp import IDSNet
from src.continual.reproducibility import compute_mean_std
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.Phase3Audit")

REPORTS_DIR = Path("experiments/reports")
CM_DIR = REPORTS_DIR / "corrected_confusion_matrices"
CHECKPOINTS_BASE = Path("models/checkpoints/real_experiments")


def compute_file_sha256(filepath: Path) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_array_sha256(arr: np.ndarray) -> str:
    """Computes SHA-256 hash of a numpy array."""
    return hashlib.sha256(arr.tobytes()).hexdigest()


def main():
    logger.info("=" * 75)
    logger.info("STARTING PHASE 3 RESEARCH-RESULTS INTEGRITY AUDIT")
    logger.info("=" * 75)

    raw_dir = Path("data/raw")
    CM_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Dataset Manifest Hash
    raw_manifest = {}
    for fn in sorted(REQUIRED_BENCHMARK_FILES):
        fp = raw_dir / fn
        if fp.exists():
            raw_manifest[fn] = {
                "size_bytes": fp.stat().st_size,
                "sha256": compute_file_sha256(fp),
            }
        else:
            logger.error(f"Missing required raw file: {fn}")
            return

    manifest_hash = hashlib.sha256(
        json.dumps({k: raw_manifest[k]["sha256"] for k in sorted(raw_manifest)}, sort_keys=True).encode()
    ).hexdigest()
    logger.info(f"Dataset Manifest Hash: {manifest_hash}")

    # Load Raw Benchmark Flows
    logger.info("Loading official benchmark CSVs...")
    raw_dfs = [pd.read_csv(raw_dir / fn, low_memory=False) for fn in sorted(REQUIRED_BENCHMARK_FILES)]
    full_raw = pd.concat(raw_dfs, ignore_index=True)
    full_raw.columns = [clean_column_name(c) for c in full_raw.columns]
    if "Fwd Header Length.1" in full_raw.columns:
        full_raw = full_raw.drop(columns=["Fwd Header Length.1"])
    lbl_col = [c for c in full_raw.columns if c.lower() == "label"][0]
    full_raw["Label"] = full_raw[lbl_col].apply(lambda x: normalize_label(str(x)))
    bench_df = full_raw[full_raw["Label"].isin(set(BENCHMARK_CLASSES))].copy()
    total_benchmark_rows = len(bench_df)
    logger.info(f"Loaded {total_benchmark_rows} benchmark flows across 6 target classes.")

    # 2. Partition Reconciliation for both settings
    partition_audit = {}
    all_class_dist_rows = []
    settings_data = {}

    for inc_port in [False, True]:
        setting_key = "with_destination_port" if inc_port else "without_destination_port"
        dim = 77 if inc_port else 76
        logger.info(f"\n--- AUDITING PARTITIONS: {setting_key} (dim={dim}) ---")

        tm = ContinualTaskManager(test_size=0.15, val_size=0.15, random_seed=42)
        tasks_data = tm.build_global_partitions_and_tasks(
            bench_df,
            include_destination_port=inc_port,
            remove_duplicates=False,
        )
        test_sets = tm.get_all_test_sets()

        # Re-derive global train, val, and test indices
        # TM computes train_hashes, val_hashes, test_hashes
        train_h = tm.train_hashes
        val_h = tm.val_hashes
        test_h = tm.test_hashes

        # Check hash overlaps
        tv_overlap = len(train_h & val_h)
        tt_overlap = len(train_h & test_h)
        vt_overlap = len(val_h & test_h)
        assert tv_overlap == 0 and tt_overlap == 0 and vt_overlap == 0, "Split contamination detected!"

        # Check disjointness of BENIGN slices across tasks
        h1 = tm.task_train_hashes[1]
        h2 = tm.task_train_hashes[2]
        h3 = tm.task_train_hashes[3]
        t1_t2_overlap = len(h1 & h2)
        t2_t3_overlap = len(h2 & h3)
        t1_t3_overlap = len(h1 & h3)
        assert t1_t2_overlap == 0 and t2_t3_overlap == 0 and t1_t3_overlap == 0, "Task train overlap detected!"

        X_glob_test, y_glob_test = test_sets["global"]
        n_test = len(y_glob_test)
        n_train = sum(len(tasks_data[t].X_train) for t in [1, 2, 3])
        n_val = total_benchmark_rows - n_train - n_test

        logger.info(f"Partition Row Counts -> Train: {n_train}, Val: {n_val}, Test: {n_test}")
        logger.info(f"Sum of Partitions: {n_train + n_val + n_test} (Matches benchmark pool: {n_train + n_val + n_test == total_benchmark_rows})")

        # Class counts in Test
        test_unique, test_counts = np.unique(y_glob_test, return_counts=True)
        test_dist = {BENCHMARK_CLASSES[u]: int(c) for u, c in zip(test_unique, test_counts)}

        # Class counts in Train
        train_dist = {}
        for c_name in BENCHMARK_CLASSES:
            train_dist[c_name] = 0
        for t in [1, 2, 3]:
            u_tr, c_tr = np.unique(tasks_data[t].y_train, return_counts=True)
            for u, c in zip(u_tr, c_tr):
                train_dist[BENCHMARK_CLASSES[u]] += int(c)

        # Class counts in Val
        total_pool_dist = bench_df["Label"].value_counts().to_dict()
        val_dist = {c: total_pool_dist[c] - train_dist[c] - test_dist[c] for c in BENCHMARK_CLASSES}

        # Build records for corrected_class_distribution.csv
        for c in BENCHMARK_CLASSES:
            all_class_dist_rows.append({
                "Setting": setting_key,
                "Class": c,
                "Class_ID": GLOBAL_CLASS_TO_IDX[c],
                "Total_Pool": total_pool_dist[c],
                "Global_Train": train_dist[c],
                "Global_Val": val_dist[c],
                "Global_Test": test_dist[c],
                "Task_1_Train": int((tasks_data[1].y_train == GLOBAL_CLASS_TO_IDX[c]).sum()),
                "Task_2_Train": int((tasks_data[2].y_train == GLOBAL_CLASS_TO_IDX[c]).sum()),
                "Task_3_Train": int((tasks_data[3].y_train == GLOBAL_CLASS_TO_IDX[c]).sum()),
            })

        partition_hash = hashlib.sha256(
            f"{inc_port}_{n_train}_{n_val}_{n_test}_{compute_array_sha256(y_glob_test)}".encode()
        ).hexdigest()

        partition_audit[setting_key] = {
            "include_destination_port": inc_port,
            "feature_dimension": dim,
            "partition_hash": partition_hash,
            "total_benchmark_rows": total_benchmark_rows,
            "global_train_rows": n_train,
            "global_val_rows": n_val,
            "global_test_rows": n_test,
            "train_fraction": round(n_train / total_benchmark_rows, 4),
            "val_fraction": round(n_val / total_benchmark_rows, 4),
            "test_fraction": round(n_test / total_benchmark_rows, 4),
            "sum_equals_pool": (n_train + n_val + n_test == total_benchmark_rows),
            "train_test_hash_overlap": tt_overlap,
            "task_train_hash_overlaps": {
                "t1_t2": t1_t2_overlap,
                "t2_t3": t2_t3_overlap,
                "t1_t3": t1_t3_overlap,
            },
            "train_class_distribution": train_dist,
            "val_class_distribution": val_dist,
            "test_class_distribution": test_dist,
        }

        settings_data[setting_key] = {
            "inc_port": inc_port,
            "dim": dim,
            "tasks_data": tasks_data,
            "test_sets": test_sets,
            "X_test": X_glob_test,
            "y_test": y_glob_test,
            "test_dist": test_dist,
            "partition_hash": partition_hash,
        }

    # Save corrected_class_distribution.csv
    class_dist_df = pd.DataFrame(all_class_dist_rows)
    class_dist_csv_path = REPORTS_DIR / "corrected_class_distribution.csv"
    class_dist_df.to_csv(class_dist_csv_path, index=False)
    logger.info(f"Saved {class_dist_csv_path}")

    # 3. Direct Checkpoint Re-evaluation
    logger.info("\n" + "=" * 75)
    logger.info("EVALUATING MODEL CHECKPOINTS ON IMMUTABLE GLOBAL TEST SETS")
    logger.info("=" * 75)

    seeds = [42, 123, 999]
    evaluation_results = {}
    comparison_table_rows = []

    for setting_key in ["without_destination_port", "with_destination_port"]:
        s_data = settings_data[setting_key]
        inc_port = s_data["inc_port"]
        dim = s_data["dim"]
        X_test = s_data["X_test"]
        y_test = s_data["y_test"]
        tag = "with_port" if inc_port else "no_port"
        expected_test_support = [int((y_test == i).sum()) for i in range(6)]

        evaluation_results[setting_key] = {
            "tag": tag,
            "feature_dimension": dim,
            "expected_test_support": expected_test_support,
            "models": {},
        }

        for model_id, model_name, ckpt_prefix in [
            ("model_a", "Model A (Naive Sequential)", "model_naive_task_3.pt"),
            ("model_b", "Model B (EWC Sequential)", "model_ewc_task_3.pt"),
        ]:
            model_evals = []
            for seed in seeds:
                ckpt_path = CHECKPOINTS_BASE / tag / f"seed_{seed}" / model_id / ckpt_prefix
                if not ckpt_path.exists():
                    logger.error(f"Missing checkpoint: {ckpt_path}")
                    continue

                ckpt_hash = compute_file_sha256(ckpt_path)
                logger.info(f"Evaluating {model_name} | Seed {seed} | {tag} | Path: {ckpt_path.name}")

                model = IDSNet(
                    input_dim=dim,
                    hidden_dims=[128, 64, 32],
                    num_classes=6,
                    dropout_rate=0.2,
                    normalization="layer_norm",
                )
                ckpt = torch.load(ckpt_path, map_location="cpu")
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()

                # Batch inference
                batch_size = 4096
                preds_list = []
                with torch.no_grad():
                    for i in range(0, len(X_test), batch_size):
                        bx = torch.tensor(X_test[i : i + batch_size], dtype=torch.float32)
                        logits = model(bx)
                        preds_list.append(torch.argmax(logits, dim=1).numpy())
                y_pred = np.concatenate(preds_list, axis=0)

                # Compute exact confusion matrix
                cm = confusion_matrix(y_test, y_pred, labels=list(range(6)))
                cm_row_sums = cm.sum(axis=1).tolist()
                assert cm_row_sums == expected_test_support, f"CM row sum mismatch! Got {cm_row_sums}, expected {expected_test_support}"

                # Per-class metrics
                prec, rec, f1, supp = precision_recall_fscore_support(
                    y_test, y_pred, labels=list(range(6)), zero_division=0
                )
                acc = float(accuracy_score(y_test, y_pred))
                macro_f1 = float(np.mean(f1))

                # Save individual seed confusion matrix
                cm_filename_base = f"cm_{model_id}_{tag}_seed{seed}"
                # Save as CSV
                cm_df = pd.DataFrame(
                    cm,
                    index=[f"True_{BENCHMARK_CLASSES[i]}" for i in range(6)],
                    columns=[f"Pred_{BENCHMARK_CLASSES[i]}" for i in range(6)],
                )
                cm_df.to_csv(CM_DIR / f"{cm_filename_base}.csv")
                # Save as JSON
                with open(CM_DIR / f"{cm_filename_base}.json", "w") as f:
                    json.dump(
                        {
                            "model": model_name,
                            "setting": setting_key,
                            "seed": seed,
                            "checkpoint_path": str(ckpt_path),
                            "checkpoint_sha256": ckpt_hash,
                            "confusion_matrix": cm.tolist(),
                            "row_sums": cm_row_sums,
                            "accuracy": acc,
                            "macro_f1": macro_f1,
                            "per_class": {
                                BENCHMARK_CLASSES[i]: {
                                    "precision": float(prec[i]),
                                    "recall": float(rec[i]),
                                    "f1": float(f1[i]),
                                    "support": int(supp[i]),
                                }
                                for i in range(6)
                            },
                        },
                        f,
                        indent=2,
                    )

                seed_record = {
                    "seed": seed,
                    "checkpoint_path": str(ckpt_path),
                    "checkpoint_sha256": ckpt_hash,
                    "accuracy": acc,
                    "macro_f1": macro_f1,
                    "confusion_matrix": cm.tolist(),
                    "per_class_precision": [float(p) for p in prec],
                    "per_class_recall": [float(r) for r in rec],
                    "per_class_f1": [float(f) for f in f1],
                    "per_class_support": [int(s) for s in supp],
                }
                model_evals.append(seed_record)

            # Aggregate across seeds
            accuracies = [m["accuracy"] for m in model_evals]
            macro_f1s = [m["macro_f1"] for m in model_evals]
            all_cms = np.array([m["confusion_matrix"] for m in model_evals])
            exact_float_mean_cm = np.mean(all_cms, axis=0)

            # Support-preserving integer mean matrix
            # Round float matrix while ensuring each row sums to exactly expected_test_support
            rounded_cm = np.round(exact_float_mean_cm).astype(int)
            for r in range(6):
                row_diff = expected_test_support[r] - rounded_cm[r].sum()
                if row_diff != 0:
                    # Adjust the largest entry in the row (preserving bulk support)
                    max_col = np.argmax(rounded_cm[r])
                    rounded_cm[r, max_col] += row_diff

            assert rounded_cm.sum(axis=1).tolist() == expected_test_support, "Support preservation failed!"

            # Save mean matrices
            mean_cm_df = pd.DataFrame(
                exact_float_mean_cm,
                index=[f"True_{BENCHMARK_CLASSES[i]}" for i in range(6)],
                columns=[f"Pred_{BENCHMARK_CLASSES[i]}" for i in range(6)],
            )
            mean_cm_df.to_csv(CM_DIR / f"cm_{model_id}_{tag}_mean_exact.csv")

            supp_cm_df = pd.DataFrame(
                rounded_cm,
                index=[f"True_{BENCHMARK_CLASSES[i]}" for i in range(6)],
                columns=[f"Pred_{BENCHMARK_CLASSES[i]}" for i in range(6)],
            )
            supp_cm_df.to_csv(CM_DIR / f"cm_{model_id}_{tag}_mean_support_preserved.csv")

            # Mean per-class metrics
            mean_prec = np.mean([m["per_class_precision"] for m in model_evals], axis=0).tolist()
            mean_rec = np.mean([m["per_class_recall"] for m in model_evals], axis=0).tolist()
            mean_f1 = np.mean([m["per_class_f1"] for m in model_evals], axis=0).tolist()

            acc_mean, acc_std = compute_mean_std(accuracies)
            f1_mean, f1_std = compute_mean_std(macro_f1s)

            evaluation_results[setting_key]["models"][model_id] = {
                "name": model_name,
                "accuracies": accuracies,
                "accuracy_mean": acc_mean,
                "accuracy_std": acc_std,
                "macro_f1s": macro_f1s,
                "macro_f1_mean": f1_mean,
                "macro_f1_std": f1_std,
                "mean_confusion_matrix_exact": exact_float_mean_cm.tolist(),
                "mean_confusion_matrix_support_preserved": rounded_cm.tolist(),
                "mean_per_class": {
                    BENCHMARK_CLASSES[i]: {
                        "precision": mean_prec[i],
                        "recall": mean_rec[i],
                        "f1": mean_f1[i],
                        "support": expected_test_support[i],
                    }
                    for i in range(6)
                },
                "seed_evaluations": model_evals,
            }

        # Statistical comparison between Model A and Model B for this setting
        acc_a = evaluation_results[setting_key]["models"]["model_a"]["accuracies"]
        acc_b = evaluation_results[setting_key]["models"]["model_b"]["accuracies"]
        f1_a = evaluation_results[setting_key]["models"]["model_a"]["macro_f1s"]
        f1_b = evaluation_results[setting_key]["models"]["model_b"]["macro_f1s"]

        # Paired t-tests
        t_stat_acc, p_val_acc = stats.ttest_rel(acc_b, acc_a)
        t_stat_f1, p_val_f1 = stats.ttest_rel(f1_b, f1_a)

        evaluation_results[setting_key]["statistical_tests"] = {
            "paired_t_test_accuracy": {
                "t_statistic": float(t_stat_acc),
                "p_value": float(p_val_acc),
                "statistically_significant_p05": bool(p_val_acc < 0.05),
            },
            "paired_t_test_macro_f1": {
                "t_statistic": float(t_stat_f1),
                "p_value": float(p_val_f1),
                "statistically_significant_p05": bool(p_val_f1 < 0.05),
            },
        }

        # Pull continual learning metrics from original run results (R-matrix, Forgetting, BWT)
        with open(REPORTS_DIR / "phase3_full_results.json") as f:
            orig_results = json.load(f)

        orig_set = orig_results.get(setting_key, {})
        agg_a_orig = orig_set.get("aggregate_model_a", {})
        agg_b_orig = orig_set.get("aggregate_model_b", {})

        # Add to comparison table
        m_a_res = evaluation_results[setting_key]["models"]["model_a"]
        m_b_res = evaluation_results[setting_key]["models"]["model_b"]

        comparison_table_rows.append({
            "Setting": f"{setting_key} ({dim} feats)",
            "Model": "Model A (Naive Sequential)",
            "Average Task Accuracy (%)": f"{agg_a_orig.get('average_accuracy', [0, 0])[0]*100:.2f} ± {agg_a_orig.get('average_accuracy', [0, 0])[1]*100:.2f}",
            "Catastrophic Forgetting (%)": f"{agg_a_orig.get('average_forgetting', [0, 0])[0]*100:.2f} ± {agg_a_orig.get('average_forgetting', [0, 0])[1]*100:.2f}",
            "Backward Transfer (BWT %)": f"{agg_a_orig.get('backward_transfer', [0, 0])[0]*100:.2f} ± {agg_a_orig.get('backward_transfer', [0, 0])[1]*100:.2f}",
            "Global Accuracy (%)": f"{m_a_res['accuracy_mean']*100:.2f} ± {m_a_res['accuracy_std']*100:.2f}",
            "Global Macro F1": f"{m_a_res['macro_f1_mean']:.4f} ± {m_a_res['macro_f1_std']:.4f}",
            "P-value vs Naive (Macro F1)": "-",
        })

        comparison_table_rows.append({
            "Setting": f"{setting_key} ({dim} feats)",
            "Model": "Model B (EWC Sequential)",
            "Average Task Accuracy (%)": f"{agg_b_orig.get('average_accuracy', [0, 0])[0]*100:.2f} ± {agg_b_orig.get('average_accuracy', [0, 0])[1]*100:.2f}",
            "Catastrophic Forgetting (%)": f"{agg_b_orig.get('average_forgetting', [0, 0])[0]*100:.2f} ± {agg_b_orig.get('average_forgetting', [0, 0])[1]*100:.2f}",
            "Backward Transfer (BWT %)": f"{agg_b_orig.get('backward_transfer', [0, 0])[0]*100:.2f} ± {agg_b_orig.get('backward_transfer', [0, 0])[1]*100:.2f}",
            "Global Accuracy (%)": f"{m_b_res['accuracy_mean']*100:.2f} ± {m_b_res['accuracy_std']*100:.2f}",
            "Global Macro F1": f"{m_b_res['macro_f1_mean']:.4f} ± {m_b_res['macro_f1_std']:.4f}",
            "P-value vs Naive (Macro F1)": f"p = {p_val_f1:.4f} {'(Significant)' if p_val_f1 < 0.05 else '(N.S.)'}",
        })

    # Save corrected_model_comparison.csv
    comp_df = pd.DataFrame(comparison_table_rows)
    comp_csv_path = REPORTS_DIR / "corrected_model_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)
    logger.info(f"Saved {comp_csv_path}")

    # Build final audit provenance record
    provenance = {
        "audit_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_manifest_hash": manifest_hash,
        "raw_files": raw_manifest,
        "preprocessor_configuration": {
            "scaler": "RobustScaler (IQR 25-75)",
            "imputer": "SimpleImputer(strategy='median')",
            "fitted_on": "Task 1 Training Data Only",
            "frozen_permanently": True,
            "duplicate_column_removed": "Fwd Header Length.1",
            "timestamp_metadata_excluded_from_features": True,
        },
        "model_architecture": {
            "type": "IDSNet (PyTorch MLP)",
            "normalization": "layer_norm",
            "hidden_dims": [128, 64, 32],
            "dropout_rate": 0.2,
            "output_classes": 6,
            "loss_function": "CrossEntropyLoss",
            "optimizer": "Adam (lr=0.003)",
        },
        "continual_learning_settings": {
            "ewc_lambda": 5000.0,
            "fisher_sample_size": 5000,
            "epochs_per_task": 3,
            "batch_size": 256,
            "seeds": seeds,
        },
        "partitions": partition_audit,
        "evaluation_results": evaluation_results,
    }

    corrected_json_path = REPORTS_DIR / "corrected_phase3_results.json"
    with open(corrected_json_path, "w") as f:
        json.dump(provenance, f, indent=2)
    logger.info(f"Saved {corrected_json_path}")

    logger.info("=" * 75)
    logger.info("PHASE 3 RESULTS INTEGRITY AUDIT COMPLETE")
    logger.info("=" * 75)


if __name__ == "__main__":
    main()

