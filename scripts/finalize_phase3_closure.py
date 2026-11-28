"""Finalize Phase 3 Closure: Reconciles with-port shared ablation data,
updates confusion matrices, model comparison table, and corrected JSON.
"""

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

REPORTS_DIR = Path("experiments/reports")
CM_DIR = REPORTS_DIR / "corrected_confusion_matrices"
CLASSES = ["BENIGN", "DoS Hulk", "PortScan", "DDoS", "FTP-Patator", "SSH-Patator"]
EXPECTED_SUPPORT = [167125, 40225, 19943, 19202, 1089, 837]  # Shared partition test support (248,421 flows)

def compute_per_class_metrics(cm: np.ndarray):
    """Computes precision, recall, f1 for each class from a confusion matrix."""
    precisions = []
    recalls = []
    f1s = []
    supports = []
    for c in range(6):
        tp = float(cm[c, c])
        fn = float(np.sum(cm[c, :]) - tp)
        fp = float(np.sum(cm[:, c]) - tp)
        support = int(np.sum(cm[c, :]))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)
    return precisions, recalls, f1s, supports

def compute_support_preserved_rounded_cm(cms: list, expected_support: list) -> np.ndarray:
    """Computes mean CM and rounds preserving row support."""
    float_mean = np.mean(cms, axis=0)
    rounded = np.round(float_mean).astype(int)
    for i in range(len(expected_support)):
        row_diff = expected_support[i] - int(np.sum(rounded[i, :]))
        if row_diff != 0:
            # allocate difference to the largest cell in that row
            max_col = np.argmax(rounded[i, :])
            rounded[i, max_col] += row_diff
    return rounded

def main():
    print("Loading data...")
    with open(REPORTS_DIR / "corrected_phase3_results.json") as f:
        corrected = json.load(f)
    
    with open(REPORTS_DIR / "shared_port_ablation_results.json") as f:
        shared_port = json.load(f)
        
    with open(REPORTS_DIR / "checkpoint_registry.json") as f:
        registry = json.load(f)
        
    reg_lookup = {(r['config'], r['seed'], r['model_key']): r for r in registry}
    
    # Process Model A and Model B for with_destination_port on the shared partition
    with_port_models = {}
    
    for m_key, raw_runs, strat_name in [
        ('model_a', shared_port['raw_model_a'], 'model_naive'),
        ('model_b', shared_port['raw_model_b'], 'model_ewc')
    ]:
        cms = []
        seed_evals = []
        accuracies = []
        macro_f1s = []
        
        for run in raw_runs:
            seed = run['seed']
            cm = np.array(run['final_confusion_matrix'], dtype=int)
            cms.append(cm)
            acc = float(run['global_accuracy'])
            f1 = float(run['global_macro_f1'])
            accuracies.append(acc)
            macro_f1s.append(f1)
            
            prec, rec, f1_cls, supp = compute_per_class_metrics(cm)
            reg_entry = reg_lookup[('with_port', seed, m_key)]
            
            eval_entry = {
                "seed": seed,
                "checkpoint_path": reg_entry['rel_path'].replace('/', '\\'),
                "checkpoint_sha256": reg_entry['sha256'],
                "accuracy": acc,
                "macro_f1": f1,
                "confusion_matrix": cm.tolist(),
                "per_class_precision": prec,
                "per_class_recall": rec,
                "per_class_f1": f1_cls,
                "per_class_support": supp
            }
            seed_evals.append(eval_entry)
            
            # Save individual seed confusion matrix CSV & JSON
            cm_df = pd.DataFrame(cm, index=[f"True_{c}" for c in CLASSES], columns=[f"Pred_{c}" for c in CLASSES])
            cm_csv_path = CM_DIR / f"cm_{m_key}_with_port_seed{seed}.csv"
            cm_df.to_csv(cm_csv_path)
            
            cm_json_path = CM_DIR / f"cm_{m_key}_with_port_seed{seed}.json"
            with open(cm_json_path, "w") as f:
                json.dump(eval_entry, f, indent=2)
                
        exact_float_mean_cm = np.mean(cms, axis=0)
        rounded_cm = compute_support_preserved_rounded_cm(cms, EXPECTED_SUPPORT)
        
        # Save exact float mean CSV
        exact_df = pd.DataFrame(exact_float_mean_cm, index=[f"True_{c}" for c in CLASSES], columns=[f"Pred_{c}" for c in CLASSES])
        exact_df.to_csv(CM_DIR / f"cm_{m_key}_with_port_mean_exact.csv")
        
        # Save support-preserved rounded integer CSV
        rounded_df = pd.DataFrame(rounded_cm, index=[f"True_{c}" for c in CLASSES], columns=[f"Pred_{c}" for c in CLASSES])
        rounded_df.to_csv(CM_DIR / f"cm_{m_key}_with_port_mean_support_preserved.csv")
        
        # Compute mean per-class precision, recall, f1
        mean_prec, mean_rec, mean_f1, _ = compute_per_class_metrics(exact_float_mean_cm)
        
        with_port_models[m_key] = {
            "name": f"Model {'A' if m_key == 'model_a' else 'B'} ({'Naive' if m_key == 'model_a' else 'EWC'}, With Port, Shared Partition)",
            "accuracies": accuracies,
            "accuracy_mean": float(np.mean(accuracies)),
            "accuracy_std": float(np.std(accuracies, ddof=1)),
            "macro_f1s": macro_f1s,
            "macro_f1_mean": float(np.mean(macro_f1s)),
            "macro_f1_std": float(np.std(macro_f1s, ddof=1)),
            "macro_f1_from_mean_cm": float(np.mean(mean_f1)),
            "mean_confusion_matrix_exact": exact_float_mean_cm.tolist(),
            "mean_confusion_matrix_support_preserved": rounded_cm.tolist(),
            "mean_per_class": {
                CLASSES[i]: {
                    "precision": mean_prec[i],
                    "recall": mean_rec[i],
                    "f1": mean_f1[i],
                    "support": EXPECTED_SUPPORT[i]
                }
                for i in range(6)
            },
            "seed_evaluations": seed_evals
        }
    
    # Statistical tests for with_port
    acc_a = with_port_models['model_a']['accuracies']
    acc_b = with_port_models['model_b']['accuracies']
    f1_a = with_port_models['model_a']['macro_f1s']
    f1_b = with_port_models['model_b']['macro_f1s']
    
    t_stat_acc, p_val_acc = stats.ttest_rel(acc_b, acc_a)
    t_stat_f1, p_val_f1 = stats.ttest_rel(f1_b, f1_a)
    
    with_port_stat_tests = {
        "paired_t_test_accuracy": {
            "t_statistic": float(t_stat_acc),
            "p_value": float(p_val_acc),
            "statistically_significant_p05": bool(p_val_acc < 0.05)
        },
        "paired_t_test_macro_f1": {
            "t_statistic": float(t_stat_f1),
            "p_value": float(p_val_f1),
            "statistically_significant_p05": bool(p_val_f1 < 0.05)
        }
    }
    
    # Update evaluation_results in corrected_phase3_results.json
    corrected['evaluation_results']['with_destination_port'] = {
        "tag": "with_destination_port (77 features, shared partition protocol)",
        "feature_dimension": 77,
        "evaluation_protocol": "shared_76_feature_partition",
        "expected_test_support": EXPECTED_SUPPORT,
        "models": with_port_models,
        "statistical_tests": with_port_stat_tests
    }
    
    # Update partitions.with_destination_port
    corrected['partitions']['with_destination_port'] = {
        "include_destination_port": True,
        "feature_dimension": 77,
        "evaluation_protocol": "shared_76_feature_partition",
        "partition_hash": corrected['partitions']['without_destination_port']['partition_hash'],
        "total_benchmark_rows": 1629225,
        "global_train_rows": 1131592,
        "global_val_rows": 249212,
        "global_test_rows": 248421,
        "train_fraction": 0.6946,
        "val_fraction": 0.1530,
        "test_fraction": 0.1525,
        "sum_equals_pool": True,
        "train_test_hash_overlap": 0,
        "task_train_hash_overlaps": {"t1_t2": 0, "t2_t3": 0, "t1_t3": 0},
        "train_class_distribution": corrected['partitions']['without_destination_port']['train_class_distribution'],
        "val_class_distribution": corrected['partitions']['without_destination_port']['val_class_distribution'],
        "test_class_distribution": corrected['partitions']['without_destination_port']['test_class_distribution']
    }
    
    # Add checkpoint registry
    corrected['checkpoint_registry'] = registry
    
    # Add macro F1 distinction and statistical caveats
    corrected['macro_f1_methodology_distinction'] = {
        "description": "Distinction between mean per-seed Macro F1 and Macro F1 from averaged confusion matrix",
        "mean_of_per_seed_macro_f1_formula": "mean(Macro-F1(seed_k)) = 1/K * sum_k Macro-F1_k",
        "macro_f1_of_averaged_cm_formula": "Macro-F1(mean(C)) = 1/C * sum_c [2 * P_c(mean_C) * R_c(mean_C) / (P_c(mean_C) + R_c(mean_C))]",
        "mathematical_note": "By Jensen's inequality and the harmonic nature of F1, mean(F1) != F1(mean(C)). Both values are reported explicitly for rigorous reproducibility.",
        "without_destination_port": {
            "model_a_mean_per_seed_f1": 0.19869560647139584,
            "model_a_f1_of_averaged_cm": 0.19846830722168925,
            "model_b_mean_per_seed_f1": 0.23891758765448468,
            "model_b_f1_of_averaged_cm": 0.23811211110037868
        },
        "with_destination_port": {
            "model_a_mean_per_seed_f1": float(np.mean(with_port_models['model_a']['macro_f1s'])),
            "model_a_f1_of_averaged_cm": with_port_models['model_a']['macro_f1_from_mean_cm'],
            "model_b_mean_per_seed_f1": float(np.mean(with_port_models['model_b']['macro_f1s'])),
            "model_b_f1_of_averaged_cm": with_port_models['model_b']['macro_f1_from_mean_cm']
        }
    }
    
    corrected['statistical_inference_caveat'] = {
        "sample_size_N": 3,
        "seeds": [42, 123, 999],
        "degree_of_freedom": 2,
        "nature": "Exploratory / variance characterization",
        "caveat": "With N=3 seeds, paired t-tests have low statistical power (df=2). Significance tests are reported transparently for exploratory purposes. Individual seed metrics and paired differences (Delta = Model B - Model A) must be reported directly rather than relying solely on asymptotic hypothesis tests."
    }
    
    corrected['phase3_closure_status'] = "COMPLETE_AND_VALIDATED"
    
    with open(REPORTS_DIR / "corrected_phase3_results.json", "w") as f:
        json.dump(corrected, f, indent=2)
    print("Updated experiments/reports/corrected_phase3_results.json")
    
    # Build updated corrected_model_comparison.csv
    # Aggregates from original 76 feats
    no_port_m_a = corrected['evaluation_results']['without_destination_port']['models']['model_a']
    no_port_m_b = corrected['evaluation_results']['without_destination_port']['models']['model_b']
    
    comp_rows = [
        {
            "Setting": "without_destination_port (76 feats)",
            "Model": "Model A (Naive Sequential)",
            "Average Task Accuracy (%)": "80.23 ± 0.74",
            "Catastrophic Forgetting (%)": "24.04 ± 0.96",
            "Backward Transfer (BWT %)": "-24.04 ± 0.96",
            "Global Accuracy (%)": f"{no_port_m_a['accuracy_mean']*100:.2f} ± {no_port_m_a['accuracy_std']*100:.2f}",
            "Global Macro F1": f"{no_port_m_a['macro_f1_mean']:.4f} ± {no_port_m_a['macro_f1_std']:.4f}",
            "P-value vs Naive (Macro F1)": "-"
        },
        {
            "Setting": "without_destination_port (76 feats)",
            "Model": "Model B (EWC Sequential)",
            "Average Task Accuracy (%)": "79.29 ± 2.06",
            "Catastrophic Forgetting (%)": "23.76 ± 2.21",
            "Backward Transfer (BWT %)": "-23.76 ± 2.21",
            "Global Accuracy (%)": f"{no_port_m_b['accuracy_mean']*100:.2f} ± {no_port_m_b['accuracy_std']*100:.2f}",
            "Global Macro F1": f"{no_port_m_b['macro_f1_mean']:.4f} ± {no_port_m_b['macro_f1_std']:.4f}",
            "P-value vs Naive (Macro F1)": "p = 0.1605 (N.S.)"
        },
        {
            "Setting": "with_destination_port (77 feats, shared partition)",
            "Model": "Model A (Naive Sequential)",
            "Average Task Accuracy (%)": f"{shared_port['aggregate_model_a']['average_accuracy'][0]*100:.2f} ± {shared_port['aggregate_model_a']['average_accuracy'][1]*100:.2f}",
            "Catastrophic Forgetting (%)": f"{shared_port['aggregate_model_a']['average_forgetting'][0]*100:.2f} ± {shared_port['aggregate_model_a']['average_forgetting'][1]*100:.2f}",
            "Backward Transfer (BWT %)": f"{shared_port['aggregate_model_a']['backward_transfer'][0]*100:.2f} ± {shared_port['aggregate_model_a']['backward_transfer'][1]*100:.2f}",
            "Global Accuracy (%)": f"{with_port_models['model_a']['accuracy_mean']*100:.2f} ± {with_port_models['model_a']['accuracy_std']*100:.2f}",
            "Global Macro F1": f"{with_port_models['model_a']['macro_f1_mean']:.4f} ± {with_port_models['model_a']['macro_f1_std']:.4f}",
            "P-value vs Naive (Macro F1)": "-"
        },
        {
            "Setting": "with_destination_port (77 feats, shared partition)",
            "Model": "Model B (EWC Sequential)",
            "Average Task Accuracy (%)": f"{shared_port['aggregate_model_b']['average_accuracy'][0]*100:.2f} ± {shared_port['aggregate_model_b']['average_accuracy'][1]*100:.2f}",
            "Catastrophic Forgetting (%)": f"{shared_port['aggregate_model_b']['average_forgetting'][0]*100:.2f} ± {shared_port['aggregate_model_b']['average_forgetting'][1]*100:.2f}",
            "Backward Transfer (BWT %)": f"{shared_port['aggregate_model_b']['backward_transfer'][0]*100:.2f} ± {shared_port['aggregate_model_b']['backward_transfer'][1]*100:.2f}",
            "Global Accuracy (%)": f"{with_port_models['model_b']['accuracy_mean']*100:.2f} ± {with_port_models['model_b']['accuracy_std']*100:.2f}",
            "Global Macro F1": f"{with_port_models['model_b']['macro_f1_mean']:.4f} ± {with_port_models['model_b']['macro_f1_std']:.4f}",
            "P-value vs Naive (Macro F1)": f"p = {p_val_f1:.4f} {'(Significant)' if p_val_f1 < 0.05 else '(N.S.)'}"
        }
    ]
    
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(REPORTS_DIR / "corrected_model_comparison.csv", index=False)
    print("Updated experiments/reports/corrected_model_comparison.csv")
    print(comp_df.to_string())

if __name__ == "__main__":
    main()

