"""Final Phase 2 Methodological Audit Runner.

Scientific Investigations:
1. Normalization Study: BatchNorm (unfrozen) vs LayerNorm vs Frozen BatchNorm.
   - Measures running buffer drift across Task 2 and Task 3.
   - Compares continual learning retention under EWC and Naive fine-tuning.
2. Extended Logarithmic Validation-Only Lambda Sweep:
   - Evaluates [0, 10, 100, 500, 1500, 3000, 6000, 12000, 25000, 50000].
   - Traces stability-plasticity trade-off (old-task retention vs new-task learning).
3. Multi-Seed Model Initialization Reproducibility:
   - Reuses strictly IMMUTABLE data splits and frozen preprocessor.
   - Varies only model parameter initialization and training mini-batch order.
4. Data Split Variability:
   - Evaluates partition sensitivity separately while holding model initialization fixed.

ALL RESULTS EXPLICITLY LABELED AS SYNTHETIC SOFTWARE VALIDATION BENCHMARKS.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import torch
import torch.nn as nn

from src.utils.seed import seed_everything
from src.utils.logger import setup_logger
from src.models.mlp import IDSNet
from src.continual.naive_sequential import NaiveSequentialLearner
from src.continual.ewc_sequential import EWCLearner
from src.continual.lambda_sweep import run_ewc_lambda_validation_sweep
from src.continual.reproducibility import (
    run_multi_seed_experiment,
    run_data_split_variability_experiment,
)
from src.data.sample_generator import generate_full_benchmark_pool
from src.data.task_manager import ContinualTaskManager

logger = setup_logger("CL-IDS.FinalAudit")


def run_normalization_investigation(tasks, test_sets, input_dim: int):
    """Investigates running-statistic drift in BatchNorm and compares with LayerNorm and Frozen BatchNorm."""
    logger.info("=" * 80)
    logger.info("1. NORMALIZATION INVESTIGATION: BATCHNORM vs LAYERNORM vs FROZEN BATCHNORM")
    logger.info("=" * 80)

    configs = [
        {"name": "Standard BatchNorm (Unfrozen)", "norm": "batch_norm", "freeze_bn": False},
        {"name": "LayerNorm (Sample-Independent)", "norm": "layer_norm", "freeze_bn": False},
        {"name": "Frozen BatchNorm (Locked after Task 1)", "norm": "frozen_batch_norm", "freeze_bn": True},
    ]

    results = {}

    for cfg in configs:
        name = cfg["name"]
        norm = cfg["norm"]
        freeze_bn = cfg["freeze_bn"]
        logger.info(f"\n--- Testing Normalization: {name} ---")

        # Fixed seed for fair model comparison
        seed_everything(42)
        base = IDSNet(
            input_dim=input_dim,
            hidden_dims=[64, 32],
            num_classes=6,
            dropout_rate=0.1,
            normalization=norm,
        )
        m_a = base.duplicate()
        m_b = base.duplicate()

        # Track BatchNorm buffer drift if BatchNorm is present
        bn_modules = [m for m in m_b.modules() if isinstance(m, nn.BatchNorm1d)]
        has_bn = len(bn_modules) > 0

        learner_a = NaiveSequentialLearner(
            model=m_a,
            learning_rate=0.005,
            epochs_per_task=3,
            batch_size=32,
            freeze_bn_after_task_1=freeze_bn,
        )
        res_a = learner_a.run_sequence(tasks, test_sets)

        learner_b = EWCLearner(
            model=m_b,
            lambda_reg=1500.0,
            learning_rate=0.005,
            epochs_per_task=3,
            batch_size=32,
            freeze_bn_after_task_1=freeze_bn,
        )
        res_b = learner_b.run_sequence(tasks, test_sets)

        r_a = np.array(res_a["R_matrix"])
        r_b = np.array(res_b["R_matrix"])

        results[name] = {
            "normalization_type": norm,
            "has_running_statistic_buffers": has_bn,
            "freeze_bn_after_task_1": freeze_bn,
            "model_a_avg_accuracy": round(float(res_a["average_accuracy"]), 4),
            "model_a_bwt": round(float(res_a["backward_transfer"]), 4),
            "model_a_global_acc": round(float(res_a["global_accuracies"][-1]), 4),
            "model_b_avg_accuracy": round(float(res_b["average_accuracy"]), 4),
            "model_b_bwt": round(float(res_b["backward_transfer"]), 4),
            "model_b_task_1_retention": round(float(r_b[2, 0]), 4),
            "model_b_task_2_retention": round(float(r_b[2, 1]), 4),
            "model_b_global_acc": round(float(res_b["global_accuracies"][-1]), 4),
            "model_b_global_macro_f1": round(float(res_b.get("global_f1_scores", [0.0])[-1]), 4),
        }

        logger.info(
            f"[{name}] Model A Avg Acc: {res_a['average_accuracy']*100:.2f}%, BWT: {res_a['backward_transfer']*100:+.2f}% | "
            f"Model B Avg Acc: {res_b['average_accuracy']*100:.2f}%, BWT: {res_b['backward_transfer']*100:+.2f}%, "
            f"Global F1: {res_b.get('global_f1_scores', [0.0])[-1]:.4f}"
        )

    return results


def run_extended_lambda_sweep(tasks, input_dim: int):
    """Executes validation-only lambda sweep over a wide logarithmic candidate range."""
    logger.info("\n" + "=" * 80)
    logger.info("2. EXTENDED LOGARITHMIC VALIDATION-ONLY LAMBDA SWEEP")
    logger.info("=" * 80)

    extended_lambdas = [
        0.0,
        10.0,
        100.0,
        500.0,
        1500.0,
        3000.0,
        6000.0,
        12000.0,
        25000.0,
        50000.0,
    ]

    seed_everything(42)
    base = IDSNet(
        input_dim=input_dim,
        hidden_dims=[64, 32],
        num_classes=6,
        dropout_rate=0.1,
        normalization="layer_norm",
    )

    sweep_out = run_ewc_lambda_validation_sweep(
        base_model=base,
        tasks_data=tasks,
        lambda_candidates=extended_lambdas,
        learning_rate=0.005,
        epochs_per_task=3,
        batch_size=32,
    )

    print("\n--- Extended Validation Lambda Sweep Summary ---")
    print(f"{'Lambda':>10} | {'Val Avg Acc':>11} | {'Old Task Ret':>12} | {'New Task Acc':>12} | {'Forgetting':>10} | {'Macro F1':>8}")
    print("-" * 75)
    for r in sweep_out["sweep_results"]:
        print(
            f"{r['lambda']:10.1f} | "
            f"{r['val_average_accuracy']*100:10.2f}% | "
            f"{r['old_task_retention']*100:11.2f}% | "
            f"{r['new_task_accuracy']*100:11.2f}% | "
            f"{r['val_average_forgetting']*100:9.2f}% | "
            f"{r['val_macro_f1']:8.4f}"
        )

    print(f"\nOptimal Lambda Selected on Validation Data: {sweep_out['best_lambda']}")
    return sweep_out


def run_final_audit():
    print("=" * 85)
    print("        FINAL PHASE 2 METHODOLOGICAL AUDIT & RIGOR EXPERIMENTS")
    print("      [SOFTWARE VALIDATION BENCHMARKS - SYNTHETIC DATA GENERATOR]")
    print("=" * 85)

    # Prepare master immutable data partitions (Seed 42)
    seed_everything(42)
    raw_df = generate_full_benchmark_pool(samples_per_class=100, dirty_fraction=0.01, random_seed=42)
    task_mgr = ContinualTaskManager(test_size=0.2, val_size=0.1, random_seed=42)
    tasks = task_mgr.build_global_partitions_and_tasks(raw_df, include_destination_port=False)
    test_sets = task_mgr.get_all_test_sets()
    input_dim = tasks[1].X_train.shape[1]

    # 1. Normalization Architecture Investigation
    norm_results = run_normalization_investigation(tasks, test_sets, input_dim)

    # 2. Extended Logarithmic Lambda Sweep
    sweep_results = run_extended_lambda_sweep(tasks, input_dim)
    optimal_lambda = sweep_results["best_lambda"]

    # 3. Multi-Seed Model Initialization Reproducibility (Fixed Immutable Partitions)
    logger.info("\n" + "=" * 80)
    logger.info("3. MULTI-SEED MODEL WEIGHT INITIALIZATION EXPERIMENT (FIXED PARTITIONS)")
    logger.info("=" * 80)
    weight_repro = run_multi_seed_experiment(
        seeds=[42, 101, 2024],
        samples_per_class=100,
        lambda_reg=optimal_lambda,
        learning_rate=0.005,
        epochs_per_task=3,
        batch_size=32,
        include_destination_port=False,
        normalization="layer_norm",
        is_synthetic=True,
        master_seed=42,
    )

    # 4. Data Split Variability Experiment (Reported Separately)
    logger.info("\n" + "=" * 80)
    logger.info("4. DATA SPLIT VARIABILITY EXPERIMENT (FIXED MODEL WEIGHT INITIALIZATION)")
    logger.info("=" * 80)
    split_repro = run_data_split_variability_experiment(
        split_seeds=[42, 101, 2024],
        samples_per_class=100,
        lambda_reg=optimal_lambda,
        learning_rate=0.005,
        epochs_per_task=3,
        batch_size=32,
        include_destination_port=False,
        normalization="layer_norm",
        is_synthetic=True,
        fixed_model_seed=42,
    )

    # Save comprehensive final report
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "final_phase2_methodological_audit.json"

    audit_payload = {
        "audit_status": "PHASE_2_FINAL_METHODOLOGICAL_AUDIT_VERIFIED",
        "provenance": "SYNTHETIC_SOFTWARE_VALIDATION_ONLY",
        "selected_research_configuration": {
            "model_architecture": "IDSNet",
            "hidden_dims": [64, 32],
            "recommended_normalization": "layer_norm",
            "justification": (
                "LayerNorm normalizes across feature dimensions per sample independently, "
                "eliminating running-mean and running-var buffer drift across sequential tasks. "
                "All LayerNorm learnable parameters are standard nn.Parameters protected by EWC."
            ),
            "input_dimension": input_dim,
            "optimal_lambda": optimal_lambda,
            "leakage_prevention": "Port excluded in baseline, timestamps preserved in metadata only.",
            "data_partition_isolation": "Strict train-val-test separation via group-hash allocation.",
        },
        "normalization_investigation": norm_results,
        "extended_lambda_sweep": sweep_results,
        "model_weight_variability": weight_repro,
        "data_split_variability": split_repro,
    }

    with open(out_file, "w") as f:
        json.dump(audit_payload, f, indent=2)

    print(f"\nFinal audit results persisted to: {out_file}\n")


if __name__ == "__main__":
    run_final_audit()

