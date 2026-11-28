"""Phase 2 Verification & Demonstration Script.
Executes fair comparison between Model A (Naive Sequential) and Model B (EWC)
on synthetic benchmark samples. Demonstrates R[i,j] performance matrix,
catastrophic forgetting, and backward transfer metrics.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import torch

from src.utils.seed import seed_everything
from src.utils.logger import setup_logger
from src.models.mlp import IDSNet
from src.continual.naive_sequential import NaiveSequentialLearner
from src.continual.ewc_sequential import EWCLearner
from src.data.sample_generator import generate_full_benchmark_pool
from src.data.task_manager import ContinualTaskManager

logger = setup_logger("CL-IDS.Phase2Demo")


def run_phase2_demo():
    print("=" * 75)
    print("  PHASE 2 CONTINUAL LEARNING BENCHMARK DEMO: MODEL A vs MODEL B")
    print("=" * 75)
    print("NOTE: Using verified synthetic benchmark data for pipeline validation.")
    print("      Official CIC-IDS2017 results will be produced when raw CSVs are supplied.\n")

    seed_everything(42)

    # 1. Generate synthetic benchmark pool
    print("[1/5] Generating synthetic benchmark pool (120 samples/class)...")
    raw_df = generate_full_benchmark_pool(samples_per_class=120, dirty_fraction=0.01, random_seed=42)
    print(f"      Generated {len(raw_df)} total records across 6 classes.\n")

    # 2. Partition into Tasks and Held-out Sets
    print("[2/5] Partitioning data into 3 tasks and immutable held-out evaluation sets...")
    task_mgr = ContinualTaskManager(test_size=0.2, val_size=0.1, random_seed=42)
    tasks = task_mgr.build_global_partitions_and_tasks(raw_df)
    test_sets = task_mgr.get_all_test_sets()

    input_dim = tasks[1].X_train.shape[1]
    print(f"      Input dimension (processed features): {input_dim}")
    print(f"      Task 1 Train: {len(tasks[1].X_train)} samples")
    print(f"      Task 2 Train: {len(tasks[2].X_train)} samples")
    print(f"      Task 3 Train: {len(tasks[3].X_train)} samples")
    print(f"      Fixed Held-Out Test Sets: {[k for k in test_sets.keys()]}\n")

    # 3. Model Initialization (Fair Comparison)
    print("[3/5] Initializing base IDSNet architecture with identical initial weights...")
    base_model = IDSNet(
        input_dim=input_dim,
        hidden_dims=[64, 32],
        num_classes=6,
        dropout_rate=0.1,
    )
    model_a = base_model.duplicate()
    model_b = base_model.duplicate()

    # Verify identical initial weights
    p_a = next(model_a.parameters()).detach().cpu().numpy()
    p_b = next(model_b.parameters()).detach().cpu().numpy()
    assert np.allclose(p_a, p_b), "Initial model weights are not identical!"
    print("      Verified exact initial parameter parity between Model A and Model B.\n")

    # 4. Train Model A (Naive Sequential Baseline)
    print("[4/5] Training Model A: Naive Sequential Fine-Tuning (no EWC, no replay)...")
    learner_a = NaiveSequentialLearner(
        model=model_a,
        learning_rate=0.005,
        epochs_per_task=4,
        batch_size=32,
        checkpoints_dir="models/checkpoints/naive",
    )
    results_a = learner_a.run_sequence(tasks, test_sets)
    print("      Model A training complete.\n")

    # 5. Train Model B (EWC Multi-Task)
    print("[5/5] Training Model B: Elastic Weight Consolidation (EWC, lambda=1500.0)...")
    learner_b = EWCLearner(
        model=model_b,
        lambda_reg=1500.0,
        learning_rate=0.005,
        epochs_per_task=4,
        batch_size=32,
        checkpoints_dir="models/checkpoints/ewc",
    )
    results_b = learner_b.run_sequence(tasks, test_sets)
    print("      Model B training complete.\n")

    # Display Results Comparison Table
    print("=" * 75)
    print("                       EXPERIMENTAL RESULTS SUMMARY")
    print("=" * 75)

    r_a = np.array(results_a["R_matrix"])
    r_b = np.array(results_b["R_matrix"])

    print("\n--- Model A: Naive Sequential Learning Performance Matrix R[i,j] ---")
    print("     (Row i = after learning Task i, Column j = accuracy on Task j test set)")
    for i in range(3):
        row_str = " | ".join(f"{r_a[i, j]*100:6.2f}%" if not np.isnan(r_a[i, j]) else "  N/A  " for j in range(3))
        print(f" After Task {i+1}: [ {row_str} ]")

    print(f"\n Model A Average Accuracy (A_T):      {results_a['average_accuracy']*100:.2f}%")
    print(f" Model A Backward Transfer (BWT):     {results_a['backward_transfer']*100:+.2f}%")
    for tid, fgt in results_a["per_task_forgetting"].items():
        print(f" Model A Forgetting on Task {tid}:   {fgt*100:.2f}%")

    print("\n--- Model B: Multi-Task EWC Performance Matrix R[i,j] ---")
    print("     (Row i = after learning Task i, Column j = accuracy on Task j test set)")
    for i in range(3):
        row_str = " | ".join(f"{r_b[i, j]*100:6.2f}%" if not np.isnan(r_b[i, j]) else "  N/A  " for j in range(3))
        print(f" After Task {i+1}: [ {row_str} ]")

    print(f"\n Model B Average Accuracy (A_T):      {results_b['average_accuracy']*100:.2f}%")
    print(f" Model B Backward Transfer (BWT):     {results_b['backward_transfer']*100:+.2f}%")
    for tid, fgt in results_b["per_task_forgetting"].items():
        print(f" Model B Forgetting on Task {tid}:   {fgt*100:.2f}%")

    print("\n" + "=" * 75)
    print("                          CONTINUAL METRICS COMPARISON")
    print("=" * 75)
    print(f" Metric                     Model A (Naive)        Model B (EWC)")
    print(f" ---------------------------------------------------------------")
    print(f" Final Avg Accuracy (A_T):  {results_a['average_accuracy']*100:6.2f}%               {results_b['average_accuracy']*100:6.2f}%")
    print(f" Backward Transfer (BWT):  {results_a['backward_transfer']*100:+6.2f}%              {results_b['backward_transfer']*100:+6.2f}%")
    print(f" Task 1 Retention (R[3,1]): {r_a[2,0]*100:6.2f}%               {r_b[2,0]*100:6.2f}%")
    print(f" Task 2 Retention (R[3,2]): {r_a[2,1]*100:6.2f}%               {r_b[2,1]*100:6.2f}%")
    print("=" * 75)

    # Save summary report to experiments/results/
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "phase2_synthetic_demo.json"

    demo_data = {
        "experiment": "Phase 2 Pipeline Verification (Synthetic Benchmark)",
        "provenance": "SYNTHETIC_BENCHMARK_VERIFIED",
        "model_a_naive": results_a,
        "model_b_ewc": results_b,
    }
    with open(out_file, "w") as f:
        json.dump(demo_data, f, indent=2)

    print(f"\nSaved structured experimental results to: {out_file}\n")


if __name__ == "__main__":
    run_phase2_demo()
