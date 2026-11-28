"""Small real-data smoke test for Phase 3.
Verifies end-to-end continual learning execution on genuine CIC-IDS2017 data.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time
import json
import torch
import numpy as np
import pandas as pd

from src.data.schema import (
    REQUIRED_BENCHMARK_FILES,
    BENCHMARK_CLASSES,
    clean_column_name,
    normalize_label,
)
from src.data.loader import MemoryEfficientCSVLoader
from src.data.task_manager import ContinualTaskManager
from src.models.mlp import IDSNet
from src.continual.naive_sequential import NaiveSequentialLearner
from src.continual.ewc_sequential import EWCLearner
from src.utils.seed import seed_everything
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.SmokeTest")


def run_smoke_test():
    logger.info("=" * 70)
    logger.info("STARTING PHASE 3 REAL-DATA SMOKE TEST (CIC-IDS2017)")
    logger.info("=" * 70)

    # 1. Hardware & Environment Check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Execution Device: {device} (PyTorch: {torch.__version__})")

    # 2. Load small subset of real data using MemoryEfficientCSVLoader
    raw_dir = Path("data/raw")
    file_paths = [raw_dir / f for f in sorted(REQUIRED_BENCHMARK_FILES)]
    loader = MemoryEfficientCSVLoader(chunk_size=20000)
    
    logger.info("Streaming real CIC-IDS2017 records (quota: up to 1,000 real flows per benchmark class)...")
    t0 = time.time()
    real_sample_df = loader.load_task_data(
        file_paths=file_paths,
        target_classes=BENCHMARK_CLASSES,
        max_rows_per_class=1000,
    )
    t_load = time.time() - t0
    logger.info(f"Loaded {len(real_sample_df)} real network flows across {real_sample_df['Label'].nunique()} classes in {t_load:.2f}s.")
    logger.info(f"Class distribution: {real_sample_df['Label'].value_counts().to_dict()}")

    # 3. Global Immutable Partitioning (70/15/15)
    seed_everything(42)
    tm = ContinualTaskManager(test_size=0.15, val_size=0.15, random_seed=42)
    tasks = tm.build_global_partitions_and_tasks(
        real_sample_df,
        include_destination_port=False,
        remove_duplicates=False,
    )
    test_sets = tm.get_all_test_sets()
    input_dim = tasks[1].X_train.shape[1]
    logger.info(f"Real Data Partitions verified: Input Dimension = {input_dim}")
    assert input_dim == 76, f"Expected 76 features without Destination Port, got {input_dim}"

    # 4. Instantiate base model with LayerNorm
    base_model = IDSNet(
        input_dim=input_dim,
        hidden_dims=[128, 64, 32],
        num_classes=6,
        dropout_rate=0.2,
        normalization="layer_norm",
    )
    logger.info(f"Base IDSNet (LayerNorm) initialized with {sum(p.numel() for p in base_model.parameters())} parameters.")

    # 5. Train Model A (Naive Sequential)
    logger.info("\n>>> Training Model A (Naive Sequential, LayerNorm)...")
    model_a = base_model.duplicate()
    naive_learner = NaiveSequentialLearner(
        model=model_a,
        learning_rate=0.005,
        epochs_per_task=2,
        batch_size=64,
        device=device,
        checkpoints_dir="models/checkpoints/smoke_test/model_a",
    )
    t_start_a = time.time()
    summary_a = naive_learner.run_sequence(tasks, test_sets, use_class_weighting=True)
    t_a = time.time() - t_start_a
    logger.info(f"Model A completed in {t_a:.2f}s. Final R matrix:\n{np.array(summary_a['R_matrix'])}")
    logger.info(f"Model A Average Accuracy: {summary_a['average_accuracy']*100:.2f}%, Forgetting: {summary_a['average_forgetting']*100:.2f}%")

    # 6. Train Model B (EWC Sequential) from EXACT same initial weights
    logger.info("\n>>> Training Model B (EWC Sequential, LayerNorm, lambda=1000)...")
    model_b = base_model.duplicate()
    ewc_learner = EWCLearner(
        model=model_b,
        lambda_reg=1000.0,
        learning_rate=0.005,
        epochs_per_task=2,
        batch_size=64,
        device=device,
        checkpoints_dir="models/checkpoints/smoke_test/model_b",
        fisher_sample_size=1000,
    )
    t_start_b = time.time()
    summary_b = ewc_learner.run_sequence(tasks, test_sets, use_class_weighting=True)
    t_b = time.time() - t_start_b
    logger.info(f"Model B completed in {t_b:.2f}s. Final R matrix:\n{np.array(summary_b['R_matrix'])}")
    logger.info(f"Model B Average Accuracy: {summary_b['average_accuracy']*100:.2f}%, Forgetting: {summary_b['average_forgetting']*100:.2f}%")

    # 7. Checkpoints verification
    ckpt_a_t3 = Path("models/checkpoints/smoke_test/model_a/model_naive_task_3.pt")
    ckpt_b_t3 = Path("models/checkpoints/smoke_test/model_b/model_ewc_task_3.pt")
    assert ckpt_a_t3.exists(), "Model A checkpoint missing!"
    assert ckpt_b_t3.exists(), "Model B checkpoint missing!"
    logger.info("Checkpoints successfully verified on disk.")

    smoke_results = {
        "status": "PASSED",
        "real_flows_evaluated": len(real_sample_df),
        "input_dim": input_dim,
        "device": str(device),
        "model_a": {
            "time_sec": round(t_a, 2),
            "average_accuracy": summary_a["average_accuracy"],
            "average_forgetting": summary_a["average_forgetting"],
            "backward_transfer": summary_a["backward_transfer"],
        },
        "model_b": {
            "time_sec": round(t_b, 2),
            "average_accuracy": summary_b["average_accuracy"],
            "average_forgetting": summary_b["average_forgetting"],
            "backward_transfer": summary_b["backward_transfer"],
        },
    }

    report_path = Path("experiments/reports/smoke_test_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(smoke_results, f, indent=2)

    logger.info(f"Smoke test report saved to {report_path}")
    logger.info("PHASE 3 REAL-DATA SMOKE TEST PASSED SUCCESSFULLY.")
    return smoke_results


if __name__ == "__main__":
    run_smoke_test()
