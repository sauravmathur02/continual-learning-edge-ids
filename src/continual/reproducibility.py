"""Multi-Seed Reproducibility Framework for Continual Intrusion Detection.

Scientific Protocol:
- Evaluates models across multiple independent random seeds to eliminate single-run seed bias.
- Reports sample mean (mu) and standard deviation (sigma) for all continual metrics:
  Average Accuracy (A_T), Backward Transfer (BWT), Forgetting (f_j^T), Global Accuracy, and Global Macro F1.
- Distinguishes software pipeline verification from real-world empirical conclusions.
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import torch

from src.utils.seed import seed_everything
from src.utils.logger import setup_logger
from src.models.mlp import IDSNet
from src.continual.naive_sequential import NaiveSequentialLearner
from src.continual.ewc_sequential import EWCLearner
from src.data.sample_generator import generate_full_benchmark_pool
from src.data.task_manager import ContinualTaskManager

logger = setup_logger("CL-IDS.Reproducibility")


def compute_mean_std(values: List[float]) -> Tuple[float, float]:
    """Computes sample mean and unbiased sample standard deviation."""
    arr = np.array(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def run_multi_seed_experiment(
    seeds: List[int] = [42, 101, 2024],
    samples_per_class: int = 100,
    lambda_reg: float = 1500.0,
    learning_rate: float = 0.005,
    epochs_per_task: int = 4,
    batch_size: int = 32,
    include_destination_port: bool = False,
    normalization: str = "layer_norm",
    is_synthetic: bool = True,
    master_seed: int = 42,
) -> Dict[str, Any]:
    """Runs fair comparison between Model A (Naive) and Model B (EWC) across multiple independent seeds.

    Scientific Protocol:
    - Data partitions (Train, Val, Test) and Preprocessing parameters are constructed ONCE
      with master_seed and held strictly IMMUTABLE across all seed runs.
    - Only model parameter initialization (weights and biases) and training mini-batch
      sampling order vary across the evaluated seeds.
    - Both Model A and Model B receive the exact same initial weight tensors for each seed.

    Args:
        seeds: List of integer seeds for model weight initialization and batch ordering.
        samples_per_class: Number of samples per class (if synthetic).
        lambda_reg: EWC penalty lambda for Model B.
        learning_rate: Optimizer learning rate.
        epochs_per_task: Number of epochs per sequential task.
        batch_size: Mini-batch size.
        include_destination_port: Destination Port ablation switch.
        normalization: Neural network normalization strategy ('none', 'layer_norm', 'batch_norm', 'frozen_batch_norm').
        is_synthetic: Flag indicating whether synthetic data is used.
        master_seed: Fixed deterministic seed used to generate immutable data splits and frozen preprocessor.

    Returns:
        Structured dictionary containing raw per-seed runs and aggregated mean +/- std statistics.
    """
    logger.info("=" * 75)
    logger.info(f"STARTING MULTI-SEED MODEL WEIGHT VARIABILITY EXPERIMENT ({len(seeds)} SEEDS: {seeds})")
    logger.info(f"Master Partition Seed: {master_seed} (IMMUTABLE DATA SPLITS & FROZEN PREPROCESSOR)")
    logger.info(f"Model Normalization: {normalization}")
    if is_synthetic:
        logger.info("[SOFTWARE VALIDATION ONLY - SYNTHETIC DATA GENERATOR]")
    logger.info("=" * 75)

    # 1. Prepare IMMUTABLE data partitions once using master_seed
    seed_everything(master_seed)
    raw_df = generate_full_benchmark_pool(
        samples_per_class=samples_per_class,
        dirty_fraction=0.01,
        random_seed=master_seed,
    )
    task_mgr = ContinualTaskManager(
        test_size=0.2,
        val_size=0.1,
        random_seed=master_seed,
    )
    tasks = task_mgr.build_global_partitions_and_tasks(
        raw_df,
        include_destination_port=include_destination_port,
    )
    test_sets = task_mgr.get_all_test_sets()

    input_dim = tasks[1].X_train.shape[1]
    logger.info(
        f"Immutable Data Partitions Prepared: Input Dim={input_dim}, "
        f"T1 Train={len(tasks[1].X_train)}, T2 Train={len(tasks[2].X_train)}, T3 Train={len(tasks[3].X_train)}"
    )

    metrics_keys = [
        "average_accuracy",
        "backward_transfer",
        "average_forgetting",
        "task_1_retention",
        "task_2_retention",
        "global_accuracy",
        "global_macro_f1",
    ]

    model_a_runs: List[Dict[str, float]] = []
    model_b_runs: List[Dict[str, float]] = []

    for seed_idx, seed in enumerate(seeds, 1):
        logger.info(f"\n>>> Running Seed {seed} ({seed_idx}/{len(seeds)}) [Model Weight Init & Batch Order] <<<")
        # Set seed for reproducible weight initialization and training batch order
        seed_everything(seed)

        # 2. Base model with identical weights for this seed
        base_model = IDSNet(
            input_dim=input_dim,
            hidden_dims=[64, 32],
            num_classes=6,
            dropout_rate=0.1,
            normalization=normalization,
        )
        m_a = base_model.duplicate()
        m_b = base_model.duplicate()

        # 3. Model A (Naive)
        learner_a = NaiveSequentialLearner(
            model=m_a,
            learning_rate=learning_rate,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            checkpoints_dir=f"models/checkpoints/seed_{seed}/naive",
        )
        res_a = learner_a.run_sequence(tasks, test_sets)

        r_a = np.array(res_a["R_matrix"])
        a_metrics = {
            "seed": seed,
            "average_accuracy": float(res_a["average_accuracy"]),
            "backward_transfer": float(res_a["backward_transfer"]),
            "average_forgetting": float(res_a["average_forgetting"]),
            "task_1_retention": float(r_a[2, 0]),
            "task_2_retention": float(r_a[2, 1]),
            "global_accuracy": float(res_a["global_accuracies"][-1]),
            "global_macro_f1": float(res_a.get("global_f1_scores", [0.0])[-1]),
        }
        model_a_runs.append(a_metrics)

        # 4. Model B (EWC)
        learner_b = EWCLearner(
            model=m_b,
            lambda_reg=lambda_reg,
            learning_rate=learning_rate,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            checkpoints_dir=f"models/checkpoints/seed_{seed}/ewc",
        )
        res_b = learner_b.run_sequence(tasks, test_sets)

        r_b = np.array(res_b["R_matrix"])
        b_metrics = {
            "seed": seed,
            "average_accuracy": float(res_b["average_accuracy"]),
            "backward_transfer": float(res_b["backward_transfer"]),
            "average_forgetting": float(res_b["average_forgetting"]),
            "task_1_retention": float(r_b[2, 0]),
            "task_2_retention": float(r_b[2, 1]),
            "global_accuracy": float(res_b["global_accuracies"][-1]),
            "global_macro_f1": float(res_b.get("global_f1_scores", [0.0])[-1]),
        }
        model_b_runs.append(b_metrics)

    # 5. Compute aggregated stats (mean +/- std)
    summary_stats = {}
    for k in metrics_keys:
        a_vals = [run[k] for run in model_a_runs]
        b_vals = [run[k] for run in model_b_runs]

        a_mu, a_std = compute_mean_std(a_vals)
        b_mu, b_std = compute_mean_std(b_vals)

        summary_stats[k] = {
            "model_a_mean": round(a_mu, 4),
            "model_a_std": round(a_std, 4),
            "model_b_mean": round(b_mu, 4),
            "model_b_std": round(b_std, 4),
        }

    return {
        "seeds": seeds,
        "experiment_type": "MODEL_WEIGHT_INITIALIZATION_VARIABILITY",
        "master_partition_seed": master_seed,
        "is_synthetic": is_synthetic,
        "include_destination_port": include_destination_port,
        "normalization": normalization,
        "lambda_reg": lambda_reg,
        "model_a_runs": model_a_runs,
        "model_b_runs": model_b_runs,
        "summary_statistics": summary_stats,
    }


def run_data_split_variability_experiment(
    split_seeds: List[int] = [42, 123, 999],
    samples_per_class: int = 100,
    lambda_reg: float = 1500.0,
    learning_rate: float = 0.005,
    epochs_per_task: int = 3,
    batch_size: int = 32,
    include_destination_port: bool = False,
    normalization: str = "layer_norm",
    is_synthetic: bool = True,
    fixed_model_seed: int = 42,
) -> Dict[str, Any]:
    """Evaluates the effect of data partition variability while keeping model initialization fixed.

    Scientific Protocol:
    - Fixed model initialization seed ensures weight vectors start identically.
    - Varying split_seeds evaluates sensitivity to train/val/test data distribution shifts.
    """
    logger.info("=" * 75)
    logger.info(f"STARTING DATA SPLIT VARIABILITY EXPERIMENT ({len(split_seeds)} SEEDS: {split_seeds})")
    logger.info("=" * 75)

    metrics_keys = [
        "average_accuracy",
        "backward_transfer",
        "average_forgetting",
        "task_1_retention",
        "task_2_retention",
        "global_accuracy",
        "global_macro_f1",
    ]

    model_a_runs: List[Dict[str, float]] = []
    model_b_runs: List[Dict[str, float]] = []

    for s_idx, s_seed in enumerate(split_seeds, 1):
        logger.info(f"\n>>> Running Split Seed {s_seed} ({s_idx}/{len(split_seeds)}) <<<")
        raw_df = generate_full_benchmark_pool(
            samples_per_class=samples_per_class,
            dirty_fraction=0.01,
            random_seed=s_seed,
        )
        task_mgr = ContinualTaskManager(test_size=0.2, val_size=0.1, random_seed=s_seed)
        tasks = task_mgr.build_global_partitions_and_tasks(
            raw_df, include_destination_port=include_destination_port
        )
        test_sets = task_mgr.get_all_test_sets()

        input_dim = tasks[1].X_train.shape[1]

        # Model initialization fixed to fixed_model_seed
        seed_everything(fixed_model_seed)
        base = IDSNet(
            input_dim=input_dim,
            hidden_dims=[64, 32],
            num_classes=6,
            dropout_rate=0.1,
            normalization=normalization,
        )
        m_a = base.duplicate()
        m_b = base.duplicate()

        learner_a = NaiveSequentialLearner(
            model=m_a,
            learning_rate=learning_rate,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
        )
        res_a = learner_a.run_sequence(tasks, test_sets)
        r_a = np.array(res_a["R_matrix"])
        model_a_runs.append({
            "split_seed": s_seed,
            "average_accuracy": float(res_a["average_accuracy"]),
            "backward_transfer": float(res_a["backward_transfer"]),
            "average_forgetting": float(res_a["average_forgetting"]),
            "task_1_retention": float(r_a[2, 0]),
            "task_2_retention": float(r_a[2, 1]),
            "global_accuracy": float(res_a["global_accuracies"][-1]),
            "global_macro_f1": float(res_a.get("global_f1_scores", [0.0])[-1]),
        })

        learner_b = EWCLearner(
            model=m_b,
            lambda_reg=lambda_reg,
            learning_rate=learning_rate,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
        )
        res_b = learner_b.run_sequence(tasks, test_sets)
        r_b = np.array(res_b["R_matrix"])
        model_b_runs.append({
            "split_seed": s_seed,
            "average_accuracy": float(res_b["average_accuracy"]),
            "backward_transfer": float(res_b["backward_transfer"]),
            "average_forgetting": float(res_b["average_forgetting"]),
            "task_1_retention": float(r_b[2, 0]),
            "task_2_retention": float(r_b[2, 1]),
            "global_accuracy": float(res_b["global_accuracies"][-1]),
            "global_macro_f1": float(res_b.get("global_f1_scores", [0.0])[-1]),
        })

    summary_stats = {}
    for k in metrics_keys:
        a_vals = [run[k] for run in model_a_runs]
        b_vals = [run[k] for run in model_b_runs]
        a_mu, a_std = compute_mean_std(a_vals)
        b_mu, b_std = compute_mean_std(b_vals)
        summary_stats[k] = {
            "model_a_mean": round(a_mu, 4),
            "model_a_std": round(a_std, 4),
            "model_b_mean": round(b_mu, 4),
            "model_b_std": round(b_std, 4),
        }

    return {
        "split_seeds": split_seeds,
        "experiment_type": "DATA_SPLIT_VARIABILITY",
        "fixed_model_seed": fixed_model_seed,
        "is_synthetic": is_synthetic,
        "include_destination_port": include_destination_port,
        "normalization": normalization,
        "lambda_reg": lambda_reg,
        "model_a_runs": model_a_runs,
        "model_b_runs": model_b_runs,
        "summary_statistics": summary_stats,
    }


