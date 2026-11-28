"""Validation-Only Hyperparameter Sweep for EWC Regularization Strength (Lambda).

Scientific Protocol:
- Strictly utilizes validation partitions (X_val, y_val) for hyperparameter tuning.
- Held-out test sets (X_test, y_test) are NEVER accessed or observed during tuning.
- Evaluates lambda values: [0, 10, 100, 500, 1500, 3000].
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import torch

from src.models.mlp import IDSNet
from src.continual.ewc_sequential import EWCLearner
from src.data.task_manager import TaskDataSplits
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.LambdaSweep")

DEFAULT_LAMBDA_CANDIDATES: List[float] = [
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


def run_ewc_lambda_validation_sweep(
    base_model: IDSNet,
    tasks_data: Dict[int, TaskDataSplits],
    lambda_candidates: Optional[List[float]] = None,
    learning_rate: float = 0.005,
    epochs_per_task: int = 4,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Executes hyperparameter sweep across candidate lambda values strictly on validation data.

    Args:
        base_model: Initial IDSNet model instance.
        tasks_data: Dict mapping task_id (1, 2, 3) to TaskDataSplits.
                    Only X_train, y_train, X_val, y_val are used.
        lambda_candidates: List of float lambda values to evaluate.
        learning_rate: Optimizer learning rate.
        epochs_per_task: Training epochs per task during tuning.
        batch_size: Mini-batch size.
        device: PyTorch device.

    Returns:
        Dict containing:
        - "sweep_results": List of dicts for each lambda evaluated.
        - "best_lambda": Optimal lambda with highest validation average accuracy.
        - "validation_summary_table": Formatted string table.
    """
    if lambda_candidates is None:
        lambda_candidates = DEFAULT_LAMBDA_CANDIDATES

    # Construct validation-only evaluation dictionary (strictly NO test sets)
    val_sets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        f"task_{t_id}": (tasks_data[t_id].X_val, tasks_data[t_id].y_val)
        for t_id in [1, 2, 3]
        if tasks_data[t_id].X_val is not None and len(tasks_data[t_id].X_val) > 0
    }

    # Combined validation pool across all classes present in validation splits
    all_val_x = np.concatenate([tasks_data[t].X_val for t in [1, 2, 3]], axis=0)
    all_val_y = np.concatenate([tasks_data[t].y_val for t in [1, 2, 3]], axis=0)
    val_sets["global"] = (all_val_x, all_val_y)

    sweep_records: List[Dict[str, Any]] = []

    logger.info("=" * 70)
    logger.info("STARTING VALIDATION-ONLY EWC LAMBDA SWEEP (TEST SETS STRICTLY ISOLATED)")
    logger.info(f"Candidate lambdas: {lambda_candidates}")
    logger.info("=" * 70)

    for lmb in lambda_candidates:
        logger.info(f"\n--- Evaluating Candidate Lambda = {lmb} on Validation Data ---")
        # Duplicate base model to guarantee identical initial starting weights
        model_clone = base_model.duplicate()

        learner = EWCLearner(
            model=model_clone,
            lambda_reg=lmb,
            learning_rate=learning_rate,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            device=device,
            checkpoints_dir=f"models/checkpoints/tuning_lambda_{int(lmb)}",
        )

        # Train on train splits, evaluate strictly on val_sets
        val_summary = learner.run_sequence(tasks_data, val_sets)

        r_val = np.array(val_summary["R_matrix"])
        avg_val_acc = val_summary["average_accuracy"]
        val_bwt = val_summary["backward_transfer"]
        val_fgt = val_summary["average_forgetting"]
        task1_retention = float(r_val[2, 0]) if not np.isnan(r_val[2, 0]) else 0.0
        task2_retention = float(r_val[2, 1]) if not np.isnan(r_val[2, 1]) else 0.0
        new_task_accuracy = float(r_val[2, 2]) if not np.isnan(r_val[2, 2]) else 0.0
        old_task_retention = (task1_retention + task2_retention) / 2.0
        val_macro_f1 = (
            float(val_summary["global_f1_scores"][-1])
            if val_summary.get("global_f1_scores")
            else 0.0
        )
        val_glob_acc = (
            float(val_summary["global_accuracies"][-1])
            if val_summary.get("global_accuracies")
            else 0.0
        )

        record = {
            "lambda": float(lmb),
            "val_average_accuracy": round(float(avg_val_acc), 4),
            "old_task_retention": round(float(old_task_retention), 4),
            "new_task_accuracy": round(float(new_task_accuracy), 4),
            "val_task_1_retention": round(task1_retention, 4),
            "val_task_2_retention": round(task2_retention, 4),
            "val_average_forgetting": round(float(val_fgt), 4),
            "val_backward_transfer": round(float(val_bwt), 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "val_global_accuracy": round(val_glob_acc, 4),
            "R_matrix_val": val_summary["R_matrix"],
        }
        sweep_records.append(record)
        logger.info(
            f"Lambda {lmb:8.1f} | Val Avg Acc: {avg_val_acc*100:6.2f}% | "
            f"Old Task Ret: {old_task_retention*100:6.2f}% | "
            f"New Task Acc: {new_task_accuracy*100:6.2f}% | "
            f"Val Forgetting: {val_fgt*100:6.2f}% | "
            f"Val Macro F1: {val_macro_f1:.4f}"
        )

    # Select optimal lambda: maximize validation average accuracy, balancing stability and plasticity
    best_record = max(
        sweep_records,
        key=lambda r: (
            r["val_average_accuracy"],
            r["val_macro_f1"],
            r["new_task_accuracy"] > 0.5,
            -r["val_average_forgetting"],
        ),
    )
    best_lambda = best_record["lambda"]

    logger.info("=" * 70)
    logger.info(f"VALIDATION SWEEP COMPLETE. Optimal Lambda: {best_lambda}")
    logger.info(f"Best Validation Average Accuracy: {best_record['val_average_accuracy']*100:.2f}%")
    logger.info("=" * 70)

    return {
        "sweep_results": sweep_records,
        "best_lambda": best_lambda,
        "best_record": best_record,
    }

