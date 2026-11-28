"""Continual learning evaluation metrics: Accuracy, Macro F1, BWT, Forgetting, and R[i,j] matrix."""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.data.schema import BENCHMARK_CLASSES, GLOBAL_CLASS_TO_IDX


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    active_classes: Optional[List[int]] = None,
    is_global: bool = False,
) -> Dict[str, Any]:
    """Computes standard multi-class evaluation metrics.

    Research Protocol:
    - For task-specific test sets (is_global=False):
      Macro precision, recall, and F1 are calculated strictly over the classes actually
      present in the evaluated test set (active_classes or np.unique(y_true)), preventing
      artificial dilution by unrepresented classes.
    - For the global held-out test set (is_global=True):
      Macro metrics are computed across all six canonical classes (0..5), and the full
      6x6 confusion matrix is retained as a separate global evaluation.

    Args:
        y_true: Ground truth integer class labels.
        y_pred: Predicted integer class labels.
        active_classes: Subset of classes to consider for macro-averaging. If None,
                        defaults to all classes present in y_true (or 0..5 if is_global).
        is_global: Whether this evaluation is on the full 6-class global held-out set.

    Returns:
        Dict containing accuracy, macro precision, recall, macro F1, and confusion matrix.
    """
    if len(y_true) == 0:
        cm_dim = 6 if is_global else 0
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "confusion_matrix": np.zeros((cm_dim, cm_dim), dtype=int),
            "classes_evaluated": [],
        }

    acc = float(accuracy_score(y_true, y_pred))

    if is_global:
        eval_labels = list(range(6))
        cm = confusion_matrix(y_true, y_pred, labels=eval_labels)
    else:
        if active_classes is not None:
            eval_labels = sorted(list(active_classes))
        else:
            eval_labels = sorted(list(np.unique(y_true)))
        cm = confusion_matrix(y_true, y_pred, labels=eval_labels)

    prec = float(precision_score(y_true, y_pred, labels=eval_labels, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, labels=eval_labels, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, labels=eval_labels, average="macro", zero_division=0))

    # Per-class metrics
    per_class_p = precision_score(y_true, y_pred, labels=eval_labels, average=None, zero_division=0)
    per_class_r = recall_score(y_true, y_pred, labels=eval_labels, average=None, zero_division=0)
    per_class_f = f1_score(y_true, y_pred, labels=eval_labels, average=None, zero_division=0)

    per_class_precision = {int(cls): float(p) for cls, p in zip(eval_labels, per_class_p)}
    per_class_recall = {int(cls): float(r) for cls, r in zip(eval_labels, per_class_r)}
    per_class_f1 = {int(cls): float(f) for cls, f in zip(eval_labels, per_class_f)}

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
        "classes_evaluated": eval_labels,
    }


class ContinualMetricsTracker:
    """Tracks sequential performance matrix R[i,j] and computes catastrophic forgetting and BWT.

    Attributes:
        num_tasks: Total number of sequential tasks (typically 3).
        R: 2D array of shape (num_tasks, num_tasks) where R[i, j] is accuracy on Task j after training on Task i.
        global_accuracies: List of accuracy on full 6-class global test set after each task.
        task_metrics_history: Detailed dictionary of all metrics at every stage.
    """

    def __init__(self, num_tasks: int = 3):
        self.num_tasks = num_tasks
        # Initialize R matrix with NaN to indicate uncomputed entries
        self.R = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)
        self.global_accuracies: List[float] = []
        self.global_f1_scores: List[float] = []
        self.global_confusion_matrices: List[np.ndarray] = []
        self.task_metrics_history: Dict[str, Dict[str, Any]] = {}

    def record_task_evaluation(
        self,
        trained_up_to_task: int,
        evaluated_on_task: int,
        metrics: Dict[str, Any],
    ) -> None:
        """Records metrics for task j evaluated after training up to task i (1-indexed)."""
        i = trained_up_to_task - 1
        j = evaluated_on_task - 1
        self.R[i, j] = metrics["accuracy"]

        key = f"after_task_{trained_up_to_task}_eval_task_{evaluated_on_task}"
        self.task_metrics_history[key] = metrics

    def record_global_evaluation(
        self,
        trained_up_to_task: int,
        metrics: Dict[str, Any],
    ) -> None:
        """Records metrics on full 6-class global test set after training up to task i."""
        self.global_accuracies.append(metrics["accuracy"])
        self.global_f1_scores.append(metrics["f1"])
        self.global_confusion_matrices.append(metrics["confusion_matrix"])
        key = f"after_task_{trained_up_to_task}_eval_global"
        self.task_metrics_history[key] = metrics

    def compute_average_accuracy(self, at_task: Optional[int] = None) -> float:
        """Computes Average Accuracy A_T across all tasks seen so far:

        A_T = (1 / T) * sum_{j=1}^T R[T, j]
        """
        t = (at_task if at_task is not None else self.num_tasks) - 1
        row = self.R[t, :t + 1]
        valid_entries = row[~np.isnan(row)]
        if len(valid_entries) == 0:
            return 0.0
        return float(np.mean(valid_entries))

    def compute_catastrophic_forgetting(self, at_task: Optional[int] = None) -> Dict[str, Any]:
        """Computes Forgetting measure f_j^T for each previous task j < T:

        f_j^T = max_{l in {1, ..., T-1}} (R[l, j] - R[T, j])
        Avg Forgetting = (1 / (T-1)) * sum_{j=1}^{T-1} f_j^T
        """
        t = (at_task if at_task is not None else self.num_tasks) - 1
        if t == 0:
            return {"per_task_forgetting": {}, "average_forgetting": 0.0}

        per_task_forgetting = {}
        forgetting_vals = []

        for j in range(t):
            # Peak accuracy achieved on task j prior to task t
            peak_acc = float(np.nanmax(self.R[:t, j]))
            current_acc = float(self.R[t, j])
            f_j = max(0.0, peak_acc - current_acc)
            per_task_forgetting[f"task_{j + 1}"] = f_j
            forgetting_vals.append(f_j)

        avg_forgetting = float(np.mean(forgetting_vals)) if forgetting_vals else 0.0
        return {
            "per_task_forgetting": per_task_forgetting,
            "average_forgetting": avg_forgetting,
        }

    def compute_backward_transfer(self, at_task: Optional[int] = None) -> float:
        """Computes Backward Transfer (BWT):

        BWT = (1 / (T - 1)) * sum_{j=1}^{T-1} (R[T, j] - R[j, j])
        Negative BWT directly indicates catastrophic forgetting.
        """
        t = (at_task if at_task is not None else self.num_tasks) - 1
        if t == 0:
            return 0.0

        bwt_vals = []
        for j in range(t):
            acc_at_t = self.R[t, j]
            acc_initial = self.R[j, j]
            if not np.isnan(acc_at_t) and not np.isnan(acc_initial):
                bwt_vals.append(acc_at_t - acc_initial)

        return float(np.mean(bwt_vals)) if bwt_vals else 0.0

    def get_summary(self) -> Dict[str, Any]:
        """Generates comprehensive continual learning summary report."""
        final_task = self.num_tasks
        avg_acc = self.compute_average_accuracy(at_task=final_task)
        forgetting_info = self.compute_catastrophic_forgetting(at_task=final_task)
        bwt = self.compute_backward_transfer(at_task=final_task)

        return {
            "R_matrix": self.R.tolist(),
            "average_accuracy": avg_acc,
            "backward_transfer": bwt,
            "average_forgetting": forgetting_info["average_forgetting"],
            "per_task_forgetting": forgetting_info["per_task_forgetting"],
            "global_accuracies": self.global_accuracies,
            "global_f1_scores": self.global_f1_scores,
            "global_confusion_matrices": [cm.tolist() if isinstance(cm, np.ndarray) else cm for cm in self.global_confusion_matrices],
        }

