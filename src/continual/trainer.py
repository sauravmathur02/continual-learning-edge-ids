"""Unified Continual Learning Trainer for Model A (Naive Sequential) and Model B (EWC)."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.mlp import IDSNet
from src.continual.ewc import EWCRegularizer
from src.continual.metrics import ContinualMetricsTracker, compute_classification_metrics
from src.data.task_manager import TaskDataSplits
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.Trainer")


def create_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 128,
    shuffle: bool = True,
) -> DataLoader:
    """Converts numpy arrays into PyTorch DataLoader."""
    x_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(x_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


class ContinualTrainer:
    """Orchestrates sequential continual learning experiments for Model A and Model B under fair comparison.

    Attributes:
        model: IDSNet neural network instance.
        strategy: 'naive' (Model A) or 'ewc' (Model B).
        lambda_reg: EWC penalty weight (lambda) for Model B.
        learning_rate: Optimizer learning rate.
        weight_decay: L2 weight decay for Adam optimizer.
        epochs_per_task: Training epochs per sequential task.
        batch_size: Mini-batch size.
        device: PyTorch device (CPU or CUDA).
        checkpoints_dir: Directory where task checkpoints are saved.
        tracker: ContinualMetricsTracker instance recording R[i,j] performance.
        ewc: EWCRegularizer instance (if strategy='ewc').
    """

    def __init__(
        self,
        model: IDSNet,
        strategy: str = "naive",
        lambda_reg: float = 1000.0,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        epochs_per_task: int = 5,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
        checkpoints_dir: str = "models/checkpoints",
        freeze_bn_after_task_1: bool = False,
        fisher_sample_size: Optional[int] = 5000,
    ):
        self.strategy = strategy.lower().strip()
        if self.strategy not in ["naive", "ewc"]:
            raise ValueError(f"Strategy must be 'naive' or 'ewc', got '{strategy}'")

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.lambda_reg = lambda_reg
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs_per_task = epochs_per_task
        self.batch_size = batch_size
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.freeze_bn_after_task_1 = freeze_bn_after_task_1 or (
            getattr(self.model, "normalization", "") == "frozen_batch_norm"
        )
        self.fisher_sample_size = fisher_sample_size

        self.tracker = ContinualMetricsTracker(num_tasks=3)
        self.ewc: Optional[EWCRegularizer] = None
        if self.strategy == "ewc":
            self.ewc = EWCRegularizer(self.model, lambda_reg=self.lambda_reg, device=self.device)

        self.training_logs: List[Dict[str, Any]] = []

    def evaluate_model(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        active_classes: Optional[List[int]] = None,
        is_global: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates model on given test features and labels.

        Args:
            X_test: Input feature matrix.
            y_test: Ground-truth target labels.
            active_classes: Specific class subset for macro metrics (for task-specific evaluation).
            is_global: Whether evaluating complete 6-class global held-out set.
        """
        self.model.eval()
        loader = create_dataloader(X_test, y_test, batch_size=256, shuffle=False)

        all_preds = []
        all_trues = []

        with torch.no_grad():
            for bx, by in loader:
                bx = bx.to(self.device)
                logits = self.model(bx)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_trues.extend(by.numpy())

        y_true_arr = np.array(all_trues)
        y_pred_arr = np.array(all_preds)

        return compute_classification_metrics(
            y_true_arr,
            y_pred_arr,
            active_classes=active_classes,
            is_global=is_global,
        )

    def train_task(
        self,
        task_id: int,
        task_splits: TaskDataSplits,
        fixed_test_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
        use_class_weighting: bool = False,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Trains the model on a single sequential task and evaluates across all fixed test sets.

        Args:
            task_id: Sequential task index (1, 2, or 3).
            task_splits: TaskDataSplits namedtuple containing train/val/test data.
            fixed_test_sets: Immutable dictionary containing held-out test sets ('task_1', 'task_2', 'task_3', 'global').
            use_class_weighting: If True, applies training-only class weighting to mitigate class imbalance.
            class_weights: Optional precomputed class weights tensor. If None and use_class_weighting=True,
                           balanced inverse-frequency weights are computed on task_splits.y_train.

        Returns:
            Dict containing epoch histories and task evaluation results.
        """
        model_name = "Model A (Naive)" if self.strategy == "naive" else f"Model B (EWC, lambda={self.lambda_reg})"
        logger.info(f"--- Starting Task {task_id} on {model_name} ---")

        train_loader = create_dataloader(
            task_splits.X_train,
            task_splits.y_train,
            batch_size=self.batch_size,
            shuffle=True,
        )

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        if use_class_weighting and class_weights is not None:
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
            logger.info(f"Task {task_id}: Applied training-only class weighting: {class_weights.tolist()}")
        elif use_class_weighting:
            weights = torch.zeros(self.model.num_classes, dtype=torch.float32)
            unique_classes, counts = np.unique(task_splits.y_train, return_counts=True)
            tot_samples = len(task_splits.y_train)
            n_active = len(unique_classes)
            for cls_idx, count in zip(unique_classes, counts):
                weights[cls_idx] = float(tot_samples / (n_active * max(1, count)))
            criterion = nn.CrossEntropyLoss(weight=weights.to(self.device))
            logger.info(f"Task {task_id}: Calculated and applied training-only class weighting: {weights.tolist()}")
        else:
            criterion = nn.CrossEntropyLoss()

        epoch_logs = []

        for epoch in range(1, self.epochs_per_task + 1):
            self.model.train()
            running_task_loss = 0.0
            running_ewc_loss = 0.0
            running_total_loss = 0.0
            correct = 0
            total = 0

            for bx, by in train_loader:
                bx = bx.to(self.device)
                by = by.to(self.device)

                optimizer.zero_grad()
                logits = self.model(bx)
                task_loss = criterion(logits, by)

                # Add EWC penalty if strategy is EWC and prior tasks exist
                if self.strategy == "ewc" and self.ewc is not None and task_id > 1:
                    ewc_loss = self.ewc.compute_ewc_loss()
                    total_loss = task_loss + ewc_loss
                else:
                    ewc_loss = torch.tensor(0.0, device=self.device)
                    total_loss = task_loss

                total_loss.backward()
                optimizer.step()

                running_task_loss += task_loss.item() * bx.size(0)
                running_ewc_loss += ewc_loss.item() * bx.size(0)
                running_total_loss += total_loss.item() * bx.size(0)

                preds = torch.argmax(logits, dim=1)
                correct += (preds == by).sum().item()
                total += by.size(0)

            epoch_task_loss = running_task_loss / max(1, total)
            epoch_ewc_loss = running_ewc_loss / max(1, total)
            epoch_total_loss = running_total_loss / max(1, total)
            epoch_acc = correct / max(1, total)

            epoch_log = {
                "task_id": task_id,
                "epoch": epoch,
                "task_loss": round(epoch_task_loss, 5),
                "ewc_loss": round(epoch_ewc_loss, 5),
                "total_loss": round(epoch_total_loss, 5),
                "train_accuracy": round(epoch_acc, 4),
            }
            epoch_logs.append(epoch_log)
            logger.info(
                f"[{model_name}] Task {task_id} | Epoch {epoch}/{self.epochs_per_task} | "
                f"Loss: {epoch_total_loss:.4f} (Task: {epoch_task_loss:.4f}, EWC: {epoch_ewc_loss:.4f}) | "
                f"Train Acc: {epoch_acc*100:.2f}%"
            )

        # After task completes training:
        # If EWC strategy, calculate Fisher Information strictly on this task's training data
        if self.strategy == "ewc" and self.ewc is not None:
            # Use stratified sampling from training-only data if sample_size is specified
            if self.fisher_sample_size is not None and len(task_splits.X_train) > self.fisher_sample_size:
                from sklearn.model_selection import train_test_split
                _, sample_idx = train_test_split(
                    np.arange(len(task_splits.y_train)),
                    test_size=self.fisher_sample_size,
                    stratify=task_splits.y_train,
                    random_state=42,
                )
                f_X = task_splits.X_train[sample_idx]
                f_y = task_splits.y_train[sample_idx]
                logger.info(
                    f"[{model_name}] Using stratified training-only subset of {len(f_y)} samples "
                    f"for empirical diagonal Fisher estimation (never validation/test)."
                )
            else:
                f_X = task_splits.X_train
                f_y = task_splits.y_train
                logger.info(f"[{model_name}] Using all {len(f_y)} training samples for Fisher estimation.")

            fisher_loader = create_dataloader(
                f_X,
                f_y,
                batch_size=64,
                shuffle=False,
            )
            self.ewc.compute_empirical_fisher(
                task_id=task_id,
                train_loader=fisher_loader,
                sample_size=self.fisher_sample_size,
            )

        # If frozen BatchNorm strategy is active, permanently freeze running statistics after Task 1
        if task_id == 1 and self.freeze_bn_after_task_1:
            if hasattr(self.model, "freeze_batch_norm_stats"):
                self.model.freeze_batch_norm_stats()
                logger.info(f"[{model_name}] BatchNorm running statistics permanently FROZEN after Task 1.")

        # Save checkpoint
        ckpt_filename = f"model_{self.strategy}_task_{task_id}.pt"
        ckpt_path = self.checkpoints_dir / ckpt_filename
        torch.save(
            {
                "task_id": task_id,
                "strategy": self.strategy,
                "lambda_reg": self.lambda_reg,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            },
            str(ckpt_path),
        )
        logger.info(f"Saved checkpoint to {ckpt_path}")

        # Evaluate on all fixed test sets (Task 1, Task 2, Task 3, Global)
        eval_results = {}
        for eval_task_id in [1, 2, 3]:
            key = f"task_{eval_task_id}"
            if key in fixed_test_sets:
                X_te, y_te = fixed_test_sets[key]
                task_classes = sorted(list(np.unique(y_te)))
                t_metrics = self.evaluate_model(X_te, y_te, active_classes=task_classes, is_global=False)
                self.tracker.record_task_evaluation(
                    trained_up_to_task=task_id,
                    evaluated_on_task=eval_task_id,
                    metrics=t_metrics,
                )
                eval_results[key] = t_metrics
                logger.info(
                    f"[{model_name}] Eval on Task {eval_task_id} Test Set -> "
                    f"Acc: {t_metrics['accuracy']*100:.2f}%, F1: {t_metrics['f1']:.4f} "
                    f"(evaluated over classes: {task_classes})"
                )

        # Global test set evaluation across all 6 classes
        if "global" in fixed_test_sets:
            X_glob, y_glob = fixed_test_sets["global"]
            glob_metrics = self.evaluate_model(X_glob, y_glob, active_classes=list(range(6)), is_global=True)
            self.tracker.record_global_evaluation(trained_up_to_task=task_id, metrics=glob_metrics)
            eval_results["global"] = glob_metrics
            logger.info(
                f"[{model_name}] Eval on Global 6-Class Test Set -> "
                f"Acc: {glob_metrics['accuracy']*100:.2f}%, Macro F1: {glob_metrics['f1']:.4f}"
            )

        task_summary = {
            "task_id": task_id,
            "strategy": self.strategy,
            "epochs": epoch_logs,
            "eval_results": eval_results,
            "checkpoint": str(ckpt_path),
        }
        self.training_logs.append(task_summary)
        return task_summary

    def run_continual_sequence(
        self,
        tasks_data: Dict[int, TaskDataSplits],
        fixed_test_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
        use_class_weighting: bool = False,
    ) -> Dict[str, Any]:
        """Executes full sequential continual learning: Task 1 -> Task 2 -> Task 3."""
        for t_id in [1, 2, 3]:
            if t_id not in tasks_data:
                raise KeyError(f"Task {t_id} missing from tasks_data dictionary.")
            self.train_task(
                task_id=t_id,
                task_splits=tasks_data[t_id],
                fixed_test_sets=fixed_test_sets,
                use_class_weighting=use_class_weighting,
            )

        return self.tracker.get_summary()

