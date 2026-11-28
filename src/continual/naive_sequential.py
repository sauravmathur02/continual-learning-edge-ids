"""Model A: Naive Sequential Training (Fine-Tuning baseline without rehearsal or regularization)."""

from typing import Dict, Tuple, Optional, Any
import numpy as np
import torch

from src.models.mlp import IDSNet
from src.continual.trainer import ContinualTrainer
from src.data.task_manager import TaskDataSplits
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.ModelA")


class NaiveSequentialLearner:
    """Model A: Sequential Neural Network learner without Elastic Weight Consolidation."""

    def __init__(
        self,
        model: IDSNet,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        epochs_per_task: int = 5,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
        checkpoints_dir: str = "models/checkpoints",
        freeze_bn_after_task_1: bool = False,
    ):
        self.trainer = ContinualTrainer(
            model=model,
            strategy="naive",
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            device=device,
            checkpoints_dir=checkpoints_dir,
            freeze_bn_after_task_1=freeze_bn_after_task_1,
        )

    @property
    def model(self) -> IDSNet:
        return self.trainer.model

    @property
    def tracker(self):
        return self.trainer.tracker

    def train_task(
        self,
        task_id: int,
        task_splits: TaskDataSplits,
        fixed_test_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
        use_class_weighting: bool = False,
    ) -> Dict[str, Any]:
        """Trains on task_id and evaluates across all fixed test sets."""
        return self.trainer.train_task(
            task_id, task_splits, fixed_test_sets, use_class_weighting=use_class_weighting
        )

    def run_sequence(
        self,
        tasks_data: Dict[int, TaskDataSplits],
        fixed_test_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
        use_class_weighting: bool = False,
    ) -> Dict[str, Any]:
        """Executes full continual learning sequence: Task 1 -> Task 2 -> Task 3."""
        return self.trainer.run_continual_sequence(
            tasks_data, fixed_test_sets, use_class_weighting=use_class_weighting
        )

