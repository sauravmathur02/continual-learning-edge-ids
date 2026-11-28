"""Elastic Weight Consolidation (EWC) engine: empirical Fisher information and quadratic parameter regularization."""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.mlp import IDSNet
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.EWC")


class EWCRegularizer:
    """Multi-task Elastic Weight Consolidation (EWC) penalty engine.

    Implements diagonal empirical Fisher Information Matrix calculation and quadratic loss penalty:
        L_EWC = sum_{k < t} (lambda / 2) * sum_i F_i^{(k)} * (theta_i - theta_i^{*(k)})^2

    Attributes:
        model: Target IDSNet neural network.
        lambda_reg: Regularization strength hyperparameter (lambda).
        fisher_diagonals: Dict mapping task_id -> Dict[param_name, torch.Tensor (F_i >= 0)].
        optimal_params: Dict mapping task_id -> Dict[param_name, torch.Tensor (theta_i^*)].
        device: Hardware device (CPU or CUDA).
    """

    def __init__(
        self,
        model: IDSNet,
        lambda_reg: float = 1000.0,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.lambda_reg = lambda_reg
        self.device = device or next(model.parameters()).device

        # Multi-task storage: task_id -> {param_name: tensor}
        self.fisher_diagonals: Dict[int, Dict[str, torch.Tensor]] = {}
        self.optimal_params: Dict[int, Dict[str, torch.Tensor]] = {}

    def compute_empirical_fisher(
        self,
        task_id: int,
        train_loader: DataLoader,
        sample_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Calculates the diagonal empirical Fisher Information Matrix strictly from training samples.

        Empirical Fisher definition:
            F_theta = (1 / N) * sum_{n=1}^N ( grad_theta log p(y_n | x_n; theta) )^2
                    = (1 / N) * sum_{n=1}^N ( grad_theta L_CE(f(x_n; theta), y_n) )^2

        Per-sample gradients are computed accurately to prevent mini-batch cross-term distortion.

        Args:
            task_id: Sequential task index that has completed training.
            train_loader: DataLoader containing strictly training samples of task_id.
            sample_size: Maximum number of training samples to estimate Fisher. If None, uses entire loader.

        Returns:
            Dict mapping parameter names to non-negative Fisher diagonal tensors.
        """
        was_training = self.model.training
        # Set to eval() mode during Fisher Information estimation:
        # 1. Ensures BatchNorm layers freeze running_mean and running_var (no statistics corruption)
        # 2. Ensures Dropout layers are deterministic
        self.model.eval()
        criterion = nn.CrossEntropyLoss(reduction="none")

        # Initialize Fisher diagonal accumulators to zeros
        fisher: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(param, device=self.device)
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        total_samples = 0
        logger.info(f"Computing empirical diagonal Fisher Information for Task {task_id}...")

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            batch_size = batch_x.size(0)

            # Compute per-sample losses
            outputs = self.model(batch_x)
            losses = criterion(outputs, batch_y)

            # Accumulate squared gradients sample-by-sample
            for i in range(batch_size):
                self.model.zero_grad()
                losses[i].backward(retain_graph=(i < batch_size - 1))

                for name, param in self.model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        fisher[name].add_(param.grad.detach() ** 2)

                total_samples += 1
                if sample_size is not None and total_samples >= sample_size:
                    break

            if sample_size is not None and total_samples >= sample_size:
                break

        if total_samples == 0:
            raise ValueError("No training samples provided for Fisher estimation.")

        # Normalize by total sample count to get empirical expectation
        for name in fisher:
            fisher[name].div_(total_samples)
            # Mathematical guarantees: F_i >= 0 and finite
            assert torch.all(fisher[name] >= 0.0), f"Negative Fisher value detected in {name}!"
            assert torch.all(torch.isfinite(fisher[name])), f"Non-finite Fisher value detected in {name}!"

        # Save optimal parameter snapshot theta^*
        optimal_snapshot = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        self.fisher_diagonals[task_id] = fisher
        self.optimal_params[task_id] = optimal_snapshot

        avg_fisher = torch.mean(torch.cat([f.view(-1) for f in fisher.values()])).item()
        logger.info(
            f"Task {task_id} Fisher computed across {total_samples} samples. "
            f"Mean Fisher: {avg_fisher:.6e}"
        )

        # Restore original model training mode
        if was_training:
            self.model.train()
        else:
            self.model.eval()

        return fisher

    def compute_ewc_loss(self) -> torch.Tensor:
        """Calculates cumulative quadratic EWC penalty across all completed historical tasks:

        L_EWC = sum_{k in historical_tasks} (lambda / 2) * sum_i F_i^{(k)} * (theta_i - theta_i^{*(k)})^2
        """
        ewc_loss = torch.tensor(0.0, device=self.device)

        if not self.fisher_diagonals:
            return ewc_loss

        for task_id in self.fisher_diagonals:
            task_fisher = self.fisher_diagonals[task_id]
            task_optimal = self.optimal_params[task_id]

            for name, param in self.model.named_parameters():
                if param.requires_grad and name in task_fisher:
                    f_diag = task_fisher[name]
                    theta_star = task_optimal[name]
                    # Quadratic distance weighted by diagonal Fisher
                    diff = param - theta_star
                    penalty = torch.sum(f_diag * (diff ** 2))
                    ewc_loss = ewc_loss + (self.lambda_reg / 2.0) * penalty

        return ewc_loss

    def set_lambda(self, new_lambda: float) -> None:
        """Updates regularization strength hyperparameter."""
        if new_lambda < 0.0:
            raise ValueError(f"lambda_reg must be non-negative, got {new_lambda}")
        self.lambda_reg = new_lambda

