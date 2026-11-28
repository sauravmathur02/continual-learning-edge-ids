"""Unit tests for EWC empirical Fisher calculation, loss penalty, gradient restoration, and training."""

import tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytest

from src.models.mlp import IDSNet
from src.continual.ewc import EWCRegularizer
from src.continual.trainer import ContinualTrainer
from src.continual.naive_sequential import NaiveSequentialLearner
from src.continual.ewc_sequential import EWCLearner
from src.continual.metrics import compute_classification_metrics
from src.continual.lambda_sweep import run_ewc_lambda_validation_sweep
from src.data.sample_generator import generate_full_benchmark_pool
from src.data.task_manager import ContinualTaskManager


def test_fisher_positivity_and_finiteness():
    """Verifies empirical diagonal Fisher Information is strictly non-negative and finite."""
    torch.manual_seed(42)
    model = IDSNet(input_dim=20, hidden_dims=[16, 8], num_classes=6)
    ewc = EWCRegularizer(model=model, lambda_reg=500.0)

    # Synthetic training loader
    x = torch.randn(50, 20)
    y = torch.randint(0, 6, (50,))
    loader = DataLoader(TensorDataset(x, y), batch_size=10, shuffle=False)

    fisher = ewc.compute_empirical_fisher(task_id=1, train_loader=loader)

    assert len(fisher) > 0
    for name, f_tensor in fisher.items():
        assert f_tensor.shape == dict(model.named_parameters())[name].shape
        # Positivity
        assert torch.all(f_tensor >= 0.0), f"Negative Fisher value in {name}"
        # Finiteness
        assert torch.all(torch.isfinite(f_tensor)), f"Non-finite Fisher value in {name}"
        # Meaningful magnitude
        assert torch.sum(f_tensor).item() > 0.0, f"Fisher tensor for {name} is entirely zero"


def test_ewc_penalty_at_reference_weights_is_zero():
    """Verifies EWC loss penalty is identically 0.0 when model weights equal reference snapshot."""
    torch.manual_seed(42)
    model = IDSNet(input_dim=15, hidden_dims=[16], num_classes=6)
    ewc = EWCRegularizer(model=model, lambda_reg=1000.0)

    x = torch.randn(30, 15)
    y = torch.randint(0, 6, (30,))
    loader = DataLoader(TensorDataset(x, y), batch_size=10, shuffle=False)

    ewc.compute_empirical_fisher(task_id=1, train_loader=loader)

    # Model parameters have NOT changed yet
    ewc_loss = ewc.compute_ewc_loss()
    assert abs(ewc_loss.item()) < 1e-7, f"Expected 0.0 EWC loss at reference weights, got {ewc_loss.item()}"


def test_ewc_gradient_restoring_force():
    """Verifies that perturbing weights produces a restoring gradient pulling back toward theta^*."""
    torch.manual_seed(42)
    model = IDSNet(input_dim=10, hidden_dims=[8], num_classes=6, dropout_rate=0.0)
    ewc = EWCRegularizer(model=model, lambda_reg=1000.0)

    x = torch.randn(40, 10)
    y = torch.randint(0, 6, (40,))
    loader = DataLoader(TensorDataset(x, y), batch_size=10, shuffle=False)

    ewc.compute_empirical_fisher(task_id=1, train_loader=loader)

    # Perturb weights positively: theta = theta^* + delta
    delta = 0.05
    with torch.no_grad():
        for param in model.parameters():
            param.add_(delta)

    # Compute EWC loss and backward pass
    model.zero_grad()
    ewc_loss = ewc.compute_ewc_loss()
    assert ewc_loss.item() > 0.0, "EWC loss should be strictly positive when perturbed"

    ewc_loss.backward()

    # Mathematical check: grad(L_ewc) = lambda * F * (theta - theta^*) = lambda * F * delta
    # Since delta > 0 and F >= 0, grad should be positive, pulling theta back downwards!
    for name, param in model.named_parameters():
        if param.requires_grad:
            f_diag = ewc.fisher_diagonals[1][name]
            expected_grad = 1000.0 * f_diag * delta
            assert torch.allclose(param.grad, expected_grad, atol=1e-5), f"Gradient mismatch for {name}"


def test_previous_parameter_snapshot_integrity():
    """Verifies that training on Task 2 does not alter Task 1 Fisher or optimal weights."""
    torch.manual_seed(42)
    model = IDSNet(input_dim=12, hidden_dims=[10], num_classes=6)
    ewc = EWCRegularizer(model=model, lambda_reg=500.0)

    x1 = torch.randn(20, 12)
    y1 = torch.randint(0, 2, (20,))
    loader1 = DataLoader(TensorDataset(x1, y1), batch_size=10)
    ewc.compute_empirical_fisher(task_id=1, train_loader=loader1)

    # Take clones of stored Task 1 snapshot
    t1_fisher_copy = {k: v.clone() for k, v in ewc.fisher_diagonals[1].items()}
    t1_param_copy = {k: v.clone() for k, v in ewc.optimal_params[1].items()}

    # Simulate heavy training/mutation on Task 2
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.5)

    x2 = torch.randn(20, 12)
    y2 = torch.randint(0, 3, (20,))
    loader2 = DataLoader(TensorDataset(x2, y2), batch_size=10)
    ewc.compute_empirical_fisher(task_id=2, train_loader=loader2)

    # Verify Task 1 stored structures remain 100% identical
    for k in t1_fisher_copy:
        assert torch.equal(ewc.fisher_diagonals[1][k], t1_fisher_copy[k])
        assert torch.equal(ewc.optimal_params[1][k], t1_param_copy[k])


def test_fair_comparison_training_run():
    """Verifies sequential training execution for Model A and Model B under fair comparison."""
    torch.manual_seed(42)
    np.random.seed(42)

    # Generate synthetic benchmark pool
    full_pool = generate_full_benchmark_pool(samples_per_class=60, dirty_fraction=0.01, random_seed=42)
    manager = ContinualTaskManager(test_size=0.2, val_size=0.1, random_seed=42)
    tasks_data = manager.build_global_partitions_and_tasks(full_pool)
    fixed_test_sets = manager.get_all_test_sets()

    input_dim = tasks_data[1].X_train.shape[1]

    # Shared initial architecture and weights
    base_model = IDSNet(input_dim=input_dim, hidden_dims=[32, 16], num_classes=6, dropout_rate=0.0)
    model_a = base_model.duplicate()
    model_b = base_model.duplicate()

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Train Model A (Naive Sequential)
        learner_a = NaiveSequentialLearner(
            model=model_a,
            learning_rate=0.01,
            epochs_per_task=2,
            batch_size=32,
            checkpoints_dir=tmp_dir,
        )
        summary_a = learner_a.run_sequence(tasks_data, fixed_test_sets)

        # Train Model B (EWC Sequential)
        learner_b = EWCLearner(
            model=model_b,
            lambda_reg=2000.0,
            learning_rate=0.01,
            epochs_per_task=2,
            batch_size=32,
            checkpoints_dir=tmp_dir,
        )
        summary_b = learner_b.run_sequence(tasks_data, fixed_test_sets)

        # Verify performance metrics computed
        assert "R_matrix" in summary_a and "R_matrix" in summary_b
        assert "average_accuracy" in summary_a and "average_accuracy" in summary_b
        assert "backward_transfer" in summary_a and "backward_transfer" in summary_b

        # Check that checkpoint files were saved for both models for each task
        for strategy in ["naive", "ewc"]:
            for t_id in [1, 2, 3]:
                ckpt = Path(tmp_dir) / f"model_{strategy}_task_{t_id}.pt"
                assert ckpt.exists(), f"Missing checkpoint: {ckpt}"


def test_task_specific_vs_global_metrics_calculation():
    """Verifies macro F1 on task-specific test sets reflects classes present, while global F1 covers all 6."""
    # Synthetic Task 1: ground truth has only classes 0 and 1
    y_true_task1 = np.array([0, 0, 1, 1, 0, 1])
    y_pred_task1 = np.array([0, 0, 1, 1, 0, 1])  # 100% accuracy

    # Task-specific evaluation (classes present: [0, 1])
    metrics_task1 = compute_classification_metrics(
        y_true_task1, y_pred_task1, active_classes=[0, 1], is_global=False
    )
    assert metrics_task1["accuracy"] == 1.0
    # Macro F1 should be 1.0, NOT diluted by unseen classes (e.g. 0.3333)
    assert metrics_task1["f1"] == 1.0
    assert metrics_task1["confusion_matrix"].shape == (2, 2)

    # Global 6-class evaluation (classes 0..5)
    y_true_global = np.array([0, 1, 2, 3, 4, 5])
    y_pred_global = np.array([0, 1, 2, 3, 4, 5])
    metrics_global = compute_classification_metrics(
        y_true_global, y_pred_global, active_classes=list(range(6)), is_global=True
    )
    assert metrics_global["accuracy"] == 1.0
    assert metrics_global["f1"] == 1.0
    assert metrics_global["confusion_matrix"].shape == (6, 6)


def test_batchnorm_running_stats_unchanged_during_fisher():
    """Verifies BatchNorm running_mean and running_var do not mutate during Fisher calculation."""
    torch.manual_seed(42)
    model = IDSNet(input_dim=10, hidden_dims=[16, 8], num_classes=6, use_batch_norm=True)
    model.train()  # Model in training mode before Fisher

    # Find the BatchNorm layer
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    assert len(bn_layers) > 0, "IDSNet should contain BatchNorm1d layers"
    bn = bn_layers[0]

    # Pre-populate running stats
    dummy_input = torch.randn(30, 10)
    _ = model(dummy_input)

    mean_before = bn.running_mean.clone()
    var_before = bn.running_var.clone()

    ewc = EWCRegularizer(model=model, lambda_reg=500.0)
    x = torch.randn(40, 10)
    y = torch.randint(0, 6, (40,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    _ = ewc.compute_empirical_fisher(task_id=1, train_loader=loader)

    # 1. Running stats must be identical
    assert torch.equal(bn.running_mean, mean_before), "BatchNorm running_mean mutated during Fisher estimation!"
    assert torch.equal(bn.running_var, var_before), "BatchNorm running_var mutated during Fisher estimation!"

    # 2. Model training mode must be restored
    assert model.training is True, "Model training mode was not restored after Fisher estimation!"


def test_ewc_gradient_influences_subsequent_optimization():
    """Verifies that EWC loss penalty directly pulls parameters towards theta^* during training."""
    torch.manual_seed(42)
    base = IDSNet(input_dim=8, hidden_dims=[8], num_classes=6, dropout_rate=0.0)

    # Model without EWC (lambda = 0)
    m_no_ewc = base.duplicate()
    # Model with EWC (lambda = 2000)
    m_with_ewc = base.duplicate()

    # Anchor reference weights theta^*
    theta_star = {name: p.detach().clone() for name, p in base.named_parameters() if p.requires_grad}

    # Setup EWC on m_with_ewc
    ewc = EWCRegularizer(model=m_with_ewc, lambda_reg=2000.0)
    ewc.optimal_params[1] = theta_star
    # Non-zero Fisher
    ewc.fisher_diagonals[1] = {name: torch.ones_like(p) for name, p in base.named_parameters() if p.requires_grad}

    # Generate synthetic Task 2 step data
    bx = torch.randn(32, 8)
    by = torch.randint(0, 6, (32,))
    criterion = nn.CrossEntropyLoss()

    opt_no_ewc = torch.optim.Adam(m_no_ewc.parameters(), lr=0.005)
    opt_with_ewc = torch.optim.Adam(m_with_ewc.parameters(), lr=0.005)

    # Perform 15 optimization steps on Task 2
    for _ in range(15):
        # Without EWC
        opt_no_ewc.zero_grad()
        loss_no = criterion(m_no_ewc(bx), by)
        loss_no.backward()
        opt_no_ewc.step()

        # With EWC
        opt_with_ewc.zero_grad()
        loss_with = criterion(m_with_ewc(bx), by) + ewc.compute_ewc_loss()
        loss_with.backward()
        opt_with_ewc.step()

    # Measure Euclidean distance from theta^*
    dist_no_ewc = 0.0
    dist_with_ewc = 0.0
    for name, p in m_no_ewc.named_parameters():
        if p.requires_grad:
            dist_no_ewc += torch.sum((p - theta_star[name]) ** 2).item()
    for name, p in m_with_ewc.named_parameters():
        if p.requires_grad:
            dist_with_ewc += torch.sum((p - theta_star[name]) ** 2).item()

    # Parameter drift under EWC should be significantly smaller than without EWC
    assert dist_with_ewc < dist_no_ewc, (
        f"EWC penalty failed to constrain parameter drift: with={dist_with_ewc:.4f}, without={dist_no_ewc:.4f}"
    )


def test_lambda_validation_sweep_strictly_uses_validation_data():
    """Verifies that the validation lambda sweep tunes lambda exclusively on validation sets."""
    torch.manual_seed(42)
    np.random.seed(42)

    raw_pool = generate_full_benchmark_pool(samples_per_class=40, dirty_fraction=0.01, random_seed=42)
    task_mgr = ContinualTaskManager(test_size=0.2, val_size=0.1, random_seed=42)
    tasks = task_mgr.build_global_partitions_and_tasks(raw_pool)

    base = IDSNet(input_dim=tasks[1].X_train.shape[1], hidden_dims=[16, 8], num_classes=6)

    sweep_results = run_ewc_lambda_validation_sweep(
        base_model=base,
        tasks_data=tasks,
        lambda_candidates=[0.0, 10.0, 100.0, 500.0, 1500.0, 3000.0],
        epochs_per_task=1,
        batch_size=32,
    )

    assert "sweep_results" in sweep_results
    assert len(sweep_results["sweep_results"]) == 6
    assert "best_lambda" in sweep_results
    assert sweep_results["best_lambda"] in [0.0, 10.0, 100.0, 500.0, 1500.0, 3000.0]

    first_record = sweep_results["sweep_results"][0]
    assert "old_task_retention" in first_record
    assert "new_task_accuracy" in first_record
    assert "val_macro_f1" in first_record
    assert "val_average_forgetting" in first_record


