"""Unit tests for IDSNet architecture, loss calculation, gradient flow, and checkpoints."""

import tempfile
from pathlib import Path
import torch
import torch.nn as nn
import pytest

from src.models.mlp import IDSNet


def test_idsnet_forward_output_shape():
    """Verifies output shape is strictly (batch_size, 6) regardless of input dimension."""
    batch_sizes = [1, 16, 64]
    input_dims = [70, 77, 78]

    for bs in batch_sizes:
        for in_dim in input_dims:
            model = IDSNet(input_dim=in_dim, hidden_dims=[64, 32], num_classes=6)
            x = torch.randn(bs, in_dim)
            out = model(x)

            assert out.shape == (bs, 6), f"Expected shape ({bs}, 6), got {out.shape}"
            assert torch.isfinite(out).all(), "Model output contains NaN or Inf"


def test_idsnet_loss_calculation():
    """Verifies CrossEntropyLoss calculation with valid target labels (0..5)."""
    model = IDSNet(input_dim=50, hidden_dims=[32, 16], num_classes=6)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(20, 50)
    y = torch.randint(low=0, high=6, size=(20,))

    logits = model(x)
    loss = criterion(logits, y)

    assert loss.item() >= 0.0
    assert torch.isfinite(loss)


def test_idsnet_gradient_flow():
    """Verifies gradient flow through all trainable layers during backward pass."""
    model = IDSNet(input_dim=40, hidden_dims=[32, 16], num_classes=6, dropout_rate=0.0)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(10, 40)
    y = torch.randint(low=0, high=6, size=(10,))

    model.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has no gradient!"
            assert torch.sum(torch.abs(param.grad)).item() > 0.0, f"Vanishing gradient at {name}!"


def test_idsnet_duplication_and_cloning():
    """Verifies deep duplication of IDSNet creates exact identical starting weights."""
    model_a = IDSNet(input_dim=45, hidden_dims=[64, 32], num_classes=6)
    model_b = model_a.duplicate()

    # Verify parameters match identically
    for (name_a, param_a), (name_b, param_b) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert name_a == name_b
        assert torch.allclose(param_a, param_b), f"Parameter {name_a} does not match duplicate!"
        # Verify separate memory buffers
        assert param_a.data_ptr() != param_b.data_ptr(), f"Duplicate shares memory for {name_a}!"


def test_checkpoint_save_and_load():
    """Verifies checkpoint serialization, deserialization, and state restoration."""
    model = IDSNet(input_dim=30, hidden_dims=[16], num_classes=6)
    model.eval()
    x = torch.randn(5, 30)
    with torch.no_grad():
        out_orig = model(x)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "test_model.pt"
        torch.save(
            {
                "task_id": 1,
                "model_state_dict": model.state_dict(),
            },
            str(ckpt_path),
        )

        # Create new model with different random weights
        restored_model = IDSNet(input_dim=30, hidden_dims=[16], num_classes=6)
        restored_model.eval()
        ckpt = torch.load(str(ckpt_path), weights_only=True)
        restored_model.load_state_dict(ckpt["model_state_dict"])

        with torch.no_grad():
            out_restored = restored_model(x)
        assert torch.allclose(out_orig, out_restored, atol=1e-6)


def test_idsnet_layernorm_architecture():
    """Verifies that IDSNet with layer_norm normalization builds LayerNorm layers and computes gradients."""
    model = IDSNet(input_dim=35, hidden_dims=[32, 16], num_classes=6, normalization="layer_norm")
    ln_layers = [m for m in model.modules() if isinstance(m, nn.LayerNorm)]
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]

    assert len(ln_layers) == 2, f"Expected 2 LayerNorm layers, found {len(ln_layers)}"
    assert len(bn_layers) == 0, "No BatchNorm layers should exist when normalization='layer_norm'"

    x = torch.randn(8, 35)
    y = torch.randint(0, 6, (8,))
    criterion = nn.CrossEntropyLoss()

    model.zero_grad()
    logits = model(x)
    assert logits.shape == (8, 6)

    loss = criterion(logits, y)
    loss.backward()

    # LayerNorm weights and biases receive gradients (they are standard nn.Parameter)
    for ln in ln_layers:
        assert ln.weight.grad is not None
        assert ln.bias.grad is not None


def test_idsnet_frozen_batch_norm():
    """Verifies that frozen_batch_norm keeps BatchNorm1d running stats frozen during training."""
    model = IDSNet(input_dim=25, hidden_dims=[16], num_classes=6, normalization="frozen_batch_norm")
    bn = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)][0]

    # Pre-populate with initial stats
    model.train(False)
    dummy = torch.randn(20, 25)
    _ = model(dummy)
    mean_frozen = bn.running_mean.clone()
    var_frozen = bn.running_var.clone()

    # Switch to train mode
    model.train(True)
    # Because freeze_bn_stats is True, bn must stay in eval mode!
    assert bn.training is False

    # Pass diverse batches through model in train mode
    for _ in range(5):
        batch = torch.randn(20, 25) * 5.0 + 10.0
        _ = model(batch)

    # Running stats must NOT change!
    assert torch.equal(bn.running_mean, mean_frozen)
    assert torch.equal(bn.running_var, var_frozen)

