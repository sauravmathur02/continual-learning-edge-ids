"""Configurable PyTorch Multi-Layer Perceptron (IDSNet) for network intrusion detection."""

import copy
from typing import List, Optional, Dict
import torch
import torch.nn as nn


class IDSNet(nn.Module):
    """Deep Neural Network classifier for network intrusion detection.

    Attributes:
        input_dim: Number of input features derived from preprocessed flow data.
        hidden_dims: List of integers specifying hidden layer widths.
        num_classes: Exactly 6 (fixed benchmark label space).
        dropout_rate: Dropout probability between linear layers.
        use_batch_norm: Backward compatibility flag for BatchNorm1d.
        normalization: Normalization strategy ('none', 'batch_norm', 'layer_norm', 'frozen_batch_norm').
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[List[int]] = None,
        num_classes: int = 6,
        dropout_rate: float = 0.2,
        use_batch_norm: bool = False,
        normalization: Optional[str] = None,
    ):
        super(IDSNet, self).__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or [128, 64, 32]
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        # Resolve normalization strategy with backward compatibility
        if normalization is not None:
            self.normalization = normalization.lower().strip()
        else:
            self.normalization = "batch_norm" if use_batch_norm else "none"

        self.use_batch_norm = self.normalization in ("batch_norm", "frozen_batch_norm")
        self.freeze_bn_stats = self.normalization == "frozen_batch_norm"

        layers: List[nn.Module] = []
        prev_dim = input_dim

        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            if self.normalization in ("batch_norm", "frozen_batch_norm"):
                layers.append(nn.BatchNorm1d(h_dim))
            elif self.normalization == "layer_norm":
                layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU())
            if self.dropout_rate > 0.0:
                layers.append(nn.Dropout(p=self.dropout_rate))
            prev_dim = h_dim

        # Final classification head outputting unnormalized logits for all 6 classes
        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, self.num_classes)

        self._initialize_weights()

    def train(self, mode: bool = True):
        """Overrides train mode to keep BatchNorm layers frozen if freeze_bn_stats is True."""
        super().train(mode)
        if mode and self.freeze_bn_stats:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()
        return self

    def freeze_batch_norm_stats(self) -> None:
        """Permanently freezes BatchNorm running statistics after Task 1.

        Prevents Task 2 and Task 3 from corrupting the running_mean and running_var
        buffers, while allowing linear parameters and BN affine parameters to train.
        """
        self.freeze_bn_stats = True
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()

    def _initialize_weights(self) -> None:
        """Kaiming normal initialization for ReLU activations."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass generating 6-class unnormalized logits.

        Args:
            x: Input tensor of shape (batch_size, input_dim).

        Returns:
            Logits tensor of shape (batch_size, 6).
        """
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits

    def clone_weights(self) -> Dict[str, torch.Tensor]:
        """Creates an independent deep-copy snapshot of current parameter tensors."""
        return {
            name: param.detach().clone()
            for name, param in self.named_parameters()
            if param.requires_grad
        }

    def load_cloned_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        """Loads cloned weights into model parameters."""
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in weights:
                    param.copy_(weights[name])

    def duplicate(self) -> "IDSNet":
        """Instantiates an exact duplicate of this network with identical initial parameters."""
        new_net = IDSNet(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            num_classes=self.num_classes,
            dropout_rate=self.dropout_rate,
            use_batch_norm=self.use_batch_norm,
            normalization=self.normalization,
        )
        new_net.load_state_dict(copy.deepcopy(self.state_dict()))
        new_net.freeze_bn_stats = self.freeze_bn_stats
        return new_net

