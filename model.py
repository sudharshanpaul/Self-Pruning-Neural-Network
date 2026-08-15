"""
SelfPruningNet: a feed-forward network built entirely out of PrunableLinear
layers, plus the L1 sparsity regularization used to encourage most gates to
collapse to 0 during training.
"""

import torch
import torch.nn as nn

from prunable_linear import PrunableLinear


class SelfPruningNet(nn.Module):
    """
    A simple feed-forward classifier for CIFAR-10 (flattened 32x32x3 images)
    built entirely from PrunableLinear layers.

    Architecture: 3072 -> 1024 -> 512 -> 256 -> 10
    (deliberately a few hidden layers so pruning has something meaningful
    to remove -- a single-layer net wouldn't show an interesting sparsity
    story).
    """

    def __init__(self, input_dim: int = 3 * 32 * 32, num_classes: int = 10):
        super().__init__()

        self.fc1 = PrunableLinear(input_dim, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512, 256)
        self.fc4 = PrunableLinear(256, num_classes)

        self.relu = nn.ReLU()

        # Keep a handle on every prunable layer so we can iterate over them
        # later (for the sparsity loss, and for reporting gate statistics).
        self.prunable_layers = [self.fc1, self.fc2, self.fc3, self.fc4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten (B, 3, 32, 32) -> (B, 3072)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)             # logits, no activation (CrossEntropyLoss applies softmax internally)
        return x

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values, summed across every PrunableLinear layer.

        Since gates = sigmoid(gate_scores) are always in (0, 1), they are
        already non-negative, so the L1 norm reduces to a plain sum
        (no abs() needed). This is exactly what the spec asks for:
        "sum of all gate values across all PrunableLinear layers."
        """
        total = 0.0
        for layer in self.prunable_layers:
            total = total + layer.get_gates().sum()
        return total

    @torch.no_grad()
    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Percentage of weights whose corresponding gate value is below
        `threshold` (i.e., considered "pruned"), across the whole network.
        """
        total_weights = 0
        pruned_weights = 0
        for layer in self.prunable_layers:
            gates = layer.get_gates()
            total_weights += gates.numel()
            pruned_weights += (gates < threshold).sum().item()
        return 100.0 * pruned_weights / total_weights

    @torch.no_grad()
    def all_gate_values(self) -> torch.Tensor:
        """Flatten and concatenate every gate value in the network (for plotting)."""
        return torch.cat([layer.get_gates().flatten() for layer in self.prunable_layers])


def total_loss_fn(logits: torch.Tensor, targets: torch.Tensor, model: SelfPruningNet,
                   lam: float, classification_criterion=None):
    """
    Total Loss = ClassificationLoss + lambda * SparsityLoss

    Args:
        logits:      raw model outputs, shape (B, num_classes)
        targets:     ground-truth class indices, shape (B,)
        model:       the SelfPruningNet instance (to pull gate values from)
        lam:         lambda, the sparsity trade-off hyperparameter
        classification_criterion: loss module; defaults to CrossEntropyLoss

    Returns:
        (total_loss, classification_loss, sparsity_loss) -- all as tensors,
        so you can log each component separately during training.
    """
    if classification_criterion is None:
        classification_criterion = nn.CrossEntropyLoss()

    cls_loss = classification_criterion(logits, targets)
    sparsity = model.sparsity_loss()
    total = cls_loss + lam * sparsity
    return total, cls_loss, sparsity


if __name__ == "__main__":
    # Quick sanity check of the full pipeline: forward pass, loss computation,
    # backward pass, and gate statistics -- all before any real training.
    torch.manual_seed(0)

    model = SelfPruningNet()
    x = torch.randn(16, 3, 32, 32)               # fake batch of 16 CIFAR-like images
    y = torch.randint(0, 10, (16,))               # fake labels

    logits = model(x)
    print("Logits shape:", logits.shape)          # expect (16, 10)

    total, cls, sparsity = total_loss_fn(logits, y, model, lam=1e-4)
    print(f"Classification loss: {cls.item():.4f}")
    print(f"Sparsity loss (raw sum of gates): {sparsity.item():.2f}")
    print(f"Total loss: {total.item():.4f}")

    total.backward()
    print("fc1.weight.grad is None?     ", model.fc1.weight.grad is None)
    print("fc1.gate_scores.grad is None?", model.fc1.gate_scores.grad is None)

    print(f"Initial sparsity level: {model.sparsity_level():.2f}%  (should be ~0%, gates start near 1)")

    num_params = sum(p.numel() for p in model.parameters())
    num_gate_params = sum(layer.gate_scores.numel() for layer in model.prunable_layers)
    print(f"Total parameters: {num_params:,}  (of which {num_gate_params:,} are gate_scores)")