"""
Self-Pruning Convolutional Neural Network (CIFAR-10)
======================================================

A CNN that learns to prune its own weights during training, extending the
same gated-weight mechanism used in the MLP version to convolutional
layers as well as fully-connected layers.

Every weight (conv filter entry, or FC weight) is paired with a learnable
gate_score. gates = sigmoid(gate_score) in (0, 1) multiplies the weight
element-wise before it's used in the forward pass:

    pruned_weight = weight * sigmoid(gate_score)

A sparsity loss (L1 norm of all gate values = sum of gates, since they are
always positive) is added to the classification loss to encourage most
gates to collapse toward 0 during training:

    Total Loss = CrossEntropyLoss + lambda * sum(all gate values)

This single file contains:
    - PrunableConv2d   : custom gated 2D convolution layer
    - PrunableLinear   : custom gated fully-connected layer
    - SelfPruningCNN   : the full network built from the above
    - training / evaluation loop
    - a lambda sweep across multiple sparsity pressures
    - soft-gate sparsity reporting + gate value distribution plot
    - a hard-prune validation sweep (zeroes weights for real, re-evaluates,
      to check the network isn't just relying on tiny residual signal from
      near-zero-but-nonzero gates)

Usage:
    python self_pruning_cnn.py
"""

import copy
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# Config
# =============================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS = 30
LR = 1e-3
LAMBDAS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]   # sparsity pressure sweep (conv nets need smaller
                                      # lambdas than the MLP -- conv weights are shared/
                                      # reused across spatial positions, so each one
                                      # matters more; over-pruning collapses accuracy fast)
SPARSITY_THRESHOLD = 1e-2
HARD_PRUNE_THRESHOLDS = [0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.5]
SEED = 42
GATE_INIT = 4.0   # sigmoid(4.0) ~= 0.982 -> gates start almost fully "open"


# =============================================================================
# Part 1: Prunable layers
# =============================================================================

class PrunableConv2d(nn.Module):
    """
    A 2D convolution layer where every entry of the weight tensor is gated
    by a learnable, per-weight sigmoid gate -- the same mechanism as
    PrunableLinear, applied to convolutional filters.

    gate_scores has the exact same shape as the conv weight tensor:
    (out_channels, in_channels, kernel_h, kernel_w). Note this means gates
    are per-weight, not per-filter/per-channel -- so a "pruned" connection
    zeroes a single entry inside a filter, not the whole filter. This
    mirrors the case study's original per-weight gating spec, extended to
    convolutions.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, bias=True, gate_init=GATE_INIT):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, *self.kernel_size)
        )
        self.gate_scores = nn.Parameter(
            torch.full((out_channels, in_channels, *self.kernel_size), gate_init)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def get_gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.get_gates()
        pruned_weight = self.weight * gates
        return F.conv2d(x, pruned_weight, self.bias, stride=self.stride, padding=self.padding)

    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}')


class PrunableLinear(nn.Module):
    """Fully-connected version of the same gated-weight mechanism (used for the
    classifier head after the convolutional feature extractor)."""

    def __init__(self, in_features, out_features, bias=True, gate_init=GATE_INIT):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), gate_init))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def get_gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.get_gates()
        pruned_weight = self.weight * gates
        return F.linear(x, pruned_weight, self.bias)

    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'


# =============================================================================
# Part 2: The self-pruning CNN
# =============================================================================

class SelfPruningCNN(nn.Module):
    """
    A standard small CNN for CIFAR-10, built entirely from PrunableConv2d and
    PrunableLinear layers.

    Architecture (VGG-style, 3 conv blocks + classifier head):
        [Conv(3->32)  -> ReLU -> MaxPool]  32x32 -> 16x16
        [Conv(32->64) -> ReLU -> MaxPool]  16x16 -> 8x8
        [Conv(64->128)-> ReLU -> MaxPool]  8x8   -> 4x4
        Flatten (128*4*4 = 2048)
        [Linear(2048->256) -> ReLU]
        [Linear(256->10)]  (logits)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        self.conv1 = PrunableConv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = PrunableConv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = PrunableConv2d(64, 128, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()

        self.fc1 = PrunableLinear(128 * 4 * 4, 256)
        self.fc2 = PrunableLinear(256, num_classes)

        # Every gated layer, for sparsity loss / stats / plotting.
        self.prunable_layers = [self.conv1, self.conv2, self.conv3, self.fc1, self.fc2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))   # -> (B, 32, 16, 16)
        x = self.pool(self.relu(self.conv2(x)))   # -> (B, 64, 8, 8)
        x = self.pool(self.relu(self.conv3(x)))   # -> (B, 128, 4, 4)
        x = x.view(x.size(0), -1)                 # -> (B, 2048)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)                           # logits
        return x

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of all gate values (already non-negative post-sigmoid),
        summed across every prunable layer in the network."""
        total = 0.0
        for layer in self.prunable_layers:
            total = total + layer.get_gates().sum()
        return total

    @torch.no_grad()
    def sparsity_level(self, threshold: float = SPARSITY_THRESHOLD) -> float:
        """% of weights (across conv + linear layers combined) whose gate
        value is below `threshold`."""
        total_weights, pruned_weights = 0, 0
        for layer in self.prunable_layers:
            gates = layer.get_gates()
            total_weights += gates.numel()
            pruned_weights += (gates < threshold).sum().item()
        return 100.0 * pruned_weights / total_weights

    @torch.no_grad()
    def per_layer_sparsity(self, threshold: float = SPARSITY_THRESHOLD) -> dict:
        """Sparsity broken down per layer -- useful to see whether conv layers
        and FC layers prune at different rates."""
        result = {}
        names = ["conv1", "conv2", "conv3", "fc1", "fc2"]
        for name, layer in zip(names, self.prunable_layers):
            gates = layer.get_gates()
            pruned = (gates < threshold).sum().item()
            result[name] = 100.0 * pruned / gates.numel()
        return result

    @torch.no_grad()
    def all_gate_values(self) -> torch.Tensor:
        return torch.cat([layer.get_gates().flatten() for layer in self.prunable_layers])


def total_loss_fn(logits, targets, model: SelfPruningCNN, lam: float, criterion=None):
    """Total Loss = ClassificationLoss + lambda * SparsityLoss"""
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    cls_loss = criterion(logits, targets)
    sparsity = model.sparsity_loss()
    total = cls_loss + lam * sparsity
    return total, cls_loss, sparsity


# =============================================================================
# Part 3: Data
# =============================================================================

def get_dataloaders(batch_size: int = BATCH_SIZE):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    test_set = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# =============================================================================
# Part 4: Train / evaluate
# =============================================================================

def train_one_epoch(model, loader, optimizer, lam):
    model.train()
    running_total, running_cls, running_sparsity = 0.0, 0.0, 0.0
    correct, seen = 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(images)
        total, cls, sparsity = total_loss_fn(logits, labels, model, lam)
        total.backward()
        optimizer.step()

        running_total += total.item() * images.size(0)
        running_cls += cls.item() * images.size(0)
        running_sparsity += sparsity.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += images.size(0)

    return {
        "total_loss": running_total / seen,
        "cls_loss": running_cls / seen,
        "sparsity_loss": running_sparsity / seen,
        "train_acc": 100.0 * correct / seen,
    }


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, seen = 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += images.size(0)
    return 100.0 * correct / seen


def run_experiment(lam: float, train_loader, test_loader, epochs: int = EPOCHS):
    print(f"\n{'='*60}\nTraining CNN with lambda = {lam}\n{'='*60}")
    torch.manual_seed(SEED)

    model = SelfPruningCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        stats = train_one_epoch(model, train_loader, optimizer, lam)
        sparsity_level = model.sparsity_level(SPARSITY_THRESHOLD)
        stats["sparsity_level"] = sparsity_level
        history.append(stats)
        print(f"  Epoch {epoch:2d}/{epochs} | total={stats['total_loss']:.4f} "
              f"cls={stats['cls_loss']:.4f} train_acc={stats['train_acc']:.2f}% "
              f"sparsity={sparsity_level:.2f}%")

    test_acc = evaluate(model, test_loader)
    final_sparsity = model.sparsity_level(SPARSITY_THRESHOLD)
    elapsed = time.time() - start

    print(f"  -> Finished in {elapsed:.1f}s | Test acc={test_acc:.2f}% | Final sparsity={final_sparsity:.2f}%")
    print(f"  -> Per-layer sparsity: {model.per_layer_sparsity(SPARSITY_THRESHOLD)}")

    return {
        "lambda": lam,
        "test_accuracy": test_acc,
        "sparsity_level": final_sparsity,
        "per_layer_sparsity": model.per_layer_sparsity(SPARSITY_THRESHOLD),
        "history": history,
        "model": model,
    }


# =============================================================================
# Part 5: Plotting
# =============================================================================

def plot_gate_distribution(model: SelfPruningCNN, lam: float, out_path: str):
    gates = model.all_gate_values().cpu().numpy()

    plt.figure(figsize=(7, 5))
    plt.hist(gates, bins=100, color="#4C72B0", edgecolor="none")
    plt.title(f"Distribution of Final Gate Values - CNN (lambda = {lam})")
    plt.xlabel("Gate value (sigmoid(gate_score))")
    plt.ylabel("Count")
    plt.yscale("log")
    plt.axvline(SPARSITY_THRESHOLD, color="red", linestyle="--",
                label=f"prune threshold = {SPARSITY_THRESHOLD}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved gate distribution plot to {out_path}")


# =============================================================================
# Part 6: Hard-prune validation
# =============================================================================
# Soft gate sparsity (gate < threshold) doesn't guarantee those weights
# contribute nothing -- sigmoid never reaches exactly 0. This sweep
# irreversibly zeroes weights below each threshold and re-measures accuracy,
# to find the network's REAL prunability rather than trusting the soft metric.

def achieved_sparsity(model: SelfPruningCNN, threshold: float) -> float:
    total, pruned = 0, 0
    for layer in model.prunable_layers:
        gates = layer.get_gates()
        total += gates.numel()
        pruned += (gates < threshold).sum().item()
    return 100.0 * pruned / total


def hard_prune_copy(model: SelfPruningCNN, threshold: float) -> SelfPruningCNN:
    """Return a deep copy of model with weights below `threshold` hard-zeroed.
    Only `weight` is touched -- surviving gate_scores are left exactly as
    trained, so this is a faithful test of what the network actually needs."""
    pruned = copy.deepcopy(model)
    with torch.no_grad():
        for layer in pruned.prunable_layers:
            gates = layer.get_gates()
            mask = (gates >= threshold).float()
            layer.weight.mul_(mask)
    return pruned


def hard_prune_sweep(model: SelfPruningCNN, test_loader, out_path: str,
                      thresholds=HARD_PRUNE_THRESHOLDS):
    results = []
    for t in thresholds:
        sparsity = achieved_sparsity(model, t)
        pruned_model = hard_prune_copy(model, t)
        acc = evaluate(pruned_model, test_loader)
        results.append((t, sparsity, acc))
        print(f"  hard-prune threshold={t:<8} sparsity={sparsity:6.2f}%  hard_test_acc={acc:6.2f}%")

    thresholds_, sparsities, accs = zip(*results)
    plt.figure(figsize=(7, 5))
    plt.plot(sparsities, accs, marker="o", color="#C44E52")
    plt.xlabel("Achieved Sparsity (%)")
    plt.ylabel("Test Accuracy After Hard Pruning (%)")
    plt.title("CNN: Real Sparsity vs. Accuracy Tradeoff (hard pruning)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved hard-prune sweep plot to {out_path}")
    return results


# =============================================================================
# Part 7: Main
# =============================================================================

def main():
    train_loader, test_loader = get_dataloaders()

    results = []
    best_result = None

    for lam in LAMBDAS:
        result = run_experiment(lam, train_loader, test_loader)
        results.append(result)

        if best_result is None:
            best_result = result
        else:
            best_acc_so_far = max(r["test_accuracy"] for r in results)
            if (result["test_accuracy"] >= best_acc_so_far - 5.0
                    and result["sparsity_level"] > best_result["sparsity_level"]):
                best_result = result

    # Save summary table
    summary = [{"lambda": r["lambda"],
                "test_accuracy": r["test_accuracy"],
                "sparsity_level": r["sparsity_level"],
                "per_layer_sparsity": r["per_layer_sparsity"]} for r in results]
    with open("cnn_results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n\n===== CNN SUMMARY =====")
    print(f"{'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity Level':>15}")
    for r in summary:
        print(f"{r['lambda']:>10.1e} | {r['test_accuracy']:>13.2f}% | {r['sparsity_level']:>14.2f}%")

    # Gate distribution plot for the best model
    plot_gate_distribution(best_result["model"], best_result["lambda"],
                            "cnn_gate_distribution_best_model.png")

    # Hard-prune validation sweep on the best model
    print(f"\nRunning hard-prune validation sweep on best model (lambda={best_result['lambda']})...")
    hard_prune_sweep(best_result["model"], test_loader,
                      "cnn_hard_prune_sparsity_vs_accuracy.png")

    # Save best model checkpoint
    torch.save(best_result["model"].state_dict(), "cnn_best_model.pt")
    print(f"\nBest CNN model (lambda={best_result['lambda']}) saved to cnn_best_model.pt")


if __name__ == "__main__":
    main()