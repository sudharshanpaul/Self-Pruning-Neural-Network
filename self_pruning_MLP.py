"""
================================================================================
The Self-Pruning Neural Network — Single-File Submission
================================================================================

A feed-forward neural network (MLP) that learns to prune its own weights
DURING training, rather than as a separate post-training step.

THE CORE IDEA
--------------
Every individual weight w_ij in the network is paired with a second,
equally-shaped learnable parameter called a "gate score", g_ij. On every
forward pass:

    gate_ij           = sigmoid(gate_score_ij)     # squashed to (0, 1)
    pruned_weight_ij   = weight_ij * gate_ij        # gated weight actually used

If a gate collapses toward 0, that weight's contribution to the output
vanishes -- the connection is effectively pruned -- WITHOUT the weight
ever being physically removed from the tensor. Because this is just a
chain of ordinary differentiable operations (sigmoid -> elementwise
multiply -> linear), gradients flow automatically through BOTH `weight`
and `gate_score` via standard backpropagation -- no custom backward pass
is needed.

To give the network an actual incentive to prune, an L1-style sparsity
penalty (the sum of all gate values, which is non-negative and therefore
already equals its own L1 norm) is added to the classification loss:

    Total Loss = CrossEntropyLoss + lambda * sum(all gate values)

L1 penalties are known to push values to exactly zero (rather than just
shrinking them, as an L2 penalty would), because their gradient is a
CONSTANT with respect to the value being penalized -- it keeps pushing a
gate downward by the same amount regardless of how close to zero it
already is, until the classification loss's counter-pressure (for a
weight that actually matters) reaches equilibrium against it.

WHAT THIS FILE CONTAINS
-------------------------
1. PrunableLinear   -- the custom gated linear layer (built from scratch,
                        not using torch.nn.Linear directly)
2. SelfPruningNet   -- the full feed-forward network, built from
                        PrunableLinear layers, plus the sparsity loss and
                        sparsity-level reporting utilities
3. Data loading      -- CIFAR-10 train/test loaders
4. Training / eval   -- the complete training and evaluation loop, with a
                        lambda sweep across multiple sparsity pressures
5. Hard-prune validation -- verifies that the network's pruning is REAL
                        (i.e. weights can be permanently zeroed, not just
                        soft-attenuated) by re-evaluating accuracy after
                        irreversibly zeroing "pruned" weights

USAGE
------
    python self_pruning_mlp.py

This downloads CIFAR-10 automatically (via torchvision), trains the
network across several lambda values, saves a results table, a gate-value
distribution plot for the best model, and finally a hard-prune validation
sweep + plot on that same best model.
================================================================================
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
matplotlib.use("Agg")   # non-interactive backend, so this runs on machines with no display
import matplotlib.pyplot as plt


# ==============================================================================
# Config
# ==============================================================================
# All the knobs used across the experiment live here, in one place.

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 128
EPOCHS = 100
LR = 1e-3

# Sparsity-pressure sweep. Note how small these values are: the sparsity loss
# is a SUM over millions of gate parameters, so its raw magnitude is huge
# compared to the classification loss (which is O(1)). A "normal-looking"
# lambda like 1e-2 would completely overwhelm the classification signal and
# crush every gate to 0 almost immediately -- these tiny values are what keep
# the two loss terms in a comparable, trainable range.
LAMBDAS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]

# A gate value below this is considered "pruned" for reporting purposes.
SPARSITY_THRESHOLD = 1e-2

# Wider range of thresholds used specifically for the hard-prune validation
# sweep at the end (from "barely prune anything" to "prune almost everything").
HARD_PRUNE_THRESHOLDS = [0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9]

SEED = 42

# sigmoid(4.0) ~= 0.982 -- gates start almost fully "open," so the network
# trains close to normally at first; the sparsity loss then gradually prunes
# unneeded connections over the course of training, rather than starting
# from a randomly-gated, crippled network.
GATE_INIT = 4.0


# ==============================================================================
# 1. PrunableLinear -- the custom gated linear layer
# ==============================================================================

class PrunableLinear(nn.Module):
    """
    A linear (fully-connected) layer where every individual weight is gated
    by a learnable, per-weight sigmoid gate.

    This is NOT a subclass of torch.nn.Linear -- it is built from raw
    nn.Parameter tensors, exactly like nn.Linear is internally, but with an
    extra `gate_scores` parameter added and a modified forward pass that
    applies the gating before the linear operation.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 gate_init: float = GATE_INIT):
        """
        Args:
            in_features:  size of each input sample
            out_features: size of each output sample
            bias:         whether to include a learnable bias term
            gate_init:    initial value for every entry of gate_scores (see
                          the module-level docstring for why this defaults
                          to a positive constant rather than 0 or a random
                          value).
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight parameter -- same role as in torch.nn.Linear.
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

        # The learnable gate parameter -- SAME SHAPE as weight, one gate
        # score per individual weight (not per neuron/output unit). This is
        # registered as an nn.Parameter, so the optimizer updates it jointly
        # with `weight` and `bias` during backpropagation.
        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), gate_init))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        self._reset_parameters()

    def _reset_parameters(self):
        """
        Initialize `weight` and `bias` the same way torch.nn.Linear does by
        default. This keeps the only real difference between this layer and
        a normal linear layer confined to the gating mechanism itself,
        rather than also introducing a different weight-initialization
        scheme as a confounding variable.
        """
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def get_gates(self) -> torch.Tensor:
        """Returns the current gate values (post-sigmoid), shape = weight.shape."""
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.get_gates()                      # (out_features, in_features), each in (0, 1)
        pruned_weight = self.weight * gates            # element-wise gating -- this is the whole mechanism
        return F.linear(x, pruned_weight, self.bias)   # standard linear op, using the gated weight

    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'


# ==============================================================================
# 2. SelfPruningNet -- the feed-forward network built from PrunableLinear
# ==============================================================================

class SelfPruningNet(nn.Module):
    """
    A feed-forward (MLP) classifier for CIFAR-10, built entirely from
    PrunableLinear layers, as specified by the case study
    ("a standard feed-forward neural network").

    Images are flattened before being fed in: (3, 32, 32) -> 3072.

    Architecture: 3072 -> 1024 -> 512 -> 256 -> 10
    (A few hidden layers, deliberately, so pruning has something meaningful
    to remove -- a single-layer network wouldn't show an interesting
    sparsity story.)
    """

    def __init__(self, input_dim: int = 3 * 32 * 32, num_classes: int = 10):
        super().__init__()

        self.fc1 = PrunableLinear(input_dim, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512, 256)
        self.fc4 = PrunableLinear(256, num_classes)

        self.relu = nn.ReLU()

        # Keep a handle on every prunable layer so we can iterate over them
        # generically (for the sparsity loss, sparsity-level reporting, and
        # gate-value plotting) without hardcoding layer names everywhere.
        self.prunable_layers = [self.fc1, self.fc2, self.fc3, self.fc4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)      # flatten (B, 3, 32, 32) -> (B, 3072)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)                # raw logits -- CrossEntropyLoss applies softmax internally, so no activation here
        return x

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values, summed across every PrunableLinear layer.

        Since gates = sigmoid(gate_scores) are always in (0, 1), i.e.
        already non-negative, the L1 norm reduces to a plain sum -- no
        abs() needed. This is exactly the "sum of all gate values across
        all PrunableLinear layers" the case study asks for.
        """
        total = 0.0
        for layer in self.prunable_layers:
            total = total + layer.get_gates().sum()
        return total

    @torch.no_grad()
    def sparsity_level(self, threshold: float = SPARSITY_THRESHOLD) -> float:
        """
        Percentage of weights (across the whole network) whose gate value
        is below `threshold` -- i.e., considered "pruned" for reporting.

        NOTE: this is a SOFT metric. sigmoid never reaches exactly 0, so a
        "pruned" weight under this definition still contributes a tiny,
        nonzero value to the forward pass. See hard_prune_sweep() below for
        a stricter, verified measure of true prunability.
        """
        total_weights, pruned_weights = 0, 0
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
        so each component can be logged separately during training.
    """
    if classification_criterion is None:
        classification_criterion = nn.CrossEntropyLoss()

    cls_loss = classification_criterion(logits, targets)
    sparsity = model.sparsity_loss()
    total = cls_loss + lam * sparsity
    return total, cls_loss, sparsity


# ==============================================================================
# 3. Data loading
# ==============================================================================

def get_dataloaders(batch_size: int = BATCH_SIZE):
    """Downloads (if needed) and returns CIFAR-10 train/test DataLoaders."""

    # Standard, widely-published per-channel mean/std of the CIFAR-10
    # training set, used to center and scale pixel values for stable
    # optimization.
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

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ==============================================================================
# 4. Training / evaluation loop
# ==============================================================================

def train_one_epoch(model: SelfPruningNet, loader: DataLoader, optimizer, lam: float) -> dict:
    """Runs one full training epoch and returns average-per-sample stats."""
    model.train()
    running_total, running_cls, running_sparsity = 0.0, 0.0, 0.0
    correct, seen = 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(images)
        total, cls, sparsity = total_loss_fn(logits, labels, model, lam)
        total.backward()          # gradients flow through weight, bias, AND gate_scores here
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
def evaluate(model: SelfPruningNet, loader: DataLoader) -> float:
    """Returns top-1 test accuracy (%) of `model` on `loader`."""
    model.eval()
    correct, seen = 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += images.size(0)
    return 100.0 * correct / seen


def run_experiment(lam: float, train_loader: DataLoader, test_loader: DataLoader,
                    epochs: int = EPOCHS) -> dict:
    """Trains one SelfPruningNet from scratch at a given lambda, and returns
    its final test accuracy, sparsity level, per-epoch history, and the
    trained model itself."""
    print(f"\n{'=' * 60}\nTraining with lambda = {lam}\n{'=' * 60}")
    torch.manual_seed(SEED)   # fixed seed -> the only thing that differs between runs is lambda

    model = SelfPruningNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)   # updates weight, bias, AND gate_scores jointly

    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        stats = train_one_epoch(model, train_loader, optimizer, lam)
        sparsity_level = model.sparsity_level(SPARSITY_THRESHOLD)
        stats["sparsity_level"] = sparsity_level
        history.append(stats)
        print(f"  Epoch {epoch:3d}/{epochs} | "
              f"total={stats['total_loss']:.4f} cls={stats['cls_loss']:.4f} "
              f"train_acc={stats['train_acc']:.2f}% sparsity={sparsity_level:.2f}%")

    test_acc = evaluate(model, test_loader)
    final_sparsity = model.sparsity_level(SPARSITY_THRESHOLD)
    elapsed = time.time() - start

    print(f"  -> Finished in {elapsed:.1f}s | "
          f"Test acc={test_acc:.2f}% | Final sparsity={final_sparsity:.2f}%")

    return {
        "lambda": lam,
        "test_accuracy": test_acc,
        "sparsity_level": final_sparsity,
        "history": history,
        "model": model,
    }


def plot_gate_distribution(model: SelfPruningNet, lam: float, out_path: str):
    """
    Saves a histogram of every gate value in the network.

    A successful pruning result shows a large spike near 0 (most gates
    collapsed / pruned) plus a separate cluster of gates away from 0 (the
    weights the network decided to keep) -- exactly the shape the case
    study asks the report to demonstrate.
    """
    gates = model.all_gate_values().cpu().numpy()

    plt.figure(figsize=(7, 5))
    plt.hist(gates, bins=100, color="#4C72B0", edgecolor="none")
    plt.title(f"Distribution of Final Gate Values (lambda = {lam})")
    plt.xlabel("Gate value (sigmoid(gate_score))")
    plt.ylabel("Count")
    plt.yscale("log")   # log scale: the spike at 0 usually dwarfs everything else on a linear scale
    plt.axvline(SPARSITY_THRESHOLD, color="red", linestyle="--",
                label=f"prune threshold = {SPARSITY_THRESHOLD}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved gate distribution plot to {out_path}")


# ==============================================================================
# 5. Hard-prune validation
# ==============================================================================
# The "sparsity level" reported above is a SOFT metric: it only checks
# gate < threshold, but sigmoid never reaches exactly 0, so a "pruned"
# weight still contributes a tiny nonzero value during evaluation. This
# section verifies TRUE prunability by irreversibly zeroing weights below
# each threshold and re-measuring accuracy -- confirming the network really
# can be compressed, rather than merely soft-attenuating weights it
# secretly still depends on in aggregate.

def hard_prune_copy(model: SelfPruningNet, threshold: float) -> SelfPruningNet:
    """
    Returns a deep copy of `model` with every weight entry whose gate is
    below `threshold` permanently zeroed.

    IMPORTANT: only `weight` is modified here. `gate_scores` (and therefore
    the trained, soft gate value of every SURVIVING weight) is left exactly
    as trained. Forcing survivors up to a full-strength gate of 1.0 would
    rescale the network in a second, unrelated way and make the test
    unfaithful to the question being asked: "if I permanently remove the
    weights the network marked as unneeded, and change nothing else, does
    it still work?"
    """
    pruned = copy.deepcopy(model)
    with torch.no_grad():
        for layer in pruned.prunable_layers:
            gates = layer.get_gates()
            mask = (gates >= threshold).float()   # 1.0 = keep, 0.0 = prune
            layer.weight.mul_(mask)                 # in-place: weight = weight * mask
    return pruned


def achieved_sparsity(model: SelfPruningNet, threshold: float) -> float:
    """% of gates below `threshold`, across the whole network."""
    total, pruned = 0, 0
    for layer in model.prunable_layers:
        gates = layer.get_gates()
        total += gates.numel()
        pruned += (gates < threshold).sum().item()
    return 100.0 * pruned / total


def hard_prune_sweep(model: SelfPruningNet, test_loader: DataLoader, out_path: str,
                      thresholds=HARD_PRUNE_THRESHOLDS):
    """
    Sweeps multiple hard-prune thresholds on `model`, hard-zeroing weights
    below each and re-evaluating test accuracy. Saves a plot of real
    (verified) sparsity vs. accuracy, and returns the raw (threshold,
    sparsity, accuracy) tuples.
    """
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
    plt.title("Real Sparsity vs. Accuracy Tradeoff (hard pruning)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved hard-prune sweep plot to {out_path}")
    return results


# ==============================================================================
# 6. Main
# ==============================================================================

def main():
    train_loader, test_loader = get_dataloaders()

    results = []
    best_result = None

    for lam in LAMBDAS:
        result = run_experiment(lam, train_loader, test_loader)
        results.append(result)

        # "Best" = highest sparsity while keeping test accuracy within a
        # reasonable band of the best accuracy observed so far. This is a
        # simple heuristic -- feel free to pick a different model by eye
        # once you have the full results table.
        if best_result is None:
            best_result = result
        else:
            best_acc_so_far = max(r["test_accuracy"] for r in results)
            if (result["test_accuracy"] >= best_acc_so_far - 5.0
                    and result["sparsity_level"] > best_result["sparsity_level"]):
                best_result = result

    # ---- Save the lambda-sweep summary table ----
    summary = [{"lambda": r["lambda"],
                "test_accuracy": r["test_accuracy"],
                "sparsity_level": r["sparsity_level"]} for r in results]
    with open("results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n\n===== SUMMARY =====")
    print(f"{'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity Level':>15}")
    for r in summary:
        print(f"{r['lambda']:>10.1e} | {r['test_accuracy']:>13.2f}% | {r['sparsity_level']:>14.2f}%")

    # ---- Gate value distribution plot for the best model ----
    plot_gate_distribution(best_result["model"], best_result["lambda"],
                            "gate_distribution_best_model.png")

    # ---- Save the best model's weights ----
    torch.save(best_result["model"].state_dict(), "best_model.pt")
    print(f"\nBest model (lambda={best_result['lambda']}) saved to best_model.pt")

    # ---- Hard-prune validation sweep on the best model ----
    # Confirms the reported "sparsity level" reflects genuine prunability,
    # not just a soft training-time artifact.
    print(f"\nRunning hard-prune validation sweep on best model (lambda={best_result['lambda']})...")
    hard_prune_sweep(best_result["model"], test_loader,
                      "hard_prune_sparsity_vs_accuracy.png")


if __name__ == "__main__":
    main()