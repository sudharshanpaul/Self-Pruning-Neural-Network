"""
Hard-prune threshold sweep.

Instead of relying on a single soft threshold (1e-2) to report "sparsity
level," this sweeps several HARD-prune thresholds on a trained model and
measures real test accuracy after irreversibly zeroing weights below each
threshold. This reveals the network's *true* tolerance to pruning, since
soft gates near zero can still contribute meaningful aggregate signal (as
shown by hard_prune_check.py).

Usage:
    python hard_prune_sweep.py
"""

import copy
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import SelfPruningNet
from train import get_dataloaders, evaluate, DEVICE

# Sweep across a wide range, from "barely prune anything" to "prune almost everything"
THRESHOLDS = [0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9]


def hard_prune_copy(model: SelfPruningNet, threshold: float) -> SelfPruningNet:
    """Return a deep copy of model with weights below `threshold` hard-zeroed."""
    pruned = copy.deepcopy(model)
    with torch.no_grad():
        for layer in pruned.prunable_layers:
            gates = layer.get_gates()
            mask = (gates >= threshold).float()
            layer.weight.mul_(mask)
    return pruned


def achieved_sparsity(model: SelfPruningNet, threshold: float) -> float:
    total, pruned = 0, 0
    for layer in model.prunable_layers:
        gates = layer.get_gates()
        total += gates.numel()
        pruned += (gates < threshold).sum().item()
    return 100.0 * pruned / total


def main():
    _, test_loader = get_dataloaders()

    model = SelfPruningNet().to(DEVICE)
    model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
    model.eval()

    results = []
    for t in THRESHOLDS:
        sparsity = achieved_sparsity(model, t)
        pruned_model = hard_prune_copy(model, t)
        acc = evaluate(pruned_model, test_loader)
        results.append((t, sparsity, acc))
        print(f"threshold={t:<8} sparsity={sparsity:6.2f}%  hard_test_acc={acc:6.2f}%")

    thresholds, sparsities, accs = zip(*results)

    plt.figure(figsize=(7, 5))
    plt.plot(sparsities, accs, marker="o", color="#C44E52")
    plt.xlabel("Achieved Sparsity (%)")
    plt.ylabel("Test Accuracy After Hard Pruning (%)")
    plt.title("Real Sparsity vs. Accuracy Tradeoff (hard pruning)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("hard_prune_sparsity_vs_accuracy.png", dpi=150)
    print("\nSaved plot to hard_prune_sparsity_vs_accuracy.png")


if __name__ == "__main__":
    main()