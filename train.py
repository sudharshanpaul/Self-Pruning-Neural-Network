"""
Training and evaluation script for the Self-Pruning Neural Network.

Trains SelfPruningNet on CIFAR-10 for several values of lambda (the
sparsity trade-off hyperparameter), and reports, for each:
    - final test accuracy
    - final sparsity level (% of gates below threshold)

Also saves the gate-value histogram for the best model, and a results
table/plot for the report.

Usage:
    python train.py
"""

import json
import time
import copy

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import SelfPruningNet, total_loss_fn


# ----------------------------- Config ------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS = 100
LR = 1e-3
LAMBDAS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]     # low, medium, high sparsity pressure
SPARSITY_THRESHOLD = 1e-2
SEED = 42


# ------------------------------ Data --------------------------------------

def get_dataloaders(batch_size: int = BATCH_SIZE):
    # Standard CIFAR-10 normalization stats.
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


# --------------------------- Train / Eval ----------------------------------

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


# ------------------------------ Experiment ----------------------------------

def run_experiment(lam: float, train_loader, test_loader, epochs: int = EPOCHS):
    print(f"\n{'='*60}\nTraining with lambda = {lam}\n{'='*60}")
    torch.manual_seed(SEED)

    model = SelfPruningNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        stats = train_one_epoch(model, train_loader, optimizer, lam)
        sparsity_level = model.sparsity_level(SPARSITY_THRESHOLD)
        stats["sparsity_level"] = sparsity_level
        history.append(stats)
        print(f"  Epoch {epoch:2d}/{epochs} | "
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
    gates = model.all_gate_values().cpu().numpy()

    plt.figure(figsize=(7, 5))
    plt.hist(gates, bins=100, color="#4C72B0", edgecolor="none")
    plt.title(f"Distribution of Final Gate Values (lambda = {lam})")
    plt.xlabel("Gate value (sigmoid(gate_score))")
    plt.ylabel("Count")
    plt.yscale("log")   # log scale: the spike at 0 usually dwarfs everything else
    plt.axvline(SPARSITY_THRESHOLD, color="red", linestyle="--",
                label=f"prune threshold = {SPARSITY_THRESHOLD}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved gate distribution plot to {out_path}")


def main():
    train_loader, test_loader = get_dataloaders()

    results = []
    best_result = None

    for lam in LAMBDAS:
        result = run_experiment(lam, train_loader, test_loader)
        results.append(result)

        # "Best" = highest sparsity while keeping test accuracy within a
        # reasonable band. Simple heuristic: prefer the highest sparsity
        # among results whose accuracy is within 5 points of the best
        # observed accuracy so far. You may want to eyeball this yourself
        # once you have real numbers.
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
                "sparsity_level": r["sparsity_level"]} for r in results]
    with open("results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n\n===== SUMMARY =====")
    print(f"{'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity Level':>15}")
    for r in summary:
        print(f"{r['lambda']:>10.1e} | {r['test_accuracy']:>13.2f}% | {r['sparsity_level']:>14.2f}%")

    # Plot gate distribution for the best model
    plot_gate_distribution(best_result["model"], best_result["lambda"],
                            "gate_distribution_best_model.png")

    # Save best model checkpoint
    torch.save(best_result["model"].state_dict(), "best_model.pt")
    print(f"\nBest model (lambda={best_result['lambda']}) saved to best_model.pt")


if __name__ == "__main__":
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")
    else:
        print("No GPU available")
    main()