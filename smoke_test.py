"""
Smoke test: runs the exact same training/eval/plotting pipeline as train.py,
but on randomly generated fake data shaped like CIFAR-10, so we can verify
everything works end-to-end without needing real dataset access.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from model import SelfPruningNet, total_loss_fn
from train import train_one_epoch, evaluate, plot_gate_distribution, SPARSITY_THRESHOLD, DEVICE


def fake_loader(n=256, batch_size=32):
    x = torch.randn(n, 3, 32, 32)
    y = torch.randint(0, 10, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)


def main():
    torch.manual_seed(0)
    train_loader = fake_loader(n=256)
    test_loader = fake_loader(n=128)

    model = SelfPruningNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    lam = 1e-6
    print("Running 2 fake epochs to verify the pipeline runs end-to-end...")
    for epoch in range(1, 3):
        stats = train_one_epoch(model, train_loader, optimizer, lam)
        sparsity = model.sparsity_level(SPARSITY_THRESHOLD)
        print(f"Epoch {epoch}: total_loss={stats['total_loss']:.4f} "
              f"cls_loss={stats['cls_loss']:.4f} train_acc={stats['train_acc']:.2f}% "
              f"sparsity={sparsity:.2f}%")

    test_acc = evaluate(model, test_loader)
    print(f"Fake test accuracy: {test_acc:.2f}%  (meaningless on random data/labels, just checking it runs)")

    plot_gate_distribution(model, lam, "smoketest_gate_distribution.png")
    print("\nSmoke test passed: training loop, eval, and plotting all ran without errors.")


if __name__ == "__main__":
    main()