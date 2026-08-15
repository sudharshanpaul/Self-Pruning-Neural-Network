# The Self-Pruning Neural Network

A feed-forward neural network (MLP) that learns to prune its own weights **during training**, via a learnable per-weight gating mechanism and an L1 sparsity penalty — rather than pruning as a separate post-training step.

Built for the Tredence AI Engineering Intern case study.

## How It Works

Every weight in the network is paired with a learnable **gate score**. During the forward pass:

```
gate  = sigmoid(gate_score)        # squashed to (0, 1)
w_eff = weight * gate              # gated ("pruned") weight actually used
```

A sparsity penalty is added to the training loss to encourage most gates to collapse toward 0:

```
Total Loss = CrossEntropyLoss + λ * sum(all gate values)
```

Since gate values are always positive (post-sigmoid), the sum of gates *is* their L1 norm — a penalty known to drive values to exactly zero rather than just shrinking them. Weights whose gate collapses near 0 stop contributing to the output, effectively pruning that connection without ever removing it structurally.

## Project Structure

```
self_pruning_nn/
├── prunable_linear.py    # Custom PrunableLinear layer (gated weight mechanism)
├── model.py               # SelfPruningNet architecture + sparsity loss
├── train.py                # CIFAR-10 training loop, lambda sweep, plotting
├── hard_prune_sweep.py    # Validates true prunability via hard (irreversible) zeroing
├── smoke_test.py           # Fake-data pipeline test (no dataset download needed)
└── images/
    ├── gate_distribution_best_model.png
    └── hard_prune_sparsity_vs_accuracy.png
```

## Architecture

A plain feed-forward network (no convolutions, per the task spec), operating on flattened CIFAR-10 images:

```
Input (3072 = 32×32×3) → PrunableLinear(1024) → ReLU
                        → PrunableLinear(512)  → ReLU
                        → PrunableLinear(256)  → ReLU
                        → PrunableLinear(10)   → logits
```

## Setup

```bash
pip install torch torchvision matplotlib
```

## Usage

**Full training run** (downloads CIFAR-10 automatically, trains across a λ sweep):

```bash
python train.py
```

Key settings at the top of `train.py`:

```python
EPOCHS = 15                       # increase for longer training
LAMBDAS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]      # sparsity trade-off sweep
SPARSITY_THRESHOLD = 1e-2         # gate value below which a weight is considered "pruned"
```

Outputs: `results_summary.json`, `gate_distribution_best_model.png`, `best_model.pt`.

**Verify real prunability** (hard-zero weights below various thresholds and re-evaluate — see [Results](#results) for why this matters):

```bash
python hard_prune_sweep.py
```

**Quick pipeline check** (no dataset download, runs on random data):

```bash
python smoke_test.py
```

## Results

Trained for 100 epochs across five λ values:

| Lambda | Test Accuracy | Sparsity Level (soft) |
|---|---|---|
| 1e-07 | 49.61% | 6.56% |
| 1e-06 | 54.83% | 42.96% |
| 1e-05 | 60.61% | 83.94% |
| **1e-04** | **62.25%** | **97.27%** |
| 1e-03 | 56.16% | 99.93% |

**λ = 1e-4 is the best model** — it achieves the highest accuracy of the entire sweep *while* also being the most heavily pruned (short of the final, over-pruned λ=1e-3 run). Interestingly, accuracy *improves* alongside sparsity for most of the sweep: with no dropout or batch norm in this MLP, the L1 gate penalty appears to act as an implicit regularizer, before eventually over-pruning and collapsing accuracy at λ=1e-3.

### Gate value distribution (best model, λ = 1e-4)

![Gate distribution](images/gate_distribution_best_model.png)

The large spike near 0 (log-scale y-axis) shows the vast majority of gates collapsed toward zero, with a much smaller population of gates retaining meaningful, non-zero values — the intended signature of successful self-pruning.

### Validating true prunability (hard pruning)

The "sparsity level" above is a **soft** metric: it counts gates below a threshold, but `sigmoid` never reaches exactly 0, so nominally "pruned" weights still contribute a tiny residual signal. To check whether the network is *really* prunable, weights below each threshold were hard-zeroed (irreversibly) and accuracy was re-measured:

![Hard pruning tradeoff](images/hard_prune_sparsity_vs_accuracy.png)

| Threshold | Achieved (hard) Sparsity | Accuracy After Hard Pruning |
|---|---|---|
| 0.0001 | 77.14% | 62.24% |
| 0.001 | 88.04% | 62.31% |
| 0.01 | 97.27% | 55.95% |
| 0.05 | 99.45% | 26.23% |
| 0.1 | 99.70% | 14.30% |
| 0.3+ | ~99.9%+ | ~10% (random-guess floor) |

**Finding:** the network tolerates real, structural removal of up to ~88% of its weights with essentially no accuracy loss. Beyond ~95–97% hard sparsity, accuracy drops off sharply, and by ~99.5%+ the network has collapsed to random-guessing (10% for 10 classes). This confirms the gating mechanism genuinely concentrates useful signal into a small subset of connections, rather than merely soft-attenuating weights without real redundancy elimination.

## Notes

- This is a plain MLP, not a CNN, per the task specification — accuracy is naturally lower than a convolutional model would achieve on CIFAR-10, since the network can't exploit spatial structure in the images.
- `gate_scores` are initialized to a positive constant (4.0 → sigmoid ≈ 0.98) so all connections start nearly "fully open," letting the network train normally before sparsity pressure gradually prunes unneeded weights.
- Only `weight` is gated — `bias` remains fully trainable and ungated throughout.

## Self-Pruning CNN (Extension)

This self-pruning idea was also extended to a CNN.

| Lambda | Test Accuracy | Sparsity |
|---|---|---|
| 1e-07 | 81.80% | 0.00% |
| **1e-06** | **82.10%** | 46.31% |
| 1e-05 | 81.12% | 54.72% |
| 1e-04 | 80.97% | 65.73% |
| 1e-03 | 75.97% | 87.86% |

Best test accuracy is at λ = 1e-6, while higher λ gives higher sparsity with lower accuracy.