# The Self-Pruning Neural Network — Submission Report

**Repository:** https://github.com/sudharshanpaul/Self-Pruning-Neural-Network
**Dataset:** CIFAR-10 (50,000 train / 10,000 test images, 32×32×3, 10 classes)

---

## 1. Problem Statement

Build a neural network that learns to prune its own weights **during training** — instead of training a full network and then pruning it as a separate post-processing step, the network has a built-in, differentiable mechanism to identify and suppress its own weakest connections as it trains.

Two implementations were built and compared:
1. A feed-forward network (MLP), matching the literal architecture requested in the case study.
2. A convolutional network (CNN), as an extension — since the dataset is image data, a CNN is the more natural architecture for the task and gives a stronger accuracy baseline to prune from.

---

## 2. Approach

### 2.1 The gating mechanism

Every individual weight in the network is paired with a second, equally-shaped learnable parameter called a **gate score**. On every forward pass:

```
gate           = sigmoid(gate_score)          # squashed to (0, 1)
pruned_weight  = weight * gate                # gated weight actually used
output         = pruned_weight applied as usual (linear or convolution)
```

If a gate collapses toward 0, that weight's contribution to the output vanishes — the connection is effectively pruned — without the weight ever being physically removed from the tensor. Because this is just a chain of standard differentiable operations (sigmoid → elementwise multiply → linear/conv), gradients flow automatically through **both** `weight` and `gate_score` via ordinary backpropagation — no custom backward pass was needed.

This mechanism was implemented from scratch as two custom layers (not using `torch.nn.Linear` or `torch.nn.Conv2d` directly):
- `PrunableLinear(in_features, out_features)` — used in the MLP, and in the CNN's classifier head.
- `PrunableConv2d(in_channels, out_channels, kernel_size, ...)` — used in the CNN's convolutional feature extractor.

Both layers create their own `weight`, `bias`, and `gate_scores` as raw `nn.Parameter` tensors, and only use PyTorch's low-level functional operations (`F.linear`, `F.conv2d`) to perform the underlying arithmetic — the same way PyTorch's own built-in layers do internally.

### 2.2 The sparsity loss

Training with classification loss alone gives the network no incentive to prune anything — cross-entropy loss doesn't care how many gates are open. A regularization term is added:

```
Total Loss = ClassificationLoss (CrossEntropy) + λ * SparsityLoss
SparsityLoss = sum of all gate values, across every prunable layer
```

Since gate values are always in `(0, 1)` (output of a sigmoid), their sum is exactly their **L1 norm** — no `abs()` needed.

### 2.3 Why an L1 penalty on sigmoid gates encourages sparsity

L1 regularization penalizes the *magnitude* of a value linearly, and critically, its gradient with respect to that value is a **constant** (`+λ` or `−λ`), regardless of how small the value already is. This is different from L2 regularization, whose gradient shrinks proportionally to the value itself (`2λx`) — meaning L2's pushback gets weaker and weaker as a value approaches zero, so it asymptotically shrinks values small but rarely forces them to *exactly* zero.

L1's constant gradient keeps pushing a gate downward by the same amount at every step, regardless of how close to zero it already is. For a gate whose weight isn't contributing meaningfully to reducing the classification loss, there's no counteracting gradient pulling it back up — so the constant downward pressure from the L1 term keeps driving it until it saturates at (or extremely close to) zero. For a gate whose weight *is* important, the classification loss gradient pushes back and reaches an equilibrium where the gate stays open. This is the standard, well-established reason L1 penalties are used whenever exact sparsity (not just small values) is the goal.

### 2.4 Architectures

**MLP (`SelfPruningNet`)** — as literally specified in the case study ("standard feed-forward neural network"), operating on flattened images:

```
Input (3072 = 32×32×3) → PrunableLinear(1024) → ReLU
                        → PrunableLinear(512)  → ReLU
                        → PrunableLinear(256)  → ReLU
                        → PrunableLinear(10)   → logits
```

**CNN (`SelfPruningCNN`)** — built as an extension, since the dataset is image data and a CNN is the architecture that actually exploits its spatial structure:

```
Input (3×32×32)
→ PrunableConv2d(3→32, 3×3, pad=1) → ReLU → MaxPool(2×2)   [32×32 → 16×16]
→ PrunableConv2d(32→64, 3×3, pad=1) → ReLU → MaxPool(2×2)  [16×16 → 8×8]
→ PrunableConv2d(64→128, 3×3, pad=1) → ReLU → MaxPool(2×2) [8×8 → 4×4]
→ Flatten (128×4×4 = 2048)
→ PrunableLinear(2048→256) → ReLU
→ PrunableLinear(256→10) → logits
```

In both networks, `bias` parameters are **not** gated — only `weight` tensors are. Gating biases wasn't part of the specified mechanism, and biases carry comparatively little capacity relative to the weight matrices.

---

## 3. Hyperparameters and Initialization — What Was Chosen and Why

| Setting | Value | Reasoning |
|---|---|---|
| `gate_score` initialization | constant `4.0` for every gate | `sigmoid(4.0) ≈ 0.982` — every connection starts almost fully "open." This lets the network train close to normally at the start; the L1 penalty then gradually prunes unneeded connections over the course of training, rather than starting from a randomly-gated, crippled network. |
| `weight` initialization | Kaiming uniform (`nn.init.kaiming_uniform_`, matching PyTorch's own `nn.Linear`/`nn.Conv2d` default) | Keeps weight initialization standard and comparable to a normal (non-gated) network, isolating the gating mechanism as the only real architectural difference being tested. |
| Optimizer | Adam | Standard choice; updates all parameters — `weight`, `bias`, and `gate_scores` — jointly. |
| Learning rate | `1e-3` | Standard default for Adam on this scale of problem. |
| Batch size | 128 | Standard default; balances gradient stability and training speed. |
| Sparsity threshold (for reporting "sparsity level") | `1e-2` | A gate below this value is considered "pruned" for reporting purposes, as specified in the case study. |
| Random seed | 42 | Fixed for reproducibility across λ runs. |
| CIFAR-10 normalization (mean/std) | `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2470, 0.2435, 0.2616)` | Standard, widely-published per-channel statistics of the CIFAR-10 training set, used to center/scale pixel values for stable optimization. |

### Why λ ranges differ between the MLP and the CNN

The sparsity loss is a **sum** over all gates, so its raw magnitude scales with the number of gate parameters in the network (millions, in both cases). A λ value that works for one network can be wildly wrong for another with a different parameter count or a different sensitivity to pruning:

- **MLP:** each weight is used exactly once per forward pass, so an individual weight's gradient signal is comparatively weak and noisy given its high fan-in (e.g. 3072 inputs feeding `fc1`). λ range used: `1e-7` to `1e-3`.
- **CNN:** each convolutional weight is *reused* at every spatial position in its feature map, so its gradient is aggregated over many spatial locations per step — a much stronger, more consistent signal. This makes convolutional weights more sensitive to sparsity pressure at the same λ. λ range used: `1e-7` to `1e-3` (same range tested, but the CNN's sparsity climbs more conservatively at the low end and its accuracy is more sensitive at the high end — see results below).

---

## 4. Training Process

Both networks were trained with the following loop, repeated once per λ value:

1. For each batch: forward pass → compute `Total Loss = CrossEntropyLoss + λ * SparsityLoss` → backpropagate → Adam optimizer step (updates `weight`, `bias`, and `gate_scores` together).
2. After each epoch: log total loss, classification loss, sparsity loss, training accuracy, and current soft-gate sparsity level.
3. After all epochs: evaluate final test accuracy and final sparsity level on the held-out test set.
4. Repeat for each λ, then select the best-performing/most-compressed model and generate its gate-value distribution plot.

**MLP:** trained for **100 epochs**, across λ ∈ {1e-7, 1e-6, 1e-5, 1e-4, 1e-3}.

**CNN:** trained for **30 epochs**, across λ ∈ {1e-7, 1e-6, 1e-5, 1e-4, 1e-3}.

---

## 5. Results — MLP

| Lambda | Test Accuracy | Sparsity Level (%) |
|---|---|---|
| 1e-07 | 49.61% | 6.56% |
| 1e-06 | 54.83% | 42.96% |
| 1e-05 | 60.61% | 83.94% |
| **1e-04** | **62.25%** | **97.27%** |
| 1e-03 | 56.16% | 99.93% |

**λ = 1e-4 was the best model** — the highest accuracy in the entire sweep, while also being the second-most heavily pruned. Notably, accuracy *improved* alongside sparsity for most of the sweep (49.61% → 62.25% as sparsity rose from 6.56% → 97.27%), before finally collapsing at λ = 1e-3 (99.93% sparsity, accuracy down to 56.16%). Since this MLP has no dropout or batch normalization, the L1 gate penalty appears to have acted as an implicit regularizer for most of the sweep — pruning away redundant connections improved generalization — before eventually over-pruning past the point the network could tolerate.

### Gate value distribution (MLP best model, λ = 1e-4)

![MLP gate distribution](images/gate_distribution_best_model.png)

The large spike near 0 (plotted on a log-scale y-axis) shows the vast majority of gates collapsed toward zero, with a separate, smaller cluster of gates retaining meaningful non-zero values — the intended signature of successful self-pruning described in the task specification.

### 5.1 Evidence of Reduced Overfitting

Beyond the accuracy and sparsity numbers above, the per-epoch training logs allow a direct check of whether pruning reduced overfitting — specifically, whether the gap between training accuracy and test accuracy shrinks as sparsity pressure increases.

| Lambda | Final Train Acc | Test Acc | Train–Test Gap |
|---|---|---|---|
| 1e-07 | 65.55% | 49.61% | 15.94 pts |
| 1e-06 | 68.70% | 54.83% | 13.87 pts |
| 1e-05 | 70.36% | 60.61% | 9.75 pts |
| **1e-04** | 63.70% | 62.25% | **1.45 pts** |
| 1e-03 | 54.68% | 56.16% | −1.48 pts |

The train–test gap shrinks monotonically as λ increases, from nearly 16 points at the lowest sparsity pressure down to under 1.5 points at the best model (λ = 1e-4), even briefly inverting (test accuracy slightly exceeding train accuracy) at the highest λ. This is a direct, measurable signature of reduced overfitting: at low λ, the network is memorizing training-specific patterns that don't transfer to the test set, while at higher λ the pruned network is forced to rely on a smaller set of genuinely generalizable connections, closing the gap between how well it performs on data it has seen versus data it hasn't.

(Note: training accuracy here is measured under the same data augmentation — random crop and horizontal flip — used throughout training, so its absolute value is somewhat suppressed relative to accuracy on unaugmented training data. Since this augmentation is identical across all five λ runs, the comparison of the *gap* across runs remains a fair, like-for-like measurement.)

---

## 6. Verifying the MLP's Pruning Actually Worked — What We Tested, What Went Wrong, and How We Fixed It

The "sparsity level" reported above is a **soft** metric: it simply counts what fraction of gates fall below the threshold (0.01). But `sigmoid` never reaches exactly 0 — a "pruned" weight still contributes a tiny, nonzero value to the forward pass. This raised an important question: is the network really only relying on the surviving ~2.7% of its weights, or are the millions of "pruned" near-zero gates still collectively contributing meaningful signal?

**First test (flawed):** we wrote a script (`hard_prune_check.py`) to hard-zero every weight below the threshold and re-evaluate. The first version of this script contained a bug: alongside zeroing the pruned weights, it also **force-set every surviving gate to exactly 1.0**, overwriting whatever value that gate had actually learned during training (e.g. 0.6, 0.8). This artificially rescaled the surviving weights beyond what the network was ever trained to expect.

Result of the flawed test: accuracy collapsed from 62.25% → 15.45% — a huge, alarming drop that appeared to suggest the "pruned" gates were secretly doing most of the work.

**Diagnosis:** this result didn't isolate the actual question being asked. It conflated two separate interventions (zeroing pruned weights, *and* forcing survivor gates to full strength) into one test, so the accuracy drop couldn't be attributed to either cause specifically.

**Fix:** the script was corrected to touch **only** the `weight` tensor — zeroing entries below the threshold — while leaving `gate_scores` (and therefore the soft, trained gate values of survivors) completely untouched. This is the faithful version of the test: "if I permanently remove the weights the network marked as unneeded, and change nothing else, does it still work?"

**Corrected result (via a fuller threshold sweep, `hard_prune_sweep.py`):**

| Threshold | Achieved (hard) Sparsity | Accuracy After Hard Pruning |
|---|---|---|
| 0.0001 | 77.14% | 62.24% |
| 0.001 | 88.04% | 62.31% |
| 0.01 | 97.27% | 55.95% |
| 0.05 | 99.45% | 26.23% |
| 0.1 | 99.70% | 14.30% |
| 0.3 | 99.89% | 10.00% |
| 0.5 | 99.94% | 10.00% |

![MLP hard-prune tradeoff](images/hard_prune_sparsity_vs_accuracy.png)

**Corrected finding:** the network genuinely tolerates real, permanent removal of up to ~88% of its weights with essentially no accuracy cost (62.31% vs. the unpruned 62.25% baseline). Accuracy declines gradually from there, with a sharp cliff appearing between roughly 95–99.5% sparsity, collapsing to the 10%-random-guess floor (10 classes) beyond that. This confirms the pruning mechanism genuinely concentrates useful signal into a shrinking subset of connections, rather than merely soft-attenuating weights the network still secretly depends on in aggregate — the earlier alarming result was an artifact of a bug in the verification script, not a real property of the trained network.

---

## 7. Results — CNN

| Lambda | Test Accuracy | Sparsity Level (%) |
|---|---|---|
| 1e-07 | 81.80% | 0.00% |
| **1e-06** | **82.10%** | 46.31% |
| 1e-05 | 81.12% | 54.72% |
| 1e-04 | 80.97% | 65.73% |
| 1e-03 | 75.97% | 87.86% |

The CNN's best raw accuracy occurred at λ = 1e-6 (82.10%), but the model selected as "best" by a combined accuracy-and-sparsity criterion was **λ = 1e-4** — it retains accuracy within ~1 point of the peak (80.97% vs. 82.10%) while achieving substantially higher sparsity (65.73% vs. 46.31%).

As expected, the CNN's overall accuracy ceiling (~80-82%) is considerably higher than the MLP's (~62%), since convolutions exploit the spatial structure of image data that a flattened MLP cannot.

### Gate value distribution (CNN best model, λ = 1e-4)

![CNN gate distribution](images/cnn_gate_distribution_best_model.png)

---

## 8. Verifying the CNN's Pruning — Hard-Prune Validation

Having already learned from the MLP experiment that soft gate sparsity can overstate true prunability, the corrected hard-prune sweep methodology was applied directly to the CNN's best model (λ = 1e-4) from the start.

| Threshold | Achieved (hard) Sparsity | Accuracy After Hard Pruning |
|---|---|---|
| 0.0 | 0.00% | 80.97% |
| 0.0001 | 0.00% | 80.97% |
| 0.001 | 0.00% | 80.97% |
| 0.01 | 65.73% | 81.00% |
| 0.05 | 84.37% | 80.48% |
| 0.1 | 89.36% | 78.52% |
| 0.3 | 94.86% | 64.68% |
| 0.5 | 96.74% | 44.58% |

![CNN hard-prune tradeoff](images/cnn_hard_prune_sparsity_vs_accuracy.png)

**Finding:** at threshold 0.01 (the same threshold used for the CNN's soft "sparsity level" metric), the hard-pruned accuracy (81.00%) actually matched the soft/unpruned accuracy (80.97%) almost exactly — confirming that, unlike the MLP at this same threshold, the CNN's near-zero gates genuinely were not contributing meaningful residual signal. The network tolerates hard removal of up to ~89% of its weights with only a modest (~2.5 point) accuracy cost; the real cliff appears between roughly 90–97% sparsity, collapsing toward the random-guess floor beyond that.

---

## 9. MLP vs. CNN — Comparing the Pruning Behavior

Comparing both networks' hard-prune sweeps by **sparsity level achieved** (not by raw threshold value, since the two networks reach a given sparsity level at very different thresholds):

| Sparsity (~) | MLP hard accuracy | CNN hard accuracy |
|---|---|---|
| ~0% (baseline) | 62.25% | 80.97% |
| ~85–90% | 62.31% (no loss) | 80.48% (barely any loss) |
| ~95% | 55.95% (real loss, at 97.27%) | 64.68% (real loss, at 94.86%) |
| ~97–99%+ | 10–26% (collapsed) | 44.58% (at 96.74%, still declining — not yet tested beyond this point) |

Note that the CNN's hard-prune sweep was only tested up to threshold 0.5 (96.74% sparsity), so its behavior beyond that point — where the MLP continues on to full collapse — is unconfirmed. Within the range both networks were tested on, they tolerate heavy pruning about equally well, though the exact boundaries differ slightly. The MLP holds accuracy essentially flat through 88.04% sparsity (62.31%, no loss vs. the 62.25% baseline), then drops sharply by 97.27% sparsity (55.95%, a 6.4-point loss) — its cliff sits between roughly 88% and 97%. The CNN holds flat slightly further, through 84.37–89.36% sparsity (80.48% and 78.52% respectively, both within ~2.5 points of the 80.97% baseline), then drops more steeply by 94.86% sparsity (64.68%, a 16.3-point loss) — its cliff sits between roughly 89% and 95%, narrower but steeper than the MLP's.

The architectural difference shows up not in *whether* pruning works, but in **where a given threshold value lands on that curve**. At threshold 0.01, the MLP has already reached 97.27% sparsity (past its safe zone), while the CNN has only reached 65.73% (still well inside its safe zone). This reflects convolutional weight sharing: a single conv filter weight is reused at every spatial position in its feature map (e.g. up to 1024 times for a 32×32 input), so its gate receives a stronger, more consistently-aggregated gradient signal each step and tends to converge more decisively toward either fully open or fully closed. The MLP's weights are each used exactly once per forward pass with high fan-in (e.g. 3072 inputs to `fc1`), giving each individual gate a weaker, noisier gradient signal that can settle into small-but-nonzero values rather than committing fully to zero — which is exactly what caused the false alarm in Section 6, where thousands of these small-but-nonzero contributions summed into something that mattered until they were properly hard-verified.

---

## 10. Summary

- Implemented a fully custom, from-scratch gated-weight pruning mechanism (`PrunableLinear`, `PrunableConv2d`) with verified correct gradient flow through both `weight` and `gate_scores`.
- Demonstrated the mechanism successfully induces sparsity via an L1 penalty on sigmoid gate outputs, across a range of λ values, in both an MLP and a CNN.
- Identified and corrected a bug in our own verification methodology (Section 6) — an important part of validating that the reported sparsity numbers reflect genuine prunability, not just a soft training-time artifact.
- Best MLP model: λ = 1e-4, 62.25% test accuracy, 97.27% soft sparsity, verified to hold ~88% real hard-prunable sparsity with no accuracy loss.
- Best CNN model: λ = 1e-4, 80.97% test accuracy, 65.73% soft sparsity, verified to hold ~89% real hard-prunable sparsity with only modest accuracy loss.

---

## Appendix: Code

Full source code, including both architectures, training scripts, and hard-prune validation scripts, is available in the linked GitHub repository:
https://github.com/sudharshanpaul/Self-Pruning-Neural-Network