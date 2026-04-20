# Self-Pruning Neural Network
## Tredence AI Engineer Intern Case Study — Technical Report

**Author:** Aabidha | SRM Institute of Science and Technology, Chennai
**GitHub:** [github.com/Zahraaabidha](https://github.com/Zahraaabidha)

---

## Abstract

This report presents a neural network that learns to prune its own weight connections during training, rather than as a post-training step. A learnable gate parameter is associated with each weight in the fully-connected classifier layers. The classification loss pushes important gates open while an L1 sparsity penalty keeps unimportant gates closed. Experiments on CIFAR-10 across three values of the sparsity coefficient lambda demonstrate a clear accuracy-sparsity trade-off, with the network achieving 88.10% test accuracy at 15.87% sparsity under moderate pruning pressure.

---

## 1. Why L1 on Gates Encourages Sparsity

Each weight `w_ij` is paired with a gate score `g_ij`. The gate value is `sigmoid(g_ij)` in (0, 1). The sparsity loss is the normalised L1 norm of all gate values — their sum divided by total gate count.

The key property that makes L1 suitable here is its **constant gradient**. The derivative of `|x|` is `sign(x)` — it does not shrink as `x` approaches zero. The sparsity loss exerts constant downward pressure on every gate score regardless of its current magnitude.

L2 regularisation by contrast produces a gradient proportional to the value itself. As a gate shrinks, the L2 gradient weakens, stalling before the gate reaches zero — producing small weights rather than absent ones. **L1 penalises existence; L2 penalises magnitude. Only L1 produces true pruning.**

This approach connects to a broader body of work on compression. Han et al. (2015) demonstrated 90%+ of weights in large networks are redundant. The Lottery Ticket Hypothesis (Frankle & Carlin, 2019) showed sparse subnetworks exist within larger networks that match full accuracy when trained in isolation. This implementation learns the sparse subnetwork mask jointly with the weights via differentiable gating. The adaptive lambda schedule mirrors Zhu & Gupta (2018), who showed that aggressive early pruning consistently hurts both accuracy and final sparsity.

---

## 2. Architecture

```
Input (3 x 32 x 32)
    |
Conv Block 1: Conv(3->32) x2  + BN + ReLU + MaxPool   -> (32 x 16 x 16)
Conv Block 2: Conv(32->64) x2 + BN + ReLU + MaxPool   -> (64 x 8 x 8)
Conv Block 3: Conv(64->128) x2 + BN + ReLU + AvgPool  -> (128,)
    |
PrunableLinear(128 -> 256) + BN + ReLU + Dropout(0.4)
PrunableLinear(256 -> 128) + BN + ReLU + Dropout(0.4)
PrunableLinear(128 -> 10)  -> logits
```

Conv layers extract spatial features without gating. The FC head (66,816 prunable parameters) is where redundancy is highest and pruning is most impactful — mirroring MobileNet and EfficientNet's design philosophy.

**Training:** AdamW, CosineAnnealingLR, 25 epochs, batch 256, augmentation (RandomCrop, RandomHorizontalFlip, ColorJitter).

**Adaptive lambda schedule:**
- Epochs 1-7: effective lambda = 0 (classify first, no pruning)
- Epochs 8-17: effective lambda ramps linearly 0 to base lambda
- Epochs 18-25: effective lambda = base lambda (full pressure)

---

## 3. Gradient Flow Verification

Before training, the script explicitly verifies gradients reach both `weight` and `gate_scores`:

```
fc1.weight       grad norm: 0.037366
fc1.gate_scores  grad norm: 0.004435   <- gates receiving gradients
fc2.weight       grad norm: 0.045083
fc2.gate_scores  grad norm: 0.003788   <- gates receiving gradients
fc3.weight       grad norm: 0.030167
fc3.gate_scores  grad norm: 0.003546   <- gates receiving gradients

All gradients flowing correctly.
```

Non-zero gradient norms on `gate_scores` confirm the implementation is correct. Sigmoid and element-wise multiply are both differentiable, so autograd propagates through both parameters in a single `loss.backward()` call with no custom backward pass needed.

---

## 4. Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) | Compression Ratio |
|--------|------------------|--------------------|-------------------|
| 0.05   | 87.74            | 15.21              | 1.18x             |
| 0.1    | **88.10**        | 15.87              | 1.19x             |
| 0.3    | 87.73            | **19.96**          | **1.25x**         |

**Per-layer sparsity:**

| Lambda | FC1 (128->256) | FC2 (256->128) | FC3 (128->10) |
|--------|----------------|----------------|---------------|
| 0.05   | 16.1%          | 14.9%          | 0.6%          |
| 0.1    | 16.9%          | 15.4%          | 0.9%          |
| 0.3    | 20.1%          | 20.5%          | 0.9%          |

### Analysis

**lambda = 0.05:** Sparsity settles at 15.21% with 87.74% accuracy. Weak penalty retains most connections.

**lambda = 0.1:** Notably achieved *higher* test accuracy than lambda=0.05 (88.10% vs 87.74%), suggesting moderate sparsity pressure acts as regularisation — pruning redundant connections reduces overfitting, yielding better generalisation despite fewer active weights.

**lambda = 0.3:** Highest sparsity at 19.96% (1.25x compression) with only 0.37% accuracy cost vs the best model. FC1 and FC2 show 20%+ sparsity while FC3 (the output layer) remains largely intact at 0.9% — the network correctly identifies that the final classification layer is more sensitive to pruning than the hidden layers.

**Per-class sensitivity:** The cat class shows the steepest accuracy drop under high lambda (72.4% -> 69.6%), consistent with CIFAR-10 literature — fine-grained visual features require more active connections to discriminate.

---

## 5. Visualisations

### Gate Distribution (lambda = 0.1)
![Gate Distribution](results/gate_dist_lambda_0.1.png)

### Summary Dashboard
![Summary Dashboard](results/summary_dashboard.png)

### Per-Class Accuracy
![Per-Class Accuracy](results/per_class_accuracy.png)

Training dynamics plots per lambda are in `results/training_curves_lambda_*.png`. Each shows accuracy and sparsity across 25 epochs with markers at the lambda warmup and rampup boundaries.

---

## 6. Implementation Notes

**Normalised sparsity loss:** L1 sum divided by gate count keeps the loss in (0,1) regardless of network size. Lambda is directly interpretable and requires no re-tuning when architecture changes.

**BatchNorm after prunable layers:** As gates close, layer output distributions shift. BatchNorm re-centres activations each batch, preventing gradient instability as the network becomes sparse mid-training.

**Gate initialisation at -3.0:** sigmoid(-3) = 0.047. Gates start nearly closed. Classification gradient pushes important ones upward; L1 keeps the rest down. This is the correct competitive dynamic for sparse learning.

---

## 7. Limitations

**Soft masks:** Gates are continuous in (0,1). True inference speedup requires hard binary masking at deployment or structured pruning at neuron level.

**Training memory:** Every weight has a paired gate_score, doubling FC layer memory footprint during training.

**Threshold as reporting choice:** The prune threshold (0.04) is used for reporting — not enforced in the forward pass. Different thresholds give different reported sparsity for the same model.

**Benchmark scope:** Results on CIFAR-10 only. Larger benchmarks or deeper architectures would require re-tuning.

---

## 8. What I Would Explore Next

**Structured pruning:** Gate entire neurons rather than individual weights for real architectural reduction and inference speedup.

**Straight-through estimator:** Hard threshold in forward pass, sigmoid gradients in backward — closer to the discrete decision made at deployment.

**Connection to LoRA:** The gated weight mechanism is conceptually related to low-rank adaptation — both modify the effective weight matrix via a learned secondary tensor.

**Layer-wise lambda scheduling:** Per-layer sparsity pressure based on sensitivity — FC3 clearly needs less pressure than FC1 and FC2 based on these results.