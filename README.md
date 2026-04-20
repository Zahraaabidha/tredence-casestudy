# Self-Pruning Neural Network
### Tredence AI Engineer Intern Case Study

**Author:** Aabidha | SRM Institute of Science and Technology, Chennai
**GitHub:** [github.com/Zahraaabidha](https://github.com/Zahraaabidha)

---

## What This Is

A neural network that **learns which of its own weights to remove — during training, not after.**

Standard pruning is a two-stage process: train fully, then cut weak connections. This implementation merges both stages. Every weight in the fully-connected layers has a paired learnable gate parameter. As the network trains, the classification loss pushes important gates open while an L1 sparsity penalty keeps unimportant ones closed.

```
gate          = sigmoid(gate_score)            value in (0, 1)
pruned_weight = weight * gate                  gate~0 kills the connection
total_loss    = CrossEntropy + lambda * L1(all gates) / gate_count
```

---

## Architecture

```
CIFAR-10 Input (3 x 32 x 32)
    |
CNN Feature Extractor
    Conv(3->32) x2  + BN + ReLU + MaxPool
    Conv(32->64) x2 + BN + ReLU + MaxPool
    Conv(64->128) x2 + BN + ReLU + AvgPool  ->  128-d vector
    |
Prunable Classifier Head
    PrunableLinear(128 -> 256) + BN + ReLU + Dropout
    PrunableLinear(256 -> 128) + BN + ReLU + Dropout
    PrunableLinear(128 -> 10)  -> class logits
```

66,816 prunable parameters in the FC head. Conv layers extract spatial features with dense connectivity; the prunable FC head learns which feature combinations matter for each class.

---

## Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) | Compression |
|--------|------------------|--------------------|-------------|
| 0.05   | 87.74            | 15.21              | 1.18x       |
| 0.1    | **88.10**        | 15.87              | 1.19x       |
| 0.3    | 87.73            | **19.96**          | **1.25x**   |

Notable: lambda=0.1 outperformed lambda=0.05 (88.10% vs 87.74%), suggesting moderate sparsity pressure acts as regularisation — pruning redundant connections reduces overfitting.

---

## How to Run

```bash
pip install -r requirements.txt
python self_pruning_network.py
```

CIFAR-10 downloads automatically (~170MB). Runtime: ~10 min with GPU, ~60 min CPU.

**Outputs saved to `results/`:**

| File | Contents |
|------|----------|
| `gate_dist_lambda_*.png` | Gate value histograms per lambda |
| `training_curves_lambda_*.png` | Accuracy + sparsity over epochs |
| `summary_dashboard.png` | 4-panel results dashboard |
| `per_class_accuracy.png` | Per-class breakdown across lambdas |
| `results_summary.csv` | Final numbers table |

---

## Project Structure

```
tredence-ai-intern-casestudy/
├── self_pruning_network.py   <- complete implementation
├── report.md                 <- technical report with analysis
├── requirements.txt
├── results/
│   ├── gate_dist_lambda_0.05.png
│   ├── gate_dist_lambda_0.1.png
│   ├── gate_dist_lambda_0.3.png
│   ├── training_curves_lambda_0.05.png
│   ├── training_curves_lambda_0.1.png
│   ├── training_curves_lambda_0.3.png
│   ├── summary_dashboard.png
│   ├── per_class_accuracy.png
│   └── results_summary.csv
└── README.md
```

---

## Key Design Decisions

**Why CNN + prunable FC (not flat MLP)?**
CIFAR-10 is spatial image data. Conv layers capture local structure efficiently. Pruning the FC classifier head — which holds the bulk of redundant parameters — is where the technique has most impact. This mirrors real architectures.

**Why gate init at sigmoid(-3.0) = 0.047?**
Gates start nearly closed, just above the prune threshold. Classification gradient pushes important gates upward; L1 keeps unimportant ones down. This is the correct competitive dynamic — gates must earn their survival.

**Why L1 (not L2) sparsity?**
L1 gradient is constant — pushes gates to exactly zero. L2 gradient weakens as values shrink, stalling near zero. L1 penalises existence; L2 penalises magnitude.

**Why adaptive lambda scheduling?**
Full lambda from epoch 1 competes with classification learning before the network has learned meaningful representations. The 3-phase schedule (warmup -> ramp -> full) lets the network classify well first, then prune redundancies — matching production pruning pipelines.

**Why normalised sparsity loss?**
Dividing by gate count keeps the loss in (0,1) regardless of network size. Lambda is directly interpretable and doesn't need re-tuning when architecture changes.

---

## About the Author

Third-year CS student at SRM Institute of Science and Technology, Chennai. Research background in AI pipeline design — co-authored an IEEE conference paper on ELYSIUM, a multi-model pipeline for AI-driven drug candidate discovery using knowledge graph-augmented molecular reasoning. This case study extends that interest into model efficiency and compression.