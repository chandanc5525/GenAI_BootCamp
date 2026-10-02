# Hyperparameters in PyTorch: Linear Regression vs Binary vs Multiclass Classification

**Author:** Chandan Chaudhari ([GitHub: chandanc5525](https://github.com/chandanc5525))

**Topic:** Professional study notes on hyperparameter design for supervised learning in PyTorch


**Framework:** PyTorch 2.x

---

## Table of Contents

1. [Why This Document Exists](#1-why-this-document-exists)
2. [Parameters vs Hyperparameters](#2-parameters-vs-hyperparameters)
3. [The Three Tasks at a Glance](#3-the-three-tasks-at-a-glance)
4. [Shared Hyperparameters (Apply to All Three Tasks)](#4-shared-hyperparameters-apply-to-all-three-tasks)
5. [Linear Regression in PyTorch](#5-linear-regression-in-pytorch)
6. [Binary Classification in PyTorch](#6-binary-classification-in-pytorch)
7. [Multiclass Classification in PyTorch](#7-multiclass-classification-in-pytorch)
8. [Side-by-Side Comparison](#8-side-by-side-comparison)
9. [Common Pitfalls and Debugging](#9-common-pitfalls-and-debugging)
10. [A Systematic Tuning Workflow](#10-a-systematic-tuning-workflow)
11. [Reproducibility Checklist](#11-reproducibility-checklist)
12. [Interview-Style Questions](#12-interview-style-questions)
13. [Quick Cheat Sheet](#13-quick-cheat-sheet)
14. [References](#14-references)

---

## 1. Why This Document Exists

Linear regression, binary classification and multiclass classification look almost identical in PyTorch: a model, a loss, an optimizer and a training loop. The differences are small in code but large in meaning. A wrong choice of **output layer, loss function, target dtype or metric** silently produces a model that trains but is wrong.

This document explains:

- which hyperparameters are *task-specific* (output size, loss, activation, threshold, class weights)
- which are *shared* (learning rate, batch size, optimizer, regularization, scheduler)
- how each choice affects optimization and generalization
- how to implement and tune them correctly in PyTorch

---

## 2. Parameters vs Hyperparameters

| | Parameters | Hyperparameters |
|---|---|---|
| Definition | Values learned from data | Values set *before/outside* training |
| Examples | Weights `W`, biases `b` | Learning rate, batch size, epochs, dropout, loss choice |
| Updated by | Gradient descent (`optimizer.step()`) | You, or a search algorithm (grid, random, Bayesian) |
| PyTorch access | `model.parameters()` | Variables in your config / `optimizer` arguments |

**Hyperparameter categories used in these notes:**

1. **Model / architecture:** depth, width, activation, dropout, normalization, output head
2. **Optimization:** optimizer, learning rate, momentum, betas, weight decay, scheduler, gradient clipping
3. **Data / training loop:** batch size, epochs, shuffling, num_workers, train/val split, early stopping
4. **Task-specific:** loss function, output activation, class weights, decision threshold, label smoothing

---

## 3. The Three Tasks at a Glance

| Aspect | Linear Regression | Binary Classification | Multiclass Classification |
|---|---|---|---|
| Goal | Predict a continuous value | Predict one of 2 classes | Predict one of C > 2 classes |
| Output neurons | 1 | 1 (recommended) | C |
| Output activation (model) | None (identity) | None (raw logit) | None (raw logits) |
| Activation at inference | None | Sigmoid | Softmax |
| Default loss | `nn.MSELoss` | `nn.BCEWithLogitsLoss` | `nn.CrossEntropyLoss` |
| Target dtype | `float32` | `float32` (0.0 / 1.0) | `int64` / `long` (class indices) |
| Target shape | `(N, 1)` (match output) | `(N, 1)` (match output) | `(N,)` |
| Prediction rule | Output value directly | `sigmoid(logit) > threshold` | `argmax(logits)` |
| Key metrics | MAE, RMSE, R² | Precision, Recall, F1, ROC-AUC, PR-AUC | Accuracy, macro/weighted F1, confusion matrix, top-k |
| Imbalance handling | n/a (use weighted loss on outliers / transforms) | `pos_weight`, threshold tuning, resampling | `weight=` per class, resampling, focal loss |
| Task-specific knob | Loss type (MSE/L1/Huber) | Threshold, `pos_weight` | `weight`, `label_smoothing`, `ignore_index` |

> **Golden rule:** In PyTorch, **do not put Sigmoid/Softmax inside the model** when using `BCEWithLogitsLoss` / `CrossEntropyLoss`. These losses apply the activation internally in a numerically stable way.

---

## 4. Shared Hyperparameters (Apply to All Three Tasks)

### 4.1 Learning Rate (LR): the most important hyperparameter

The update rule of gradient descent:

$$\theta_{t+1} = \theta_t - \eta \, \nabla_\theta \mathcal{L}(\theta_t)$$

where $\eta$ is the learning rate.

| LR too small | LR too large |
|---|---|
| Very slow convergence | Loss oscillates or diverges (`nan`) |
| Stuck on plateaus | Overshoots minima |
| Wastes compute | Training unstable |

**Typical starting points**

| Optimizer | Starting LR |
|---|---|
| SGD (with momentum 0.9) | `1e-2` to `1e-1` |
| Adam / AdamW | `1e-3` (often `3e-4` for deeper nets) |
| RMSprop | `1e-3` to `1e-4` |

**LR range test:** increase LR exponentially over a few hundred steps while recording loss. Pick an LR roughly one order of magnitude below where the loss starts exploding.

```python
import torch

def lr_range_test(model, loss_fn, loader, device, start=1e-7, end=1.0, steps=100):
    optimizer = torch.optim.SGD(model.parameters(), lr=start)
    gamma = (end / start) ** (1 / steps)
    lrs, losses = [], []
    lr = start
    data_iter = iter(loader)
    for _ in range(steps):
        try:
            xb, yb = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            xb, yb = next(data_iter)
        xb, yb = xb.to(device), yb.to(device)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        lrs.append(lr); losses.append(loss.item())
        lr *= gamma
    return lrs, losses
```

### 4.2 Batch Size

| Small batch (16–64) | Large batch (256–4096) |
|---|---|
| Noisy gradients → regularizing effect | Smooth gradients, stable |
| Better generalization often | Faster per epoch on GPU |
| More updates per epoch | Fewer updates per epoch |
| Slower wall-clock | Can generalize worse without LR scaling |

**Linear scaling heuristic:** when batch size is multiplied by *k*, multiply LR by about *k* (and add warmup).
**Tabular default:** 32–256. **Memory limit:** reduce batch size or use gradient accumulation.

```python
accum_steps = 4  # effective batch = batch_size * 4
optimizer.zero_grad()
for i, (xb, yb) in enumerate(loader):
    loss = loss_fn(model(xb), yb) / accum_steps
    loss.backward()
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 4.3 Epochs and Early Stopping

An **epoch** is one full pass over the training set. Too few epochs cause underfitting. Too many cause overfitting. Instead of guessing, set a generous maximum and use **early stopping** on validation loss.

```python
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.counter, self.best_state = float("inf"), 0, None

    def step(self, val_loss, model):
        if val_loss < self.best - self.min_delta:
            self.best, self.counter = val_loss, 0
            self.best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            return False
        self.counter += 1
        return self.counter >= self.patience
```

### 4.4 Optimizer Choice

| Optimizer | Key hyperparameters | Notes |
|---|---|---|
| `SGD` | `lr`, `momentum`, `nesterov`, `weight_decay` | Strong generalization, needs LR tuning/schedules |
| `Adam` | `lr`, `betas=(0.9, 0.999)`, `eps=1e-8` | Fast default; L2 `weight_decay` is coupled to gradient |
| `AdamW` | `lr`, `betas`, `weight_decay` | **Decoupled weight decay: preferred modern default** |
| `RMSprop` | `lr`, `alpha`, `momentum` | Useful for non-stationary objectives |

- **Momentum** (typically 0.9) accumulates a velocity so updates smooth out noise and speed up along consistent directions.
- **Adam betas:** `beta1` controls the first-moment (mean) average, `beta2` the second-moment (variance) average.
- **eps** avoids division by zero; raising it to `1e-6`–`1e-4` can stabilize training in mixed precision.

### 4.5 Regularization

| Technique | Hyperparameter | Typical range | Effect |
|---|---|---|---|
| L2 / weight decay | `weight_decay` | `1e-5` – `1e-2` | Shrinks weights, reduces variance |
| L1 | penalty λ (manual) | `1e-6` – `1e-3` | Sparse weights / feature selection |
| Dropout | `p` | 0.1 – 0.5 | Randomly zeroes activations during training |
| Early stopping | `patience` | 5 – 20 | Stops before overfitting |
| Data augmentation | domain specific | n/a | Increases effective data |
| Label smoothing (classification) | `label_smoothing` | 0.0 – 0.2 | Softens hard targets, improves calibration |

Manual L1 in PyTorch:

```python
l1_lambda = 1e-5
l1_penalty = sum(p.abs().sum() for p in model.parameters())
loss = base_loss + l1_lambda * l1_penalty
```

> Remember `model.train()` activates dropout/batch-norm training behavior and `model.eval()` disables it. Forgetting `model.eval()` during validation is a classic bug.

### 4.6 Learning Rate Schedulers

| Scheduler | Behavior | Key hyperparameters |
|---|---|---|
| `StepLR` | Multiply LR by `gamma` every `step_size` epochs | `step_size`, `gamma` |
| `MultiStepLR` | Decay at chosen milestones | `milestones`, `gamma` |
| `ExponentialLR` | Smooth exponential decay | `gamma` |
| `CosineAnnealingLR` | Cosine decay to `eta_min` | `T_max`, `eta_min` |
| `OneCycleLR` | Warm-up then anneal (super-convergence) | `max_lr`, `total_steps` |
| `ReduceLROnPlateau` | Reduce when a metric stalls | `factor`, `patience`, `mode` |

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=5
)
# after each validation epoch:
scheduler.step(val_loss)
```

### 4.7 Weight Initialization

| Init | Best with | PyTorch |
|---|---|---|
| Xavier / Glorot | tanh, sigmoid | `nn.init.xavier_uniform_` |
| Kaiming / He | ReLU family | `nn.init.kaiming_normal_(w, nonlinearity="relu")` |
| Zeros for bias | most cases | `nn.init.zeros_(b)` |

PyTorch's `nn.Linear` default is Kaiming-uniform with `a=√5`, which is reasonable, but explicit init matters for deep nets.

### 4.8 Architecture Hyperparameters (for MLPs)

- **Depth:** number of hidden layers (1–4 for tabular data).
- **Width:** neurons per layer (32–512). Rule of thumb: start between input size and output size, then grow while validation improves.
- **Activation:** ReLU default; LeakyReLU/GELU/SiLU to avoid dead neurons.
- **Normalization:** `BatchNorm1d` (needs batch size > 1, behaves differently in eval), `LayerNorm` (batch-independent).
- **Dropout placement:** after activation, before the next linear layer; **never** on the output logits.

### 4.9 Gradient Clipping

Prevents exploding gradients:

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # call after backward(), before step()
```

### 4.10 DataLoader Hyperparameters

| Argument | Meaning | Guidance |
|---|---|---|
| `batch_size` | Samples per step | See 4.2 |
| `shuffle` | Reshuffle each epoch | `True` for train, `False` for val/test |
| `num_workers` | Parallel loading processes | 2–8; `0` for debugging |
| `pin_memory` | Faster host→GPU copy | `True` when using CUDA |
| `drop_last` | Drop incomplete final batch | Useful with BatchNorm |
| `sampler` | Custom sampling | `WeightedRandomSampler` for imbalance |

### 4.11 Feature Scaling (a data hyperparameter in disguise)

Gradient-based models are sensitive to feature scale. **Standardize** inputs (zero mean, unit variance) using statistics from the **training set only** to avoid leakage. For regression, also consider scaling the *target*.

---

## 5. Linear Regression in PyTorch

### 5.1 Model

$$\hat{y} = w^\top x + b$$

```python
import torch.nn as nn

class LinearRegressionModel(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x):
        return self.linear(x)   # shape (N, 1), no activation
```

### 5.2 Loss Function Choices (the key task-specific hyperparameter)

| Loss | Formula | Behavior | Use when |
|---|---|---|---|
| `nn.MSELoss` | $\frac{1}{N}\sum (y-\hat y)^2$ | Penalizes large errors heavily; sensitive to outliers | Clean data, Gaussian noise |
| `nn.L1Loss` (MAE) | $\frac{1}{N}\sum \lvert y-\hat y\rvert$ | Robust to outliers; non-smooth at 0 | Heavy-tailed noise |
| `nn.SmoothL1Loss` | Quadratic near 0, linear far away | Blend of both | Moderate outliers |
| `nn.HuberLoss(delta=δ)` | Quadratic if error ≤ δ else linear | `delta` controls the switch point | Robust regression with tunable threshold |

MSE corresponds to maximum likelihood under Gaussian noise; MAE corresponds to Laplace noise.

### 5.3 Hyperparameters and Their Effects

| Hyperparameter | Typical value | Notes specific to regression |
|---|---|---|
| Learning rate | SGD `1e-3`–`1e-1`; Adam `1e-3` | **Unscaled features make the loss surface elongated and slow convergence; always standardize** |
| Batch size | 32–256, or full batch for small data | Convex problem: even full-batch GD converges well |
| Epochs | 100–2000 for plain linear | Convex loss, so more epochs rarely overfit unless features are many |
| Optimizer | SGD/Adam; L-BFGS for small data | `torch.optim.LBFGS` can converge in few iterations |
| Weight decay (Ridge / L2) | `1e-4`–`1e-1` | Handles multicollinearity |
| L1 penalty (Lasso) | `1e-5`–`1e-2` | Sparse solutions |
| Elastic Net | combine L1 + L2 | Correlated features |
| Loss / `delta` | MSE default; Huber `delta≈1.0` on standardized targets | Outlier robustness |
| Target scaling | Standardize `y` | Makes LR choice transferable across problems |
| Polynomial degree / feature crosses | 1–3 | Feature-engineering hyperparameter for non-linearity |

> Linear regression with MSE is **convex**: there is a single global minimum and no local minima. Hyperparameter tuning mostly affects *speed and regularization*, not whether you reach the optimum. The closed-form solution (Normal Equation) is $w = (X^\top X)^{-1} X^\top y$; gradient descent is useful for large data.

### 5.4 Complete Training Example

```python
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

torch.manual_seed(42); np.random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- synthetic data ---
X = np.random.randn(1000, 5).astype("float32")
true_w = np.array([2.0, -1.0, 0.5, 0.0, 3.0], dtype="float32")
y = (X @ true_w + 1.5 + 0.3 * np.random.randn(1000)).astype("float32")

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler().fit(X_tr)           # fit on TRAIN only
X_tr, X_val = scaler.transform(X_tr), scaler.transform(X_val)

def to_loader(X, y, bs, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.float32).unsqueeze(1))  # (N,1)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle)

# --- hyperparameters ---
cfg = dict(lr=1e-2, batch_size=64, epochs=200, weight_decay=1e-4)

train_loader = to_loader(X_tr, y_tr, cfg["batch_size"], True)
val_loader   = to_loader(X_val, y_val, cfg["batch_size"], False)

model = nn.Linear(5, 1).to(device)
loss_fn = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

for epoch in range(cfg["epochs"]):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = sum(loss_fn(model(xb.to(device)), yb.to(device)).item() * len(xb)
                       for xb, yb in val_loader) / len(val_loader.dataset)
    if epoch % 20 == 0:
        print(f"epoch {epoch:3d} | val MSE {val_loss:.4f}")
```

### 5.5 Evaluation Metrics

| Metric | Formula / meaning | Notes |
|---|---|---|
| MAE | mean absolute error | Same unit as target, robust |
| MSE / RMSE | squared / root error | RMSE in target units, penalizes big errors |
| R² | $1 - \frac{SS_{res}}{SS_{tot}}$ | 1 = perfect, 0 = predicts the mean, can be negative |
| MAPE | mean abs % error | Breaks when targets near 0 |

### 5.6 Regression-Specific Pitfall: Shape Broadcasting

If output is `(N, 1)` and target is `(N,)`, `MSELoss` broadcasts to `(N, N)` and silently computes the **wrong** loss. Always match shapes: `y.unsqueeze(1)` or `output.squeeze(1)`.

---

## 6. Binary Classification in PyTorch

### 6.1 Model and Probability

The network outputs a single raw score (**logit**) $z$. The probability is

$$p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

```python
class BinaryClassifier(nn.Module):
    def __init__(self, in_features, hidden=64, p_drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden // 2, 1)        # logit; NO sigmoid here
        )
    def forward(self, x):
        return self.net(x)
```

### 6.2 Loss: Binary Cross-Entropy

$$\mathcal{L} = -\frac{1}{N}\sum_{i}\big[y_i \log p_i + (1-y_i)\log(1-p_i)\big]$$

| Loss | Input expected | Recommendation |
|---|---|---|
| `nn.BCELoss` | Probabilities (after Sigmoid) | Avoid; numerically less stable |
| `nn.BCEWithLogitsLoss` | **Raw logits** | **Preferred**: fuses sigmoid + BCE using the log-sum-exp trick |

### 6.3 Hyperparameters Specific to Binary Classification

#### (a) Decision Threshold

Default is 0.5, but it is a **hyperparameter that should be tuned on validation data**, not fixed.

| Goal | Move threshold |
|---|---|
| Higher recall (catch more positives, e.g. fraud, disease screening) | Lower (e.g. 0.2–0.4) |
| Higher precision (avoid false alarms, e.g. spam to inbox) | Higher (e.g. 0.6–0.8) |

```python
import numpy as np
from sklearn.metrics import precision_recall_curve

def best_threshold_f1(y_true, probs):
    prec, rec, thr = precision_recall_curve(y_true, probs)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return thr[np.argmax(f1[:-1])]
```

Changing the threshold does **not** retrain the model; it moves along the same ROC/PR curve.

#### (b) `pos_weight` for Class Imbalance

```python
n_pos, n_neg = y_train.sum(), len(y_train) - y_train.sum()
pos_weight = torch.tensor([n_neg / n_pos], device=device)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

A `pos_weight` of 5 makes each positive sample count like 5 samples in the loss. It is a *shape-of-loss* tool; threshold tuning is a *decision-time* tool. They are often used together, and you should recalibrate afterwards because `pos_weight` shifts predicted probabilities upward.

#### (c) Bias Initialization for Heavily Imbalanced Data

Initialize the output bias to the log-odds of the positive rate so training does not waste early steps learning the prior:

```python
p = n_pos / (n_pos + n_neg)
nn.init.constant_(model.net[-1].bias, float(np.log(p / (1 - p))))
```

#### (d) Other Imbalance Strategies

| Strategy | Hyperparameter | Notes |
|---|---|---|
| `WeightedRandomSampler` | sample weights | Oversamples minority per batch |
| Undersampling majority | ratio | Loses information |
| SMOTE (outside PyTorch) | k-neighbors | For tabular only; apply to training split only |
| Focal loss | `gamma` (0–5), `alpha` | Down-weights easy examples |

```python
class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha
    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - p_t) ** self.gamma * bce).mean()
```

### 6.4 Shared Hyperparameters, Tuned for Binary Classification

| Hyperparameter | Typical value | Notes |
|---|---|---|
| Learning rate | Adam `1e-3`, `3e-4` for deeper | Reduce if loss oscillates |
| Batch size | 64–512 | With imbalance, keep batches large enough to contain positives |
| Dropout | 0.2–0.5 | Tune with validation PR-AUC |
| Weight decay | `1e-4`–`1e-2` | AdamW |
| Hidden units | 32–256 | Tabular data rarely needs more |
| Label smoothing | rarely used with BCE | Can be applied manually: `y*(1-ε)+0.5*ε` |

### 6.5 Complete Training Example

```python
import torch, torch.nn as nn, numpy as np
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

X, y = make_classification(n_samples=5000, n_features=20, n_informative=10,
                           weights=[0.9, 0.1], random_state=42)   # imbalanced
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
sc = StandardScaler().fit(X_tr)
X_tr, X_val = sc.transform(X_tr), sc.transform(X_val)

def loader(X, y, bs, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.float32).unsqueeze(1))  # float, (N,1)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle)

cfg = dict(lr=1e-3, bs=128, epochs=60, wd=1e-3, hidden=64, drop=0.3)
tr_loader, val_loader = loader(X_tr, y_tr, cfg["bs"], True), loader(X_val, y_val, cfg["bs"], False)

model = BinaryClassifier(20, cfg["hidden"], cfg["drop"]).to(device)
pos_weight = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum()], dtype=torch.float32, device=device)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)

for epoch in range(cfg["epochs"]):
    model.train()
    for xb, yb in tr_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt.step()

    model.eval(); logits, ys, vloss = [], [], 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            vloss += loss_fn(out, yb).item() * len(xb)
            logits.append(out.cpu()); ys.append(yb.cpu())
    vloss /= len(val_loader.dataset)
    sched.step(vloss)

probs = torch.sigmoid(torch.cat(logits)).numpy().ravel()
y_true = torch.cat(ys).numpy().ravel()
thr = best_threshold_f1(y_true, probs)
print(f"ROC-AUC {roc_auc_score(y_true, probs):.3f} | PR-AUC {average_precision_score(y_true, probs):.3f} "
      f"| best thr {thr:.2f} | F1 {f1_score(y_true, probs > thr):.3f}")
```

### 6.6 Metrics

| Metric | Use | Caution |
|---|---|---|
| Accuracy | Balanced data only | Misleading under imbalance (99% by predicting the majority) |
| Precision / Recall / F1 | Threshold-dependent | Choose threshold on validation, not test |
| ROC-AUC | Ranking quality, threshold-free | Optimistic on heavy imbalance |
| **PR-AUC** | Imbalanced data | Preferred when positives are rare |
| Log loss / Brier score | Calibration quality | Check probability reliability |
| Confusion matrix | Error structure | Always inspect |

### 6.7 Two-Output Alternative

You *can* treat binary classification as 2-class multiclass (2 logits + `CrossEntropyLoss`). It is mathematically equivalent in capacity but uses twice the output parameters; the 1-logit sigmoid form is the standard and cleaner choice.

---

## 7. Multiclass Classification in PyTorch

### 7.1 Model and Probability

The network outputs **C logits**. Softmax converts them to a probability distribution:

$$p_k = \frac{e^{z_k}}{\sum_{j=1}^{C} e^{z_j}}, \qquad \sum_k p_k = 1$$

```python
class MulticlassClassifier(nn.Module):
    def __init__(self, in_features, num_classes, hidden=128, p_drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden // 2, num_classes)   # raw logits; NO softmax here
        )
    def forward(self, x):
        return self.net(x)
```

### 7.2 Loss: Categorical Cross-Entropy

$$\mathcal{L} = -\frac{1}{N}\sum_{i}\log p_{i, y_i}$$

`nn.CrossEntropyLoss` = `LogSoftmax` + `NLLLoss`. It expects **raw logits** of shape `(N, C)` and **integer class indices** of shape `(N,)` with dtype `torch.long` and values in `[0, C-1]`.

### 7.3 Hyperparameters Specific to Multiclass Classification

| Argument of `CrossEntropyLoss` | Meaning | Typical use |
|---|---|---|
| `weight` | 1-D tensor of size C, per-class loss weights | Class imbalance |
| `label_smoothing` | ε ∈ [0, 1) softens one-hot targets | 0.05–0.2: better calibration, less overconfidence |
| `ignore_index` | Target value to skip (default −100) | Padding labels, unlabeled samples |
| `reduction` | `mean` / `sum` / `none` | `none` for custom weighting |

#### (a) Class Weights

```python
counts = np.bincount(y_train, minlength=num_classes)
weights = counts.sum() / (num_classes * counts)           # "balanced" heuristic
class_w = torch.tensor(weights, dtype=torch.float32, device=device)
loss_fn = nn.CrossEntropyLoss(weight=class_w)
```

Softer alternative for extreme imbalance: `weights = 1 / np.sqrt(counts)`.

#### (b) Label Smoothing

Replaces the one-hot target `[0,0,1,0]` with `[ε/C, ε/C, 1-ε+ε/C, ε/C]`. It prevents the network from pushing logits to ±∞, improves calibration, and acts as regularization.

```python
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
```

#### (c) Number of Classes and Output Size

`out_features = C`. Changing C requires a new output layer. For very large C (thousands), consider sampled softmax or hierarchical softmax.

#### (d) Temperature Scaling (post-hoc calibration)

Divide logits by a temperature `T > 0` (fit on the validation set) before softmax:

$$p_k = \text{softmax}(z / T)$$

`T > 1` softens, `T < 1` sharpens. It does not change the argmax (accuracy unchanged) but improves probability calibration.

#### (e) Top-k Evaluation

```python
def topk_accuracy(logits, targets, k=5):
    topk = logits.topk(k, dim=1).indices
    return (topk == targets.unsqueeze(1)).any(dim=1).float().mean().item()
```

#### (f) Focal Loss and Class-Balanced Loss

Multiclass focal loss multiplies the per-sample CE by `(1 - p_t)^gamma`. Class-balanced loss re-weights by the effective number of samples $ (1-\beta^{n}) / (1-\beta) $ with `β ≈ 0.99–0.9999`.

### 7.4 Shared Hyperparameters, Tuned for Multiclass

| Hyperparameter | Typical value | Notes |
|---|---|---|
| Learning rate | Adam `1e-3`; SGD `0.05–0.1` + momentum 0.9 | Larger C often benefits from warmup |
| Batch size | 64–256 | Each batch should contain several classes; avoid tiny batches with rare classes |
| Weight decay | `1e-4`–`5e-4` (SGD), `1e-2` (AdamW) | |
| Dropout | 0.2–0.5 | |
| Label smoothing | 0.0–0.1 | Very common in modern recipes |
| Scheduler | Cosine / OneCycle | Often gives the best final accuracy |
| Epochs | 30–200 | Use early stopping on val loss or macro-F1 |

### 7.5 Complete Training Example

```python
import torch, torch.nn as nn, numpy as np
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

X, y = load_iris(return_X_y=True)
num_classes = len(np.unique(y))
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
sc = StandardScaler().fit(X_tr)
X_tr, X_val = sc.transform(X_tr), sc.transform(X_val)

def loader(X, y, bs, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))          # long, shape (N,)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle)

cfg = dict(lr=1e-3, bs=16, epochs=150, wd=1e-2, hidden=32, drop=0.2, smoothing=0.05)
tr_loader, val_loader = loader(X_tr, y_tr, cfg["bs"], True), loader(X_val, y_val, cfg["bs"], False)

model = MulticlassClassifier(X.shape[1], num_classes, cfg["hidden"], cfg["drop"]).to(device)
loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["smoothing"])
opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

for epoch in range(cfg["epochs"]):
    model.train()
    for xb, yb in tr_loader:
        xb, yb = xb.to(device), yb.to(device)
        if len(xb) < 2:   # BatchNorm needs >1 sample
            continue
        opt.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt.step()
    sched.step()

model.eval(); preds, ys = [], []
with torch.no_grad():
    for xb, yb in val_loader:
        preds.append(model(xb.to(device)).argmax(1).cpu()); ys.append(yb)
preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
print(classification_report(ys, preds))
print(confusion_matrix(ys, preds))
```

### 7.6 Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Fraction correct; fine for balanced classes |
| Macro-F1 | Unweighted mean of per-class F1; treats every class equally |
| Weighted-F1 | Mean weighted by class support |
| Micro-F1 | Equals accuracy for single-label multiclass |
| Top-k accuracy | Correct class within the k highest scores |
| Confusion matrix | Which classes are confused |
| Cohen's κ / MCC | Chance-corrected agreement |

### 7.7 Related Task: Multi-Label Classification (not multiclass)

Each sample can have **several** labels simultaneously. Use C output logits + `BCEWithLogitsLoss` (one sigmoid per label), targets are float multi-hot vectors of shape `(N, C)`, and tune a threshold per label.

---

## 8. Side-by-Side Comparison

### 8.1 Hyperparameter Impact Matrix

| Hyperparameter | Linear Regression | Binary Classification | Multiclass Classification |
|---|---|---|---|
| Output layer size | 1 | 1 | C |
| Loss | MSE / MAE / Huber (`delta`) | `BCEWithLogitsLoss` (`pos_weight`) | `CrossEntropyLoss` (`weight`, `label_smoothing`, `ignore_index`) |
| Decision rule hyperparameter | none | **threshold** | argmax (optional temperature) |
| Typical LR (Adam) | `1e-2`–`1e-3` | `1e-3`–`3e-4` | `1e-3`–`3e-4` |
| Sensitivity to feature scaling | Very high | High | High |
| Sensitivity to target scaling | High | n/a | n/a |
| Regularization emphasis | L2 / L1 (Ridge/Lasso/Elastic Net) | Dropout + weight decay | Dropout + weight decay + label smoothing |
| Imbalance mechanism | Weighted/robust loss | `pos_weight`, threshold, sampler, focal | `weight`, sampler, focal, class-balanced |
| Convexity of loss (single layer) | Convex | Convex (logistic regression) | Convex (softmax regression) |
| Primary evaluation | RMSE, MAE, R² | PR-AUC, F1, recall@precision | Macro-F1, confusion matrix, top-k |
| Calibration concern | n/a | Yes (threshold, probabilities) | Yes (temperature scaling) |

### 8.2 Minimal Code Diff Between the Three Tasks

```python
# ---------- Linear Regression ----------
head      = nn.Linear(d, 1)
loss_fn   = nn.MSELoss()
y         = y.float().unsqueeze(1)                    # (N,1) float
pred      = model(x)

# ---------- Binary Classification ----------
head      = nn.Linear(d, 1)
loss_fn   = nn.BCEWithLogitsLoss(pos_weight=pw)
y         = y.float().unsqueeze(1)                    # (N,1) float
pred      = (torch.sigmoid(model(x)) > threshold).int()

# ---------- Multiclass Classification ----------
head      = nn.Linear(d, C)
loss_fn   = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
y         = y.long()                                  # (N,) long
pred      = model(x).argmax(dim=1)
```

---

## 9. Common Pitfalls and Debugging

| # | Pitfall | Symptom | Fix |
|---|---|---|---|
| 1 | Sigmoid + `BCEWithLogitsLoss` (double sigmoid) | Poor learning, squashed gradients | Remove sigmoid from model |
| 2 | Softmax + `CrossEntropyLoss` (double softmax) | Slow/unstable training, low accuracy | Output raw logits |
| 3 | Float targets in `CrossEntropyLoss` | `RuntimeError` / probability-target mode used by accident | `y.long()` of shape `(N,)` |
| 4 | Long targets in `BCEWithLogitsLoss` | dtype error | `y.float()` |
| 5 | Shape mismatch `(N,1)` vs `(N,)` in MSE | Wrong loss silently (broadcast) | Align shapes |
| 6 | Forgot `optimizer.zero_grad()` | Gradients accumulate, loss explodes | Call every iteration |
| 7 | Forgot `model.eval()` / `torch.no_grad()` | Noisy validation, wasted memory | Always use for validation/test |
| 8 | Scaler fit on whole dataset | Data leakage, optimistic metrics | Fit on train only |
| 9 | Accuracy on imbalanced data | "95% accuracy" but zero recall | Use PR-AUC / F1 / confusion matrix |
| 10 | Threshold tuned on test set | Overfit evaluation | Tune on validation |
| 11 | `NaN` loss | Divergence | Lower LR, clip gradients, check inputs for NaN/inf |
| 12 | BatchNorm with batch size 1 | Error / unstable stats | `drop_last=True`, larger batch, or LayerNorm |
| 13 | Class index out of range | `IndexError: Target out of bounds` | Labels must be in `[0, C-1]` |
| 14 | Training loss falls, val loss rises | Overfitting | More regularization, early stopping, more data |
| 15 | Both losses high and flat | Underfitting / LR too low | Bigger model, higher LR, more epochs |

**Sanity checks before serious tuning**

1. Overfit a tiny batch (e.g. 16 samples) to near-zero loss. If you cannot, there is a bug.
2. Check the initial loss: for C-class CE it should be about $\ln C$; for balanced binary BCE about $\ln 2 \approx 0.693$.
3. Compare against a trivial baseline (predict the mean / majority class).
4. Monitor gradient norms and weight norms for explosion or vanishing.

---

## 10. A Systematic Tuning Workflow

1. **Fix the data pipeline first:** split, scaling, leakage checks, baseline metrics.
2. **Pick the correct head + loss + metric** (Section 3). This is correctness, not tuning.
3. **Tune in order of importance:**
   1. Learning rate (log scale)
   2. Batch size
   3. Optimizer / scheduler
   4. Weight decay and dropout
   5. Width / depth
   6. Task-specific knobs (`pos_weight`, threshold, class weights, label smoothing, Huber `delta`)
4. **Search strategy:** random search beats grid search when only a few hyperparameters matter (Bergstra & Bengio, 2012). Use Bayesian optimization (Optuna) for expensive models.
5. **Sample on the right scale:** learning rate and weight decay on a *log* scale; dropout and label smoothing on a *linear* scale.
6. **Use cross-validation for small data;** a fixed validation split for large data.
7. **Evaluate once on the held-out test set** after all decisions are final.

### Optuna Example (works for any of the three tasks)

```python
import optuna

def objective(trial):
    lr      = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    wd      = trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True)
    hidden  = trial.suggest_categorical("hidden", [32, 64, 128, 256])
    drop    = trial.suggest_float("dropout", 0.0, 0.5)
    bs      = trial.suggest_categorical("batch_size", [32, 64, 128, 256])

    model = BinaryClassifier(in_features=20, hidden=hidden, p_drop=drop).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    # ... build loaders with bs, train for N epochs ...
    # return validation loss (minimize) or negative PR-AUC
    return val_loss

study = optuna.create_study(direction="minimize",
                            pruner=optuna.pruners.MedianPruner())
study.optimize(objective, n_trials=50)
print(study.best_params)
```

---

## 11. Reproducibility Checklist

```python
import random, numpy as np, torch

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

- Log every hyperparameter (use a `cfg` dict, YAML, or tools such as Weights & Biases / MLflow / TensorBoard).
- Save the scaler/encoders together with the model; inference must use the same preprocessing.
- Save `model.state_dict()` plus the config needed to rebuild the architecture.
- Record library versions (`pip freeze`) and the dataset version/hash.
- Report mean ± std over several seeds, not a single run.

```python
torch.save({"state_dict": model.state_dict(), "cfg": cfg}, "model.pt")
ckpt = torch.load("model.pt", map_location="cpu")
model.load_state_dict(ckpt["state_dict"])
```

---

## 12. Interview-Style Questions

1. **Why use `BCEWithLogitsLoss` instead of `Sigmoid` + `BCELoss`?**
   Numerical stability: the fused version uses the log-sum-exp trick and avoids `log(0)`.
2. **Why must `CrossEntropyLoss` receive raw logits?**
   It already applies `log_softmax` internally; adding softmax first would apply it twice and distort gradients.
3. **Does changing the classification threshold require retraining?**
   No. It only changes the decision rule on the same probabilities.
4. **`pos_weight` vs threshold tuning: what is the difference?**
   `pos_weight` changes the training objective; the threshold changes the decision at inference. Both can address imbalance, and both can shift calibration.
5. **Why standardize features for linear regression with gradient descent?**
   Different scales create an elongated loss surface; gradient descent zig-zags and requires a tiny LR.
6. **What does weight decay do, and how does AdamW differ from Adam + L2?**
   Weight decay shrinks weights each step. In Adam, L2 is added to the gradient and gets rescaled by the adaptive terms; AdamW applies decay directly to the weights, decoupled from the adaptive update.
7. **How do you choose between MSE, MAE and Huber?**
   MSE for Gaussian noise without outliers, MAE for heavy tails, Huber when you want MSE's smoothness with outlier robustness.
8. **Expected initial loss for a 10-class balanced problem?**
   About $\ln 10 \approx 2.30$.
9. **Why use PR-AUC instead of ROC-AUC for rare positives?**
   ROC-AUC includes true negatives, which are plentiful, so it can look excellent even when precision is poor.
10. **What is label smoothing and why does it help?**
    It replaces hard one-hot targets with softened ones, limiting overconfidence and improving calibration and generalization.
11. **Multiclass vs multi-label: what changes in the code?**
    Softmax + CE with `long` targets vs per-label sigmoid + `BCEWithLogitsLoss` with multi-hot float targets.
12. **How do you detect over/underfitting from curves?**
    Over: train ↓, val ↑ (gap widens). Under: both high and flat.

---

## 13. Quick Cheat Sheet

| Item | Linear Regression | Binary | Multiclass |
|---|---|---|---|
| `nn.Linear(d, ?)` | `1` | `1` | `C` |
| Loss | `MSELoss` | `BCEWithLogitsLoss` | `CrossEntropyLoss` |
| Target | `float (N,1)` | `float (N,1)` | `long (N,)` |
| Inference | `out` | `sigmoid(out) > t` | `out.argmax(1)` |
| Start Adam LR | `1e-2`/`1e-3` | `1e-3` | `1e-3` |
| Regularize with | L2 / L1 / Elastic Net | Dropout, WD, `pos_weight` | Dropout, WD, label smoothing |
| Tune extra | Huber `delta` | threshold, `pos_weight` | class `weight`, smoothing, temperature |
| Report | RMSE, MAE, R² | PR-AUC, F1, recall | macro-F1, confusion matrix |

**Default recipe that works surprisingly often**

```
Optimizer : AdamW(lr=1e-3, weight_decay=1e-2)
Scheduler : CosineAnnealingLR or ReduceLROnPlateau
Batch size: 64–128
Dropout   : 0.2–0.3
Epochs    : large max (100+) + early stopping (patience 10)
Inputs    : standardized using training statistics
```

---

## 14. References

1. PyTorch Documentation: `torch.nn` loss functions, `torch.optim`, `torch.optim.lr_scheduler` (pytorch.org/docs)
2. Goodfellow, Bengio, Courville. *Deep Learning*. MIT Press, 2016.
3. Bergstra & Bengio. *Random Search for Hyper-Parameter Optimization*. JMLR, 2012.
4. Loshchilov & Hutter. *Decoupled Weight Decay Regularization (AdamW)*. ICLR, 2019.
5. Kingma & Ba. *Adam: A Method for Stochastic Optimization*. ICLR, 2015.
6. Smith. *Cyclical Learning Rates for Training Neural Networks*. WACV, 2017.
7. Lin et al. *Focal Loss for Dense Object Detection*. ICCV, 2017.
8. Müller, Kornblith, Hinton. *When Does Label Smoothing Help?* NeurIPS, 2019.
9. Guo et al. *On Calibration of Modern Neural Networks (Temperature Scaling)*. ICML, 2017.
10. Cui et al. *Class-Balanced Loss Based on Effective Number of Samples*. CVPR, 2019.
11. Akiba et al. *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD, 2019.

---

*Notes authored by **Chandan Chaudhari**. Feel free to fork, extend, and adapt for your own projects.*
