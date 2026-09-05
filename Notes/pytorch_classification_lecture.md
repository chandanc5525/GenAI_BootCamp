# PyTorch ANN Workflow — Binary & Multiclass Classification
### A Complete Lecture: Concept → Intuition → Code → Explanation
*(Companion to the Regression Workflow lecture — same style, classification focus)*

**Author:** Chandan Chaudhari | GitHub: [chandanc5525](https://github.com/chandanc5525)

---

## 1. Introduction

In the previous lecture we solved a **regression** problem (predicting a continuous number). Now we tackle **classification** — predicting a *category*.

There are two flavors:
- **Binary classification** → predict one of **2** classes (e.g., tumor: malignant vs benign).
- **Multiclass classification** → predict one of **3+** mutually exclusive classes (e.g., flower species: setosa, versicolor, virginica).

The overall PyTorch skeleton stays identical — **Data → Model → Loss → Optimizer → Training Loop → Evaluation** — but three things change, and understanding *why* they change is the whole point of this lecture:

| | Regression | Binary Classification | Multiclass Classification |
|---|---|---|---|
| **Output neurons** | 1 | 1 | N (number of classes) |
| **Output activation** | None (linear) | Sigmoid (or none, if using `BCEWithLogitsLoss`) | Softmax (or none, if using `CrossEntropyLoss`) |
| **Loss function** | `MSELoss` | `BCEWithLogitsLoss` | `CrossEntropyLoss` |
| **Target format** | Float `(N,1)` | Float `(N,1)`, values 0/1 | Long/int `(N,)`, class indices 0,1,2... |
| **Evaluation metric** | MSE, MAE, R² | Accuracy, Precision, Recall, F1, Confusion Matrix | Same as binary, extended to multiple classes |

To keep things concrete and runnable without any file upload, we'll use two tiny, famous, **built-in scikit-learn datasets**:
- **Binary:** `load_breast_cancer()` — 569 samples, 30 features, 2 classes (malignant/benign).
- **Multiclass:** `load_iris()` — 150 samples, 4 features, 3 classes (setosa/versicolor/virginica).

Both load in one line, no downloads needed — perfect for focusing on the *concepts*, not data wrangling.

---

## 2. Concept — What Changes When We Classify Instead of Regress?

A regression network outputs a raw number. A classification network needs to output something that can be interpreted as **"how confident am I in each class?"**

- For **binary classification**, the network outputs a single raw number called a **logit**. Passing it through **Sigmoid** squashes it into a probability between 0 and 1 — "probability of belonging to class 1."
- For **multiclass classification**, the network outputs one logit *per class*. Passing the whole vector through **Softmax** converts it into a probability distribution across all classes that sums to 1 — "probability of each class, competing against each other."

The **loss function** then compares this probability distribution to the true label and penalizes confident-but-wrong predictions heavily (this is the essence of **Cross-Entropy Loss**).

**Important PyTorch-specific subtlety:** `nn.BCEWithLogitsLoss` and `nn.CrossEntropyLoss` **already include** the Sigmoid/Softmax internally, applied in a numerically stable way. So in practice, your model's `forward()` method usually outputs **raw logits** (no activation on the output layer), and you let the loss function handle the squashing internally. This is a very common point of confusion for beginners — remember it well.

---

## 3. Intuition — How to Think Before You Code (Classification Edition)

1. **How many classes am I predicting?**
   - 2 classes, mutually exclusive → binary → 1 output neuron.
   - 3+ classes, mutually exclusive → multiclass → N output neurons (one per class).
   - Multiple *non-exclusive* labels at once (e.g., a photo tagged both "cat" AND "outdoor") → that's **multi-label**, a different setup entirely (uses Sigmoid on every output neuron independently) — not covered in this lecture but good to know it exists.

2. **What shape/type does my target need to be?**
   - Binary with `BCEWithLogitsLoss` → target is `float`, shape `(N, 1)`, values strictly 0.0 or 1.0.
   - Multiclass with `CrossEntropyLoss` → target is `long` (integer), shape `(N,)`, values are class indices (0, 1, 2...) — **NOT** one-hot encoded. PyTorch's `CrossEntropyLoss` does the one-hot comparison internally.

3. **What goes in my output layer?**
   - No activation function on the output layer in the model itself — pass raw logits straight to `BCEWithLogitsLoss` / `CrossEntropyLoss`.
   - Only add Sigmoid/Softmax manually if you're doing pure inference and want to *see* actual probabilities (e.g., for display or thresholding) — not during training.

4. **How do I turn probabilities into a final class prediction?**
   - Binary: `prediction = 1 if sigmoid(logit) > 0.5 else 0`.
   - Multiclass: `prediction = argmax(softmax(logits))` — i.e., pick the class with the highest probability.

5. **How do I know if it's working?**
   - Track **accuracy** (and ideally precision/recall for imbalanced classes) alongside loss, every epoch — loss alone doesn't tell a human-readable story.

---

## 4. Terminologies Specific to Classification

| Term | Meaning |
|---|---|
| **Logit** | The raw, unbounded output of the last linear layer, before any Sigmoid/Softmax squashing. |
| **Sigmoid** | Squashes a single logit into a (0,1) probability. Used for binary output. |
| **Softmax** | Squashes a vector of logits into a probability distribution across classes (sums to 1). Used for multiclass output. |
| **Cross-Entropy Loss** | Measures the difference between the predicted probability distribution and the true class — heavily penalizes confident wrong predictions. |
| **`BCEWithLogitsLoss`** | Binary Cross-Entropy that internally applies Sigmoid in a numerically stable way — feed it raw logits, not probabilities. |
| **`CrossEntropyLoss`** | Multiclass Cross-Entropy that internally applies Softmax — feed it raw logits and integer class labels (not one-hot). |
| **One-Hot Encoding** | Representing a class as a binary vector (e.g., class 2 of 3 → `[0,1,0]`). Used for *labeling* multiclass data conceptually, but PyTorch's `CrossEntropyLoss` expects plain integer labels instead, not one-hot. |
| **Decision Boundary** | The learned surface in feature space that separates one predicted class from another. |
| **Threshold** | The cutoff probability (commonly 0.5) above which a binary prediction is classified as "1". Adjustable to trade off precision vs recall. |
| **Accuracy** | % of predictions that match the true label. Misleading on imbalanced datasets. |
| **Precision** | Of all samples predicted positive, what % were actually positive. |
| **Recall** | Of all samples that were actually positive, what % did we correctly catch. |
| **Confusion Matrix** | A table showing true vs predicted classes — the single best diagnostic tool for classification errors. |
| **Class Imbalance** | When one class has far more samples than another — accuracy becomes misleading, and precision/recall/F1 become essential. |
| **`argmax`** | Returns the index of the largest value in a tensor — used to convert softmax probabilities into a final predicted class. |

---

## 5. Activation Functions — Classification-Specific Guidance

(Builds on the general activation table from the regression lecture — here's the classification-specific angle.)

| Activation | Where It Goes | Why |
|---|---|---|
| **ReLU** | Hidden layers (same as regression) | Standard default for non-linearity between layers — task type doesn't change this. |
| **Sigmoid** | Output layer, **binary classification only** — but usually left out of the model and handled inside `BCEWithLogitsLoss` | Produces a single probability between 0 and 1. |
| **Softmax** | Output layer, **multiclass classification only** — but usually left out of the model and handled inside `CrossEntropyLoss` | Produces a probability distribution across N classes that competes and sums to 1. |
| **Tanh** | Occasionally in hidden layers, rarely for output in classification | Zero-centered, but not typically used for classification outputs. |

**Golden Rule:** In modern PyTorch code, you almost never manually add Sigmoid/Softmax to your model's `forward()` when training with `BCEWithLogitsLoss`/`CrossEntropyLoss` — the loss functions apply it for you, more numerically stably (avoiding overflow/underflow in `log()` computations). Add Sigmoid/Softmax manually **only** at inference time when you want human-readable probabilities.

---

## 6. Loss Functions for Classification — Detailed Use Cases

| Loss Function | Task | Input Expected | Notes |
|---|---|---|---|
| `nn.BCELoss` | Binary | Probabilities (0-1), you must apply Sigmoid yourself first | Riskier — can be numerically unstable near 0/1. |
| `nn.BCEWithLogitsLoss` | Binary | **Raw logits** (Sigmoid applied internally) | **Preferred** — numerically stable, standard choice. |
| `nn.CrossEntropyLoss` | Multiclass | **Raw logits** + integer class labels (Softmax applied internally) | **Preferred** — standard choice for multiclass. |
| `nn.NLLLoss` | Multiclass | Log-probabilities (you apply `LogSoftmax` yourself first) | Lower-level building block; `CrossEntropyLoss` = `LogSoftmax` + `NLLLoss` combined. |

---

## 7. Optimizers — Quick Recap

Same guidance as the regression lecture — **Adam** (`lr=0.001` to `0.01`) remains the default safe choice for classification ANNs too. The optimizer's job (adjusting weights using gradients) doesn't change based on task type — only the loss function and output layer do.

---

## 8. Example A — Binary Classification (Breast Cancer Dataset)

### 8.1 Full Code

```python
# ---------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------
import torch
from torch import nn
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------
# 2. Data Ingestion (built-in dataset, no file needed)
# ---------------------------------------------------------
data = load_breast_cancer()
X, y = data.data, data.target   # y is already 0 (malignant) / 1 (benign)

# ---------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)

# Binary targets: float, shape (N, 1) — required by BCEWithLogitsLoss
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# ---------------------------------------------------------
# 4. Model — note the SINGLE output neuron, NO final activation
# ---------------------------------------------------------
class BinaryClassifier(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)   # raw logit — NO Sigmoid here
        )

    def forward(self, x):
        return self.net(x)

model = BinaryClassifier(in_features=X_train.shape[1])

# ---------------------------------------------------------
# 5. Loss & Optimizer
# ---------------------------------------------------------
criteria = nn.BCEWithLogitsLoss()   # Sigmoid applied internally
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
epochs = 300

# ---------------------------------------------------------
# 6. Training Loop
# ---------------------------------------------------------
for epoch in range(epochs):
    model.train()
    logits = model(X_train_t)
    loss = criteria(logits, y_train_t)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.inference_mode():
        test_logits = model(X_test_t)
        test_loss = criteria(test_logits, y_test_t)

        # Convert logits -> probabilities -> class predictions
        probs = torch.sigmoid(test_logits)
        preds = (probs > 0.5).float()
        acc = (preds == y_test_t).float().mean().item()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {loss.item():.4f} "
              f"| Test Loss: {test_loss.item():.4f} | Test Accuracy: {acc:.4f}")

# ---------------------------------------------------------
# 7. Final Evaluation
# ---------------------------------------------------------
print("\nConfusion Matrix:")
print(confusion_matrix(y_test_t.numpy(), preds.numpy()))
print("\nClassification Report:")
print(classification_report(y_test_t.numpy(), preds.numpy()))
```

### 8.2 What's Different From Regression (Line-by-Line)

- **`y = data.target`** — already integer 0/1 labels; no manual encoding needed for this dataset.
- **`stratify=y`** in `train_test_split` — ensures both train and test sets keep the same class ratio (important for classification, irrelevant for regression).
- **`y_train_t.unsqueeze(1)` with `dtype=torch.float32`** — even though labels are 0/1 (conceptually integers), `BCEWithLogitsLoss` expects **float** targets, not long/int, because internally it treats them as target probabilities (0.0 or 1.0).
- **Output layer `nn.Linear(16, 1)` — no Sigmoid** — we output a raw logit and let `BCEWithLogitsLoss` apply Sigmoid internally, more stably than doing it manually.
- **`criteria = nn.BCEWithLogitsLoss()`** replaces `MSELoss()` — this is the single most important line that changes the "personality" of the network from regression to binary classification.
- **`probs = torch.sigmoid(test_logits)`** — only at evaluation time do we manually apply Sigmoid, purely to interpret the logits as human-readable probabilities.
- **`preds = (probs > 0.5).float()`** — thresholding converts probability into a hard 0/1 decision.
- **`acc = (preds == y_test_t).float().mean()`** — accuracy replaces R²/MAE as the headline metric.
- **Confusion Matrix & Classification Report** — give a fuller picture than accuracy alone: how many false positives vs false negatives, precision, recall, F1 — critical in domains like medical diagnosis where the *type* of error matters (missing a malignant tumor is worse than a false alarm).

---

## 9. Example B — Multiclass Classification (Iris Dataset)

### 9.1 Full Code

```python
# ---------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------
import torch
from torch import nn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------------------------------------------------
# 2. Data Ingestion
# ---------------------------------------------------------
data = load_iris()
X, y = data.data, data.target   # y is already 0, 1, 2 (three species)

# ---------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)

# Multiclass targets: LONG (integer) class indices, shape (N,) — NOT one-hot, NOT float
y_train_t = torch.tensor(y_train, dtype=torch.long)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# ---------------------------------------------------------
# 4. Model — note N output neurons (one per class), NO final activation
# ---------------------------------------------------------
num_classes = len(set(y))   # 3 for Iris

class MulticlassClassifier(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, num_classes)   # raw logits, one per class — NO Softmax here
        )

    def forward(self, x):
        return self.net(x)

model = MulticlassClassifier(in_features=X_train.shape[1], num_classes=num_classes)

# ---------------------------------------------------------
# 5. Loss & Optimizer
# ---------------------------------------------------------
criteria = nn.CrossEntropyLoss()   # Softmax + NLLLoss applied internally
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
epochs = 300

# ---------------------------------------------------------
# 6. Training Loop
# ---------------------------------------------------------
for epoch in range(epochs):
    model.train()
    logits = model(X_train_t)
    loss = criteria(logits, y_train_t)   # y_train_t: integer labels, NOT one-hot

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.inference_mode():
        test_logits = model(X_test_t)
        test_loss = criteria(test_logits, y_test_t)

        # Convert logits -> class predictions directly via argmax
        preds = torch.argmax(test_logits, dim=1)
        acc = (preds == y_test_t).float().mean().item()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {loss.item():.4f} "
              f"| Test Loss: {test_loss.item():.4f} | Test Accuracy: {acc:.4f}")

# ---------------------------------------------------------
# 7. Final Evaluation
# ---------------------------------------------------------
print("\nConfusion Matrix:")
print(confusion_matrix(y_test_t.numpy(), preds.numpy()))
print("\nClassification Report:")
print(classification_report(y_test_t.numpy(), preds.numpy()))
```

### 9.2 What's Different From Binary Classification (Line-by-Line)

- **`y_train_t = torch.tensor(y_train, dtype=torch.long)`** — multiclass labels must be **integer class indices** (`torch.long`), shape `(N,)` — no `.unsqueeze(1)`, no float, and critically **no one-hot encoding**. `CrossEntropyLoss` does that internally.
- **Output layer `nn.Linear(8, num_classes)`** — one logit per class (3 logits for Iris), instead of a single logit for binary.
- **`criteria = nn.CrossEntropyLoss()`** replaces `BCEWithLogitsLoss()` — this single line handles Softmax + the multiclass comparison internally.
- **`preds = torch.argmax(test_logits, dim=1)`** replaces the "threshold at 0.5" logic from binary classification — with 3+ competing classes, we simply pick whichever class has the highest logit/probability. No manual Softmax step is even needed before `argmax`, since Softmax doesn't change *which* value is largest — it only rescales them into probabilities.
- Everything else (training loop rhythm, optimizer, evaluation via confusion matrix) stays structurally identical to binary classification — proving the point that **only the output layer size, target format, and loss function change** between binary and multiclass.

---

## 10. Side-by-Side Comparison Table (All Three Task Types)

| Aspect | Regression | Binary Classification | Multiclass Classification |
|---|---|---|---|
| **Example dataset** | Concrete strength (MPa) | Breast Cancer (malignant/benign) | Iris (3 species) |
| **Output neurons** | 1 | 1 | N (= number of classes) |
| **Output activation (in model)** | None | None (Sigmoid is inside the loss) | None (Softmax is inside the loss) |
| **Loss function** | `MSELoss` | `BCEWithLogitsLoss` | `CrossEntropyLoss` |
| **Target dtype** | `float32` | `float32` (0.0/1.0) | `long` (0,1,2...) |
| **Target shape** | `(N, 1)` | `(N, 1)` | `(N,)` |
| **Final prediction rule** | Use raw output directly | `sigmoid(logit) > 0.5` | `argmax(logits)` |
| **Key metric** | MSE, MAE, R² | Accuracy, Precision, Recall, F1, Confusion Matrix | Same as binary, per-class |

---

## 11. Key Takeaways

- Classification and regression share the exact same PyTorch training loop rhythm — only the **output layer size**, **target format**, and **loss function** change.
- Always output **raw logits** from your model, and let `BCEWithLogitsLoss` / `CrossEntropyLoss` handle Sigmoid/Softmax internally — it's both simpler and numerically safer.
- Binary targets are **float**, shape `(N,1)`; multiclass targets are **long integers**, shape `(N,)` — mixing these up is the most common beginner bug in PyTorch classification code.
- `argmax` is how you go from "N competing probabilities" to "one final class decision" in multiclass problems.
- Accuracy alone can lie to you — always check a confusion matrix, especially on imbalanced datasets (e.g., rare disease detection).
