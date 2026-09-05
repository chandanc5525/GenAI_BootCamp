# PyTorch Workflow — Regression on Concrete Compressive Strength
### A Complete Lecture: Concept → Intuition → Code → Explanation
*(Based on: Pytorch_Workflow_1.ipynb, prepared by Chandan Chaudhari)*

---

## 1. Introduction

Every deep learning project — no matter how advanced — follows the same skeleton:

> **Data → Model → Loss → Optimizer → Training Loop → Evaluation**

This lecture walks through a real regression problem: predicting the **compressive strength of concrete (in MPa)** from its ingredients (cement, water, fly ash, age, etc.) using a **fully connected neural network (a Multi-Layer Perceptron)** built in PyTorch.

By the end of this document you will be able to:
- Understand *why* each line of PyTorch code exists, not just *what* it does.
- Build the intuition to design your own network architecture from scratch.
- Choose the right **activation function** and **optimizer** for a given problem.
- Explain forward pass, backward pass, and gradient descent to someone else confidently.

---

## 2. Concept — What Are We Actually Doing?

This is a **supervised regression problem**:

- **Input (X):** 8 numeric features — cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate, age.
- **Output (y):** A single continuous number — concrete compressive strength (MPa).
- **Goal:** Learn a function `f(X) ≈ y` that generalizes to unseen concrete mixtures.

A neural network is essentially a **universal function approximator**: it chains together simple linear transformations (`y = Wx + b`) with non-linear activation functions, so that when stacked in layers, it can approximate *any* complex relationship between inputs and outputs — provided it has enough capacity (neurons/layers) and is trained correctly.

Since the target is a continuous number (not a class label), we use:
- **Loss function:** Mean Squared Error (MSE) — penalizes large errors more heavily.
- **Output layer:** A single neuron with **no activation function** (linear output), because compressive strength can be any real value, not a probability or bounded class.

---

## 3. Intuition — How to *Think* Before You Code

Before writing a single line of PyTorch, a professional always asks these questions in order:

1. **What shape is my data?**
   `X_train.shape[1]` tells you how many input neurons you need. The output layer's neuron count tells you the *task type* (1 = regression, N = N-class classification, etc.)

2. **How deep/wide should my network be?**
   Start simple, then add capacity if the model underfits. A common, safe pattern is a **funnel architecture**: start wide (64) and progressively narrow (32 → 16 → 8 → 4 → 2 → 1). This forces the network to compress information into increasingly abstract, distilled representations layer by layer — similar to how a cone filters down to a single answer.

3. **What non-linearity do I need between layers?**
   Without an activation function between linear layers, stacking layers is mathematically pointless (multiple linear layers collapse into a single linear layer). ReLU is the default choice for hidden layers in most tabular/regression problems.

4. **What's my loss function?**
   Match it to the problem type: regression → MSE/MAE, classification → Cross-Entropy.

5. **How does the model learn?**
   Every training loop follows an unbreakable 5-step rhythm:
   ```
   forward pass → compute loss → zero_grad() → backward() → optimizer.step()
   ```
   Internalizing this rhythm is 80% of learning PyTorch.

6. **How do I know if it's working?**
   Track train loss AND test loss every epoch. If train loss keeps falling but test loss rises — that's overfitting.

---

## 4. Core Terminologies (Plain-English Glossary)

| Term | Meaning |
|---|---|
| **Tensor** | PyTorch's core data structure — a multi-dimensional array (like NumPy) that also tracks gradients. |
| **Layer (`nn.Linear`)** | Performs `output = input @ Weight.T + bias`. Each layer *learns* its own Weight matrix and bias vector. |
| **Forward Pass** | Feeding input data through the network layer-by-layer to produce a prediction. |
| **Loss Function** | A single number measuring how wrong the prediction is compared to the true value. |
| **Backward Pass (`loss.backward()`)** | PyTorch automatically computes the gradient (rate of change) of the loss with respect to *every* weight in the network, using calculus (chain rule) — this is called **backpropagation**. |
| **Gradient** | The direction and steepness of the loss function at the current weight values. Tells us "which way to nudge each weight to reduce error." |
| **`optimizer.zero_grad()`** | Clears old gradients before computing new ones (PyTorch accumulates gradients by default — forgetting this is the #1 beginner bug). |
| **`optimizer.step()`** | Actually updates every weight: `weight = weight - learning_rate * gradient`. |
| **Epoch** | One full pass of the entire training dataset through the model. |
| **Learning Rate (`lr`)** | How big a step the optimizer takes when updating weights. Too high → diverges/oscillates. Too low → painfully slow convergence. |
| **`model.train()` / `model.eval()`** | Switches layers like Dropout/BatchNorm between training and inference behavior. |
| **`torch.inference_mode()`** | Disables gradient tracking during evaluation — faster and uses less memory since we don't need gradients when just predicting. |
| **Overfitting** | Model memorizes training data but fails to generalize to test data. |
| **R² Score** | Proportion of variance in the target explained by the model (1.0 = perfect, 0 = no better than predicting the mean). |

---

## 5. Activation Functions — What, When, and Why

Activation functions inject **non-linearity** into the network. Without them, no matter how many layers you stack, the whole network behaves like a single linear equation.

| Activation | Formula (intuition) | Best Used In | Why / Watch-outs |
|---|---|---|---|
| **ReLU** (`nn.ReLU`) | `max(0, x)` | Hidden layers of most networks (CNNs, MLPs, tabular data) — **used in this notebook** | Fast, avoids vanishing gradients for positive inputs. Risk: "dying ReLU" — neurons stuck outputting 0 forever if weights push them negative. |
| **Leaky ReLU** | `x if x>0 else 0.01x` | Same as ReLU, when dying-neuron problem is observed | Fixes dying ReLU by allowing a small negative slope. |
| **Sigmoid** | `1 / (1+e^-x)` | Output layer of **binary classification** (outputs a 0–1 probability) | Suffers from vanishing gradients in deep hidden layers — avoid in hidden layers of deep nets. |
| **Tanh** | `(e^x - e^-x)/(e^x + e^-x)` | Hidden layers of RNNs, or when zero-centered output helps | Zero-centered (better than Sigmoid for hidden layers) but still saturates for large \|x\|. |
| **Softmax** | Normalizes a vector into probabilities summing to 1 | Output layer of **multi-class classification** | Never use in hidden layers — it's a probability-distribution tool, not a general non-linearity. |
| **GELU / SiLU (Swish)** | Smooth, probabilistic variants of ReLU | Transformers (BERT, GPT), modern deep architectures | Smoother gradients than ReLU; more compute cost. |
| **Linear / None** | `x` (identity) | **Output layer of regression** — used in this notebook's `output_layer` | Regression targets are unbounded real numbers — squashing them with Sigmoid/Tanh would cap predictions incorrectly. |

**Rule of thumb:**
- Hidden layers → ReLU (default), Leaky ReLU/GELU (if ReLU underperforms).
- Output layer → depends entirely on the task: **None/Linear** (regression), **Sigmoid** (binary classification), **Softmax** (multi-class classification).

---

## 6. Optimizers — What, When, and Why

The optimizer decides **how** weights are updated using the gradients computed by `loss.backward()`.

| Optimizer | Core Idea | Best Used When | Trade-offs |
|---|---|---|---|
| **SGD** (`torch.optim.SGD`) | Updates weights using the raw gradient each step | Simple problems, or when combined with momentum for CNNs | Can be slow to converge; sensitive to learning rate choice. |
| **SGD + Momentum** | Adds a "velocity" term so updates keep moving in a consistent direction, smoothing out noisy gradients | Image classification (ResNet-style training) | Needs tuning of both `lr` and `momentum`. |
| **RMSprop** | Adapts the learning rate per-parameter based on recent gradient magnitudes | RNNs, non-stationary problems | Can be less stable than Adam in practice. |
| **Adam** (`torch.optim.Adam`) — **used in this notebook** | Combines momentum + adaptive per-parameter learning rates (RMSprop-like) | Default choice for most problems — tabular regression, NLP, vision | Converges fast and needs minimal tuning; occasionally generalizes slightly worse than well-tuned SGD on very large vision models. |
| **AdamW** | Adam with properly decoupled weight decay (regularization) | Transformers, large modern architectures | Preferred over Adam when L2 regularization matters. |

**Rule of thumb:** Start with **Adam** at `lr=0.001` — it's the "safe default" for almost any new project, exactly as done in this notebook. Only switch to SGD+Momentum if you need extra generalization performance on large vision models and have time to tune.

---

## 7. The Complete Code

```python
# ---------------------------------------------------------
# 1. Import Necessary Libraries
# ---------------------------------------------------------
import torch
from torch import nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

print(torch.__version__)

# Device-agnostic code: use GPU if available, else fall back to CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
device

# ---------------------------------------------------------
# 2. Configuration
# ---------------------------------------------------------
filepath = r'/content/Concrete_Data.csv'
target_col = 'Concrete compressive strength(MPa, megapascals) '

# ---------------------------------------------------------
# 3. Data Ingestion
# ---------------------------------------------------------
df = pd.read_csv(filepath)
df.head()
df.columns

# ---------------------------------------------------------
# 4. Data Preprocessing
# ---------------------------------------------------------
df.drop_duplicates()

X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors (float32 is standard for NN weights)
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)

# Reshape targets to column vectors (N, 1) using unsqueeze(1)
y_train_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
y_test_t = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

# ---------------------------------------------------------
# 5. Model Definition
# ---------------------------------------------------------
class Model(nn.Module):
    def __init__(self):
        super().__init__()

        # Funnel architecture: 8 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
        self.input_layer = nn.Linear(in_features=X_train.shape[1], out_features=64)
        self.hidden_layer1 = nn.Linear(in_features=64, out_features=32)
        self.hidden_layer2 = nn.Linear(in_features=32, out_features=16)
        self.hidden_layer3 = nn.Linear(in_features=16, out_features=8)
        self.hidden_layer4 = nn.Linear(in_features=8, out_features=4)
        self.hidden_layer5 = nn.Linear(in_features=4, out_features=2)
        self.output_layer = nn.Linear(in_features=2, out_features=1)

        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.input_layer(x)
        out = self.relu(out)

        out = self.hidden_layer1(out)
        out = self.relu(out)

        out = self.hidden_layer2(out)
        out = self.relu(out)

        out = self.hidden_layer3(out)
        out = self.relu(out)

        out = self.hidden_layer4(out)
        out = self.relu(out)

        out = self.hidden_layer5(out)
        out = self.relu(out)

        out = self.output_layer(out)   # No activation — regression output
        return out

# ---------------------------------------------------------
# 6. Training Setup
# ---------------------------------------------------------
model = Model()
criteria = nn.MSELoss()
optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)
epochs = 10000

train_losses = []
test_losses = []
r2_scores = []

# ---------------------------------------------------------
# 7. Training Loop
# ---------------------------------------------------------
print("Starting 10,000 epoch training loop...")
for i in range(epochs):
    # --- TRAINING PHASE ---
    model.train()
    predictions = model(X_train_t)
    loss = criteria(predictions, y_train_t)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # --- VALIDATION PHASE ---
    model.eval()
    with torch.inference_mode():
        test_predictions = model(X_test_t)
        test_loss = criteria(test_predictions, y_test_t)

        score = 1 - (test_loss / y_test_t.var(unbiased=False))
        mae = torch.mean(torch.abs(test_predictions - y_test_t)).item()

    train_losses.append(loss.item())
    test_losses.append(test_loss.item())
    r2_scores.append(score.item())

    if (i + 1) % 100 == 0 or i == 0:
        print(f"Epoch [{i+1:05d}/{epochs}] | Train MSE: {loss.item():.4f} "
              f"| Test MSE: {test_loss.item():.4f} | R² Score: {score.item():.4f}")

print("\nTraining Complete!")

# ---------------------------------------------------------
# 8. Visualization
# ---------------------------------------------------------
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Train Loss', color='blue')
plt.plot(test_losses, label='Test Loss', color='red')
plt.plot(r2_scores, label='R² Score', color='green')
plt.title('Training and Test Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# ---------------------------------------------------------
# 9. Final Summary
# ---------------------------------------------------------
print("\n" + "="*30)
print(" TRAINING COMPLETE!")
print(f"Final Test MSE Loss: {test_loss.item():.4f}")
print(f"Average Error Margin: {mae:.2f} MPa")
print(f"R² Score: {score.item():.4f}")
print("="*30)
```

---

## 8. Line-by-Line Explanation (Professor Mode)

### Section 1 — Imports & Device Setup
We import `torch` and `nn` for building tensors and neural network layers. `sklearn` handles splitting and scaling data — PyTorch doesn't do preprocessing, that's the job of `scikit-learn`. `device = "cuda" if torch.cuda.is_available() else "cpu"` is the standard **device-agnostic** pattern: your code automatically uses a GPU if one exists, without you rewriting anything.

### Section 2 — Configuration
Storing the file path and target column name as variables at the top (instead of hardcoding them everywhere) is a professional habit — it makes the notebook reusable for a different dataset with one-line edits.

### Section 3 — Data Ingestion
`pd.read_csv()` loads the raw CSV into a DataFrame. `df.head()` and `df.columns` are sanity checks — **always inspect your data before touching it**.

### Section 4 — Data Preprocessing
- `train_test_split(test_size=0.3)` reserves 30% of data purely for evaluation — the model never sees this during training, so it's a fair test of generalization.
- `StandardScaler()` rescales every feature to mean 0, std 1. This matters immensely for neural networks: features on wildly different scales (e.g., "age in days" vs "cement in kg") cause unstable gradients and slow convergence.
- **Critical detail:** `scaler.fit_transform(X_train)` learns the scaling parameters *only* from training data, then `scaler.transform(X_test)` applies those same parameters to test data. Fitting the scaler on test data would leak information from the test set into training — a subtle but serious bug called **data leakage**.
- Converting to `torch.tensor(..., dtype=torch.float32)` is required because PyTorch's neural network layers expect 32-bit floats, not pandas' default 64-bit floats or NumPy arrays.
- `.unsqueeze(1)` reshapes `y` from a flat 1D array of shape `(N,)` into a column vector of shape `(N, 1)` — PyTorch's loss functions expect predictions and targets to have matching shapes, and the model's output naturally comes out as `(N, 1)`.

### Section 5 — Model Definition
Every PyTorch model subclasses `nn.Module` and implements two methods:
- **`__init__`**: declares all layers as attributes. Each `nn.Linear(in, out)` layer owns its own trainable weight matrix and bias vector, initialized randomly.
- **`forward`**: defines exactly how data flows through those layers when the model is called, e.g. `model(x)`. Note the pattern: `linear → relu → linear → relu → ... → linear (no relu on output)`. The final layer has **no activation** because we want a raw, unbounded number (MPa strength), not a bounded/probabilistic value.

The architecture "funnels" from 64 neurons down to 1, progressively compressing 8 raw features into a single distilled prediction — a common, intuitive design pattern for tabular regression.

### Section 6 — Training Setup
- `criteria = nn.MSELoss()` — since this is regression, we penalize squared differences between prediction and truth.
- `optimizer = torch.optim.Adam(...)` — Adam adaptively tunes the learning rate per-parameter, making it a robust default choice with minimal tuning.
- `epochs = 10000` — the model will see the entire training set 10,000 times. This is a lot, but since the dataset is small and there's no Dropout/regularization, this specific setup risks overfitting; watching train vs. test loss divergence during training is important.

### Section 7 — Training Loop (The Heart of Deep Learning)
Every iteration performs the same 5 steps, which you should memorize as a rhythm:

1. **`model.train()`** — puts the model in training mode.
2. **`predictions = model(X_train_t)`** — the **forward pass**: data flows through every layer to produce a prediction.
3. **`loss = criteria(predictions, y_train_t)`** — measures how wrong the prediction is.
4. **`optimizer.zero_grad()` → `loss.backward()` → `optimizer.step()`** — the **backward pass**: gradients are computed via backpropagation (`.backward()`), then the optimizer nudges every weight in the direction that reduces loss (`.step()`). `zero_grad()` must come first, or gradients from the previous iteration would accumulate on top of new ones — a classic bug.

Then, still inside the same loop:

5. **Validation** — `model.eval()` switches off training-specific behaviors (irrelevant here since there's no Dropout/BatchNorm, but it's best practice to always include it). `torch.inference_mode()` disables gradient tracking during evaluation, since we don't need gradients when we're only checking performance — this saves memory and computation.
   - **R² score** is computed manually as `1 - (test_loss / variance of y_test)` — this is the textbook formula for the coefficient of determination when test_loss is MSE.
   - **MAE** (mean absolute error) gives an intuitive, human-readable metric: "on average, predictions are off by X MPa."

The `if (i+1) % 100 == 0` block simply avoids flooding the console with 10,000 print statements — printing every 100th epoch is enough to observe the training trend.

### Section 8 — Visualization
Plotting train loss, test loss, and R² score together over epochs lets you visually diagnose:
- **Both losses falling together** → healthy learning.
- **Train loss falling, test loss rising** → overfitting; consider Dropout, early stopping, or a smaller network.
- **Both losses stuck high** → underfitting; consider a bigger network, more epochs, or a different learning rate.

### Section 9 — Final Summary
A clean, human-readable printout of the final numbers: MSE loss, MAE (in real-world units — MPa), and R². The notebook's actual final run achieved an **R² of ~0.80**, meaning the model explains about 80% of the variance in concrete strength — a solid result for a first pass on tabular data.

---

## 9. Key Takeaways

- The PyTorch workflow is always: **Data → Preprocess → Model → Loss → Optimizer → Loop → Evaluate**.
- Scale your features; don't leak test-set information into your scaler.
- Match your **output layer's activation** (or lack of one) to your task type.
- ReLU + Adam is the safest starting combination for almost any new tabular deep learning project.
- Always track train vs. test metrics together — a model that only looks good on training data is not a good model.
