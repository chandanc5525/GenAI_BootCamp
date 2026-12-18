"""
Chapter 5: Architecture for ANN - Building PyTorch Models from Scratch
Code examples extracted from "Mastering NLP with PyTorch", in book order.
"""


# ============================================================================
# 5.1  Linear Regression from Scratch: A Single Neuron
# ============================================================================
# Import Required Libraries
import torch
import torch.nn as nn

# Set Device And Seed
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)

# Create A Simple Straight-Line Dataset: y = weight * x + bias
weight, bias = 0.7, 0.3
x = torch.arange(0, 1, 0.02).unsqueeze(dim=1)
y = weight * x + bias

# Split Into Training And Test Sets
split = int(0.8 * len(x))
X_train, X_test = x[:split], x[split:]
y_train, y_test = y[:split], y[split:]

# Define The Model: A Single Neuron Built From Scratch
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super(LinearRegressionModel, self).__init__()
        self.weight = nn.Parameter(torch.randn(1, requires_grad=True))
        self.bias = nn.Parameter(torch.randn(1, requires_grad=True))

    def forward(self, x):
        return self.weight * x + self.bias

# Create Model, Loss Function, And Optimizer
model = LinearRegressionModel().to(device)
criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Train The Model For A Few Epochs
for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)
    loss.backward()
    optimizer.step()
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Weight: {model.weight.item():.3f} | Bias: {model.bias.item():.3f}')


# ============================================================================
# 5.2  A Cleaner Version Using nn.Linear
# ============================================================================
# Define The Model Using nn.Linear Instead Of Manual Parameters
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super(LinearRegressionModel, self).__init__()
        self.linear_layer = nn.Linear(in_features=1, out_features=1)

    def forward(self, x):
        return self.linear_layer(x)

# Create Model, Loss Function, And Optimizer
model = LinearRegressionModel().to(device)
criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Train And Evaluate The Model For A Few Epochs
for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.inference_mode():
        test_pred = model(X_test)
        test_loss = criterion(test_pred, y_test)

    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Test Loss: {test_loss.item():.5f}')


# ============================================================================
# 5.3  Binary Classification on Circular Data: Why Plain Linear Layers Fail
# ============================================================================
# Import Required Libraries
import torch
import torch.nn as nn
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

# Set Device And Seed
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)

# Create A Circular, Non-Linearly-Separable Dataset
X, y = make_circles(n_samples=1000, noise=0.03, random_state=42)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define An ANN With A ReLU Activation Between Layers
class AnnModel(nn.Module):
    def __init__(self):
        super(AnnModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=2, out_features=32),
            nn.ReLU(),
            nn.Linear(in_features=32, out_features=16),
            nn.ReLU(),
            nn.Linear(in_features=16, out_features=1),
        )

    def forward(self, x):
        return self.layers(x)

# Create Model, Loss Function, And Optimizer
model = AnnModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Train The Model For A Few Epochs
for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    y_logits = model(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))
    loss = criterion(y_logits, y_train)
    acc = (y_pred == y_train).float().mean().item() * 100
    loss.backward()
    optimizer.step()
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Acc: {acc:.2f}%')


# ============================================================================
# 5.4  A Deeper Network for the Moons Dataset
# ============================================================================
# Import Required Libraries
from sklearn.datasets import make_moons

# Create A Two-Moon Dataset
X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define A Deeper ANN With ReLU Activations Between Every Layer
class ANNModel(nn.Module):
    def __init__(self):
        super(ANNModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=2, out_features=64),
            nn.ReLU(),
            nn.Linear(in_features=64, out_features=32),
            nn.ReLU(),
            nn.Linear(in_features=32, out_features=16),
            nn.ReLU(),
            nn.Linear(in_features=16, out_features=1),
        )

    def forward(self, x):
        return self.layers(x)

# Inspect The Model's Layers And Parameter Count
model = ANNModel().to(device)
from torchinfo import summary
summary(model, input_size=(32, 2))

# Create Loss Function And Optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Train The Model For A Few Epochs
for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    y_logits = model(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))
    loss = criterion(y_logits, y_train)
    acc = (y_pred == y_train).float().mean().item() * 100
    loss.backward()
    optimizer.step()
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Acc: {acc:.2f}%')


# ============================================================================
# 5.5  Tracking Training and Test Performance Over Time
# ============================================================================
# Import Required Libraries
from sklearn.datasets import make_gaussian_quantiles

# Create A Two-Class Gaussian-Quantile Dataset
X, y = make_gaussian_quantiles(n_samples=1000, n_features=2, n_classes=2, random_state=42)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Reuse The Same Deep ANN Architecture From Section 5.4
model = ANNModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Train While Tracking Both Training And Test Performance
train_loss_history, test_loss_history = [], []

for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    y_logits = model(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))
    loss = criterion(y_logits, y_train)
    acc = (y_pred == y_train).float().mean().item() * 100
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.inference_mode():
        test_logits = model(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))
        test_loss = criterion(test_logits, y_test)
        test_acc = (test_pred == y_test).float().mean().item() * 100

    train_loss_history.append(loss.item())
    test_loss_history.append(test_loss.item())
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Acc: {acc:.2f}% | '
          f'Test Loss: {test_loss.item():.5f} | Test Acc: {test_acc:.2f}%')


# ============================================================================
# 5.6  Multi-Class Classification with Softmax and Cross-Entropy
# ============================================================================
# Import Required Libraries
from sklearn.datasets import make_blobs

# Create A Four-Class Dataset
X, y = make_blobs(n_samples=1000, centers=4, n_features=2, random_state=42)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define A Multi-Class ANN (One Output Unit Per Class)
class MultiClassModel(nn.Module):
    def __init__(self):
        super(MultiClassModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=2, out_features=64),
            nn.ReLU(),
            nn.Linear(in_features=64, out_features=32),
            nn.ReLU(),
            nn.Linear(in_features=32, out_features=4),
        )

    def forward(self, x):
        return self.layers(x)

# Create Model, Loss Function, And Optimizer
model = MultiClassModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Train The Model For A Few Epochs
for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    y_logits = model(X_train)
    y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1)
    loss = criterion(y_logits, y_train)
    acc = (y_pred == y_train).float().mean().item() * 100
    loss.backward()
    optimizer.step()
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Acc: {acc:.2f}%')
