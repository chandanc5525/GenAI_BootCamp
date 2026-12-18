"""
Chapter 6: PyTorch Deep Learning for Text - ANN, RNN, LSTM, and GRU
Code examples extracted from "Mastering NLP with PyTorch", in book order.
"""


# ============================================================================
# 6.2  A Plain Neural Network (ANN) for Text Classification
# ============================================================================
# Import Required Libraries
import torch
import torch.nn as nn
import torch.optim as optim

# Set Device And Seed
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)

# Define The ANN Model
class TextANN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super(TextANN, self).__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode='mean')
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, text, offsets):
        embedded = self.embedding(text, offsets)
        out = self.relu(self.fc1(embedded))
        out = self.fc2(out)
        return out

# Create Model, Loss Function, And Optimizer
model = TextANN(vocab_size=500, embed_dim=32, hidden_dim=16, num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train The Model For A Few Epochs
for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    predictions = model(text_batch, offsets_batch)
    loss = criterion(predictions, labels_batch)
    loss.backward()
    optimizer.step()
    acc = (predictions.argmax(1) == labels_batch).float().mean().item() * 100
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Acc: {acc:.2f}%')


# ============================================================================
# 6.4  Building a Simple RNN for Text Classification
# ============================================================================
# Define The RNN Model
class TextRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super(TextRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        output, hidden = self.rnn(embedded)
        out = self.fc(hidden.squeeze(0))
        return out

# Create Model, Loss Function, And Optimizer
model = TextRNN(vocab_size=500, embed_dim=32, hidden_dim=16, num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train The Model For A Few Epochs
for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    predictions = model(padded_sequences)
    loss = criterion(predictions, labels_batch)
    loss.backward()
    optimizer.step()
    acc = (predictions.argmax(1) == labels_batch).float().mean().item() * 100
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Acc: {acc:.2f}%')


# ============================================================================
# 6.5  The Vanishing-Gradient Problem and LSTM
# ============================================================================
# Define The LSTM Model
class TextLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super(TextLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        output, (hidden, cell) = self.lstm(embedded)
        out = self.fc(hidden.squeeze(0))
        return out

# Create Model, Loss Function, And Optimizer
model = TextLSTM(vocab_size=500, embed_dim=32, hidden_dim=16, num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train The Model For A Few Epochs
for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    predictions = model(padded_sequences)
    loss = criterion(predictions, labels_batch)
    loss.backward()
    optimizer.step()
    acc = (predictions.argmax(1) == labels_batch).float().mean().item() * 100
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Acc: {acc:.2f}%')


# ============================================================================
# 6.6  GRU: A Simpler, Faster Alternative to LSTM
# ============================================================================
# Define The GRU Model
class TextGRU(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super(TextGRU, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        output, hidden = self.gru(embedded)
        out = self.fc(hidden.squeeze(0))
        return out

# Create Model, Loss Function, And Optimizer
model = TextGRU(vocab_size=500, embed_dim=32, hidden_dim=16, num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train The Model For A Few Epochs
for epoch in range(1, 6):
    model.train()
    optimizer.zero_grad()
    predictions = model(padded_sequences)
    loss = criterion(predictions, labels_batch)
    loss.backward()
    optimizer.step()
    acc = (predictions.argmax(1) == labels_batch).float().mean().item() * 100
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Acc: {acc:.2f}%')


# ============================================================================
# 6.7  Plugging In Pretrained Word Embeddings (GloVe)
# ============================================================================
# Load A Pretrained GloVe Embedding Matrix
import numpy as np

# glove_vectors Is A (vocab_size, embed_dim) Matrix Built From A GloVe File
embedding_matrix = torch.tensor(glove_vectors, dtype=torch.float32)

# Reuse The Same LSTM, But Initialize Its Embedding Layer From GloVe
class TextLSTMPretrained(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim, num_classes, freeze=False):
        super(TextLSTMPretrained, self).__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=freeze, padding_idx=0)
        self.lstm = nn.LSTM(embedding_matrix.shape[1], hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        output, (hidden, cell) = self.lstm(embedded)
        out = self.fc(hidden.squeeze(0))
        return out

# Create Model With Pretrained Embeddings, Loss Function, And Optimizer
model = TextLSTMPretrained(embedding_matrix, hidden_dim=16, num_classes=2, freeze=False).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# ============================================================================
# 6.8  Automation: Fine-Tuning a Pretrained Transformer Instead
# ============================================================================
# Import Required Libraries
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Set Device And Seed
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)

# Load A Pretrained Tokenizer And Classification Model
tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
model = AutoModelForSequenceClassification.from_pretrained(
    'distilbert-base-uncased', num_labels=2
).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

# Tokenize A Small Batch Of Text
batch = tokenizer(
    ['this movie was great', 'the plot made no sense'],
    padding=True, truncation=True, return_tensors='pt'
).to(device)
labels = torch.tensor([1, 0]).to(device)

# Fine-Tune For A Few Steps
for epoch in range(1, 4):
    model.train()
    optimizer.zero_grad()
    outputs = model(**batch, labels=labels)
    loss = outputs.loss
    loss.backward()
    optimizer.step()
    acc = (outputs.logits.argmax(1) == labels).float().mean().item() * 100
    print(f'Epoch: {epoch} | Loss: {loss.item():.5f} | Acc: {acc:.2f}%')
