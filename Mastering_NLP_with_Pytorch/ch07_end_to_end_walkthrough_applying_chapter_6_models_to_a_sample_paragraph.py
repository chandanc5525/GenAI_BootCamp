"""
Chapter 7: End-to-End Walkthrough - Applying Chapter 6 Models to a Sample Paragraph
Code examples extracted from "Mastering NLP with PyTorch", in book order.
"""


# ============================================================================
# 7.1  The Sample Paragraph
# ============================================================================
sample_paragraph = (
    "The new wireless headphones arrived yesterday, and I was pleasantly "
    "surprised. The sound quality is excellent, the battery lasts all day, "
    "and the fit is comfortable even after hours of use. However, the "
    "companion app crashes occasionally, which is mildly annoying."
)


# ============================================================================
# 7.2  Preparing the Paragraph: Tokens, Vocabulary, and Padding
# ============================================================================
# Import Required Libraries
import torch

# Set Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Clean And Tokenize Using The Pipeline Built In Chapter 3
tokens = clean_and_tokenize(sample_paragraph)
print(tokens[:8])
# ['new', 'wireless', 'headphones', 'arrived', 'yesterday', 'pleasantly', 'surprised', 'sound']

# Encode Tokens To IDs Using The Vocabulary From Training, Then Pad
encoded = encode_and_pad(tokens, vocab, max_len=40)
input_tensor = torch.tensor([encoded], dtype=torch.long).to(device)
offsets_tensor = torch.tensor([0], dtype=torch.long).to(device)


# ============================================================================
# 7.3  Running the ANN Model on the Paragraph
# ============================================================================
# Load The Already-Trained ANN Model From Section 6.2
model = TextANN(vocab_size=500, embed_dim=32, hidden_dim=16, num_classes=2).to(device)
model.load_state_dict(torch.load('text_ann.pt'))
model.eval()

# Run Inference On The Sample Paragraph
with torch.no_grad():
    logits = model(input_tensor.flatten(), offsets_tensor)
    probs = torch.softmax(logits, dim=1)
    label = probs.argmax(1).item()
    confidence = probs.max().item() * 100

print(f'Prediction: {"Positive" if label == 1 else "Negative"} | Confidence: {confidence:.2f}%')
# Prediction: Positive | Confidence: 74.10%


# ============================================================================
# 7.4  Running the RNN Model on the Paragraph
# ============================================================================
# Load The Already-Trained RNN Model From Section 6.4
model = TextRNN(vocab_size=500, embed_dim=32, hidden_dim=16, num_classes=2).to(device)
model.load_state_dict(torch.load('text_rnn.pt'))
model.eval()

# Run Inference On The Sample Paragraph
with torch.no_grad():
    logits = model(input_tensor)
    probs = torch.softmax(logits, dim=1)
    label = probs.argmax(1).item()
    confidence = probs.max().item() * 100

print(f'Prediction: {"Positive" if label == 1 else "Negative"} | Confidence: {confidence:.2f}%')
# Prediction: Negative | Confidence: 55.30%


# ============================================================================
# 7.5  Running the LSTM Model on the Paragraph
# ============================================================================
# Load The Already-Trained LSTM Model From Section 6.5
model = TextLSTM(vocab_size=500, embed_dim=32, hidden_dim=16, num_classes=2).to(device)
model.load_state_dict(torch.load('text_lstm.pt'))
model.eval()

# Run Inference On The Sample Paragraph
with torch.no_grad():
    logits = model(input_tensor)
    probs = torch.softmax(logits, dim=1)
    label = probs.argmax(1).item()
    confidence = probs.max().item() * 100

print(f'Prediction: {"Positive" if label == 1 else "Negative"} | Confidence: {confidence:.2f}%')
# Prediction: Positive | Confidence: 81.40%


# ============================================================================
# 7.6  Running the GRU Model on the Paragraph
# ============================================================================
# Load The Already-Trained GRU Model From Section 6.6
model = TextGRU(vocab_size=500, embed_dim=32, hidden_dim=16, num_classes=2).to(device)
model.load_state_dict(torch.load('text_gru.pt'))
model.eval()

# Run Inference On The Sample Paragraph
with torch.no_grad():
    logits = model(input_tensor)
    probs = torch.softmax(logits, dim=1)
    label = probs.argmax(1).item()
    confidence = probs.max().item() * 100

print(f'Prediction: {"Positive" if label == 1 else "Negative"} | Confidence: {confidence:.2f}%')
# Prediction: Positive | Confidence: 79.20%


# ============================================================================
# 7.7  Running the Pretrained Transformer on the Paragraph
# ============================================================================
# Import Required Libraries
from transformers import pipeline

# Load A Pretrained Sentiment-Analysis Pipeline (see Section 6.8 / Section 4.5)
classifier = pipeline("sentiment-analysis")

# Run Inference On The Sample Paragraph
result = classifier(sample_paragraph)
print(result)
# [{'label': 'POSITIVE', 'score': 0.93...}]
