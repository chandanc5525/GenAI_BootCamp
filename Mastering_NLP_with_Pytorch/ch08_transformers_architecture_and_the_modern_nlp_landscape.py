"""
Chapter 8: Transformers - Architecture and the Modern NLP Landscape
Code examples extracted from "Mastering NLP with PyTorch", in book order.
"""


# ============================================================================
# 8.3  The Transformer Architecture
# ============================================================================
# Import Required Libraries
import torch
import torch.nn as nn
import torch.nn.functional as F

# Set Device And Seed
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)

# A Minimal Scaled Dot-Product Self-Attention Function
def self_attention(query, key, value):
    scores = torch.matmul(query, key.transpose(-2, -1))
    scores = scores / (query.shape[-1] ** 0.5)
    weights = F.softmax(scores, dim=-1)
    output = torch.matmul(weights, value)
    return output, weights

# Try It On A Tiny Made-Up Sentence (4 Tokens, 8-Dim Embeddings)
x = torch.randn(1, 4, 8).to(device)
output, weights = self_attention(x, x, x)
print(f'Output Shape: {output.shape} | Attention Weights Shape: {weights.shape}')
# Output Shape: torch.Size([1, 4, 8]) | Attention Weights Shape: torch.Size([1, 4, 4])

# The Same Idea Using PyTorch's Built-In Multi-Head Attention Layer
attention_layer = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True).to(device)
output, attn_weights = attention_layer(x, x, x)
print(f'Output Shape: {output.shape} | Attention Weights Shape: {attn_weights.shape}')
# Output Shape: torch.Size([1, 4, 8]) | Attention Weights Shape: torch.Size([1, 4, 4])
