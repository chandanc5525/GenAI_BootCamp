"""
Chapter 4: Automation Using Pretrained Models
Code examples extracted from "Mastering NLP with PyTorch", in book order.
"""


# ============================================================================
# 4.1  spaCy: A Complete Pipeline in Minimal Code
# ============================================================================
import spacy

nlp = spacy.load("en_core_web_sm")      # pretrained pipeline
doc = nlp(raw_text)

clean_lemmas = [
    token.lemma_.lower()
    for token in doc
    if not token.is_stop and not token.is_punct and not token.is_space
]
print(clean_lemmas)
# -> ['movie', 'absolutely', 'wonderful', 'watch', 'time', 'honestly']


# ============================================================================
# 4.2  Hugging Face Tokenizers: Subword Tokenization
# ============================================================================
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

encoded = tokenizer(raw_text, return_tensors="pt")
print(tokenizer.tokenize(raw_text))
print(encoded["input_ids"])


# ============================================================================
# 4.3  Batch Tokenization, Padding, and Attention Masks
# ============================================================================
batch = [
    "Great movie!",
    "I would not recommend this film to anyone I know.",
]

encoded_batch = tokenizer(
    batch,
    padding=True,        # pad shorter sentences to match the longest
    truncation=True,     # cut sentences longer than max_length
    max_length=16,
    return_tensors="pt",
)

print(encoded_batch["input_ids"])
print(encoded_batch["attention_mask"])
# attention_mask has 1s for real tokens, 0s for padding positions


# ============================================================================
# 4.4  Sentence Embeddings in Two Lines of Code
# ============================================================================
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
vector = model.encode("The movies were absolutely wonderful!")

print(vector.shape)   # -> (384,)  a single dense semantic vector


# ============================================================================
# 4.5  An End-to-End Example: Preprocessing and Prediction in One Call
# ============================================================================
from transformers import pipeline

classifier = pipeline("sentiment-analysis")

results = classifier([
    "The movies were absolutely wonderful!",
    "This was a complete waste of time.",
])

for r in results:
    print(r)
# {'label': 'POSITIVE', 'score': 0.999...}
# {'label': 'NEGATIVE', 'score': 0.998...}
