"""
Chapter 3: Hands-On Implementation - Building the Pipeline from Scratch
Code examples extracted from "Mastering NLP with PyTorch", in book order.
"""


# ============================================================================
# 3.1  Environment Setup and Imports
# ============================================================================
# One-time setup
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

import re
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

raw_text = "The movies were ABSOLUTELY wonderful!! I'd watch them 10 times, honestly."


# ============================================================================
# 3.2  Lowercasing and Text Cleaning
# ============================================================================
def clean_text(text):
    text = text.lower()                        # Step 1: lowercase
    text = re.sub(r"http\S+|www\S+", "", text)  # remove URLs
    text = re.sub(r"\d+", "", text)             # remove numbers
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )                                           # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()    # collapse whitespace
    return text

cleaned = clean_text(raw_text)
print(cleaned)
# -> "the movies were absolutely wonderful id watch them times honestly"


# ============================================================================
# 3.3  Tokenization
# ============================================================================
tokens = word_tokenize(cleaned)
print(tokens)
# -> ['the', 'movies', 'were', 'absolutely', 'wonderful',
#     'id', 'watch', 'them', 'times', 'honestly']


# ============================================================================
# 3.4  Stopword Removal
# ============================================================================
stop_words = set(stopwords.words('english'))

filtered_tokens = [t for t in tokens if t not in stop_words]
print(filtered_tokens)
# -> ['movies', 'absolutely', 'wonderful', 'id', 'watch', 'times', 'honestly']


# ============================================================================
# 3.5  Stemming and Lemmatization
# ============================================================================
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

stemmed = [stemmer.stem(t) for t in filtered_tokens]
lemmatized = [lemmatizer.lemmatize(t) for t in filtered_tokens]

print("Stemmed:    ", stemmed)
print("Lemmatized: ", lemmatized)
# Stemmed:     ['movi', 'absolut', 'wonder', 'id', 'watch', 'time', 'honestli']
# Lemmatized:  ['movie', 'absolutely', 'wonderful', 'id', 'watch', 'time', 'honestly']


# ============================================================================
# 3.6  Vectorization: Bag-of-Words and TF-IDF
# ============================================================================
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

corpus = [
    "the movie was wonderful",
    "the movie was boring and long",
    "wonderful acting and wonderful story",
]

# Bag-of-Words
bow_vectorizer = CountVectorizer()
bow_matrix = bow_vectorizer.fit_transform(corpus)
print(bow_vectorizer.get_feature_names_out())
print(bow_matrix.toarray())

# TF-IDF
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)
print(tfidf_vectorizer.get_feature_names_out())
print(tfidf_matrix.toarray().round(2))


# ============================================================================
# 3.7  Expanding Contractions Programmatically
# ============================================================================
contractions_map = {
    "don't": "do not", "didn't": "did not", "it's": "it is",
    "i'd": "i would", "can't": "cannot", "won't": "will not",
}

def expand_contractions(text):
    for contraction, expansion in contractions_map.items():
        text = text.replace(contraction, expansion)
    return text

print(expand_contractions("i don't think it's worth it"))
# -> "i do not think it is worth it"


# ============================================================================
# 3.8  Generating N-grams
# ============================================================================
from nltk.util import ngrams

tokens_demo = ["not", "very", "good"]

bigrams = list(ngrams(tokens_demo, 2))
trigrams = list(ngrams(tokens_demo, 3))

print("Bigrams: ", bigrams)
print("Trigrams:", trigrams)
# Bigrams:  [('not', 'very'), ('very', 'good')]
# Trigrams: [('not', 'very', 'good')]


# ============================================================================
# 3.9  Building a Vocabulary, Encoding, and Padding
# ============================================================================
corpus_tokens = [
    ["i", "loved", "the", "movie"],
    ["the", "movie", "was", "boring"],
    ["great", "acting", "and", "story"],
]

# Build vocabulary: word -> integer index
vocab = {"<PAD>": 0, "<UNK>": 1}
for sentence in corpus_tokens:
    for word in sentence:
        if word not in vocab:
            vocab[word] = len(vocab)

def encode(sentence, vocab, max_len=6):
    ids = [vocab.get(w, vocab["<UNK>"]) for w in sentence]
    ids = ids[:max_len]                               # truncate
    ids += [vocab["<PAD>"]] * (max_len - len(ids))     # pad
    return ids

for sentence in corpus_tokens:
    print(sentence, "->", encode(sentence, vocab))
# ['i', 'loved', 'the', 'movie'] -> [2, 3, 4, 5, 0, 0]


# ============================================================================
# 3.10  Measuring Similarity Between Vectors
# ============================================================================
from sklearn.metrics.pairwise import cosine_similarity

# Using the TF-IDF matrix built in Section 3.6
similarity_matrix = cosine_similarity(tfidf_matrix)
print(similarity_matrix.round(2))
# A 3x3 matrix: row i, column j = similarity between document i and document j


# ============================================================================
# 3.11  Integrating the Pipeline into a Single Function
# ============================================================================
def preprocess(text, use_lemmatizer=True):
    text = expand_contractions(text.lower())
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words]

    if use_lemmatizer:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
    else:
        tokens = [stemmer.stem(t) for t in tokens]
    return tokens

sample = "I can't believe the movie was SO good!! Watch it today."
print(preprocess(sample))
# -> ['believe', 'movie', 'good', 'watch', 'today']
