from gensim.models import Word2Vec
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def train_word2vec(transactions, vector_size=100, window=7, min_count=2, epochs=50):
    """
    Trains a Word2Vec model on grocery transactions.

    Improvements over baseline:
      - vector_size 50 -> 100 : richer item embeddings
      - window 5 -> 7         : captures wider co-occurrence context
      - sg=1                  : Skip-gram (better for rare/sparse items)
      - negative=10           : negative sampling (faster, better quality)
      - epochs 20 -> 50       : more training passes for convergence
    """
    print("\n[*] Training Word2Vec model (Skip-gram, 100-dim, 50 epochs)...")
    model = Word2Vec(
        sentences=transactions,
        vector_size=100,
        window=7,
        min_count=2,
        sg=1,           # Skip-gram
        hs=0,
        negative=10,    # negative sampling
        workers=4,
        epochs=50
    )
    print("    - Word2Vec training complete.")
    return model


def recommend_by_embedding(model, item, top_n=5):
    if item not in model.wv:
        return []
    similar_items = model.wv.most_similar(item, topn=top_n)
    return similar_items