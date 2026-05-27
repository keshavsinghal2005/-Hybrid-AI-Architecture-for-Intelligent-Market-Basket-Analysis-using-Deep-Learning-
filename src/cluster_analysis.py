# src/cluster_analysis.py
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

def train_basket_clusterer(transactions, n_clusters=5):
    """
    Trains a K-Means model to group shopping baskets into 'Shopper Profiles'.
    Returns the trained KMeans model and its feature vectorizer.
    """
    print("\n[*] Training Basket Clusterer (K-Means)...")
    
    # We turn the baskets into text strings so Tfidf can process them properly
    basket_texts = [" ".join(basket) for basket in transactions]
    
    # Use a custom regex to keep space-separated item names intact
    vectorizer = TfidfVectorizer(token_pattern=r"[^\s]+")
    X_enc = vectorizer.fit_transform(basket_texts)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    kmeans.fit(X_enc)
    
    print(f"    - Generated {n_clusters} shopper profile clusters.")
    return kmeans, vectorizer


def get_basket_cluster(basket, kmeans, vectorizer):
    """
    Predicts the cluster ID (from 0 to n_clusters-1) for a given basket.
    Returns -1 if basket is empty.
    """
    if not basket:
        return -1
        
    basket_text = " ".join(basket)
    X_enc = vectorizer.transform([basket_text])
    cluster_id = kmeans.predict(X_enc)[0]
    
    return cluster_id
