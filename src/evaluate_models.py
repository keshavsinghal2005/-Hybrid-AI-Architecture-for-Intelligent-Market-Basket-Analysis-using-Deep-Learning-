# src/evaluate_models.py
import numpy as np
import pandas as pd
from prepare_data import prepare_advanced_data
from fp_growth_analysis import run_fp_growth
from predictive_analysis import prepare_data_for_prediction, train_predictive_model, predict_next_item
from embedding_model import train_word2vec
from hybrid_model import hybrid_recommend
from utils import recommend_from_rules
from cluster_analysis import train_basket_clusterer
from meta_learner import train_meta_learner

def calculate_metrics(recommendations, target_item, k=5):
    """Calculates Hit Rate and Precision@K for a single prediction."""
    recs = recommendations[:k]
    hit = 1 if target_item in recs else 0
    precision = 1 / k if hit else 0
    return hit, precision

def evaluate_association(rules, test_transactions, k=5):
    hits, precisions, count = 0, 0, 0
    for basket in test_transactions:
        for i in range(1, len(basket)):
            current_items = basket[:i]
            target_item = basket[i]

            recs = recommend_from_rules(rules, current_items, top_n=k)

            hit, precision = calculate_metrics(recs, target_item, k)
            hits += hit
            precisions += precision
            count += 1

    return hits / count if count else 0, precisions / count if count else 0

def evaluate_predictive(model, te, le, test_transactions, k=5):
    hits, precisions, count = 0, 0, 0
    for basket in test_transactions:
        for i in range(1, len(basket)):
            current_items = basket[:i]
            target_item = basket[i]
            
            try:
                recs_df = predict_next_item(model, current_items, te, le, top_n=k)
                recs = recs_df['Item'].tolist() if not recs_df.empty else []
            except ValueError:
                recs = []
            
            hit, precision = calculate_metrics(recs, target_item, k)
            hits += hit
            precisions += precision
            count += 1
            
    return hits / count if count else 0, precisions / count if count else 0

def evaluate_hybrid(rules, w2v_model, pred_model, te, le,
                    test_meta, meta_model=None, kmeans=None, cluster_vec=None,
                    item_popularity=None, user_history=None,
                    alpha=0.15, beta=0.65, gamma=0.20, k=5):
    """Evaluates the 7-Feature Meta-Learner hybrid model."""
    hits, precisions, count = 0, 0, 0
    for trip in test_meta:
        basket = trip['itemDescription']
        member_id = trip['Member_number']
        
        for i in range(1, len(basket)):
            current_items = basket[:i]
            target_item = basket[i]

            recs_tuples = hybrid_recommend(
                rules, w2v_model, pred_model, te, le,
                current_items,
                meta_model=meta_model, kmeans=kmeans, cluster_vec=cluster_vec,
                item_popularity=item_popularity, user_history=user_history, member_id=member_id,
                alpha=alpha, beta=beta, gamma=gamma,
                top_n=k
            )
            recs = [item for item, score in recs_tuples]

            hit, precision = calculate_metrics(recs, target_item, k)
            hits += hit
            precisions += precision
            count += 1

    return hits / count if count else 0, precisions / count if count else 0

def main():
    print("===== Evaluating Recommendation Models =====")
    
    # Use advanced dataset with Member_number context
    train_trans, test_trans, train_meta, test_meta, item_popularity, user_history = prepare_advanced_data(test_size=0.2)
    
    # 1. Train base models
    print("\n Training Models (this can take a moment)...")
    _, fp_rules, _ = run_fp_growth(train_trans)
    w2v_model = train_word2vec(train_trans)
    
    X, y, te, le = prepare_data_for_prediction(train_trans)
    pred_model = train_predictive_model(X, y)
    
    # 2. Train New Advanced Meta-Learner Stack
    kmeans, cluster_vec = train_basket_clusterer(train_trans, n_clusters=5)
    meta_model = train_meta_learner(train_meta, fp_rules, w2v_model, pred_model, te, le, 
                                    kmeans, cluster_vec, item_popularity, user_history, n_samples=100)
    
    # Opt: Subsample test transactions to 100 for evaluation speed
    import random
    sample_size = min(50, len(test_meta))  # Reduced test sample for speed
    test_meta_sample = random.sample(test_meta, sample_size)
    test_trans_sample = [trip['itemDescription'] for trip in test_meta_sample]
    
    print(f"\n Evaluating Models on Test Set (Sampled {sample_size} transactions)...")
    
    fp_hit, fp_prec = evaluate_association(fp_rules, test_trans_sample)
    print(f"FP-Growth -> Hit Rate (Top-5): {fp_hit:.4f}, Precision@5: {fp_prec:.4f}")
    
    pred_hit, pred_prec = evaluate_predictive(pred_model, te, le, test_trans_sample)
    print(f"Predictive (LogReg) -> Hit Rate (Top-5): {pred_hit:.4f}, Precision@5: {pred_prec:.4f}")

    hyb_hit, hyb_prec = evaluate_hybrid(fp_rules, w2v_model, pred_model, te, le, test_meta_sample,
                                        meta_model=meta_model, kmeans=kmeans, cluster_vec=cluster_vec,
                                        item_popularity=item_popularity, user_history=user_history)
    print(f"Hybrid (Advanced Meta-Learner Stack) -> Hit Rate (Top-5): {hyb_hit:.4f}, Precision@5: {hyb_prec:.4f}")

if __name__ == "__main__":
    main()
