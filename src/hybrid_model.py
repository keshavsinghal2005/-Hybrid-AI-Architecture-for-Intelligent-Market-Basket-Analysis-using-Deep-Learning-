import pandas as pd
import numpy as np
from predictive_analysis import predict_next_item

def extract_candidate_features(rules, w2v_model, pred_model, te, le, current_basket, kmeans, cluster_vec, 
                               item_popularity=None, user_history=None, member_id=None, top_n=5):
    """
    Core function to generate candidates and extract their isolated scores.
    Returns a dictionary of candidates and their features.
    """
    candidates = {}
    last_item  = current_basket[-1] if current_basket else None
    basket_set = set(current_basket)
    
    # 0. Get cluster ID
    cluster_id = -1
    if kmeans is not None and cluster_vec is not None:
        from cluster_analysis import get_basket_cluster
        cluster_id = get_basket_cluster(current_basket, kmeans, cluster_vec)
        
    basket_len = len(current_basket)

    # 1. FP-GROWTH
    for _, row in rules.iterrows():
        antecedents = set(row['antecedents'])
        if antecedents & basket_set:
            coverage = len(antecedents & basket_set) / len(antecedents)
            adj_conf = row['confidence'] * coverage
            for consequent in row['consequents']:
                if consequent not in basket_set:
                    if consequent not in candidates:
                        candidates[consequent] = {'fp_conf': 0.0, 'logreg_prob': 0.0, 'w2v_sim': 0.0}
                    candidates[consequent]['fp_conf'] = max(candidates[consequent]['fp_conf'], adj_conf)

    # 2. LOGISTIC REGRESSION
    try:
        logreg_df = predict_next_item(pred_model, current_basket, te, le, top_n=top_n * 10)
        if not logreg_df.empty:
            max_prob = logreg_df['Probability'].max() or 1.0   
            for _, row in logreg_df.iterrows():
                item = row['Item']
                if item not in basket_set:
                    if item not in candidates:
                        candidates[item] = {'fp_conf': 0.0, 'logreg_prob': 0.0, 'w2v_sim': 0.0}
                    candidates[item]['logreg_prob'] = row['Probability'] / max_prob
    except Exception:
        pass  

    # 3. WORD2VEC
    if last_item and last_item in w2v_model.wv:
        similar_items = w2v_model.wv.most_similar(last_item, topn=top_n * 3)
        for sim_item, similarity in similar_items:
            if sim_item not in basket_set:
                if sim_item not in candidates:
                    candidates[sim_item] = {'fp_conf': 0.0, 'logreg_prob': 0.0, 'w2v_sim': 0.0}
                candidates[sim_item]['w2v_sim'] = max(similarity, 0.0)

    for item in candidates:
        if candidates[item]['w2v_sim'] == 0.0:
            if last_item and last_item in w2v_model.wv and item in w2v_model.wv:
                sim = w2v_model.wv.similarity(last_item, item)
                candidates[item]['w2v_sim'] = max(sim, 0.0)

    # Attach advanced features to all candidates
    for item in candidates:
        candidates[item]['basket_len'] = basket_len
        candidates[item]['cluster_id'] = cluster_id
        
        # Advanced Feature: Global Popularity
        candidates[item]['popularity'] = item_popularity.get(item, 0.0) if item_popularity else 0.0

    return candidates


def hybrid_recommend(rules, w2v_model, pred_model, te, le, current_basket, 
                     meta_model=None, kmeans=None, cluster_vec=None,
                     item_popularity=None, user_history=None, member_id=None,
                     alpha=0.15, beta=0.65, gamma=0.20, top_n=5):
    """
    3-Model Hybrid Recommender — fuses signals from all three models plus Popularity & History.
    If 'meta_model' is provided, it uses Random Forest Stack to score items.
    Otherwise, it falls back to the static weighted average.
    """
    if not current_basket:
        return []

    candidates = extract_candidate_features(rules, w2v_model, pred_model, te, le, 
                                            current_basket, kmeans, cluster_vec, 
                                            item_popularity, user_history, member_id, top_n)
    
    if not candidates:
        return []

    final_scores = []
    
        # META-LEARNER MODE (6 Features)
    if meta_model is not None:
        items = list(candidates.keys())
        features = []
        for item in items:
            m = candidates[item]
            features.append([
                m['fp_conf'], m['logreg_prob'], m['w2v_sim'], 
                m['basket_len'], m['cluster_id'],
                m['popularity']
            ])
            
        X_meta = pd.DataFrame(features, columns=[
            'fp_conf', 'logreg_prob', 'w2v_sim', 'basket_len', 'cluster_id', 'popularity'
        ])
        
        probs = meta_model.predict_proba(X_meta)
        
        if probs.shape[1] > 1:
            class_1_idx = list(meta_model.classes_).index(1)
            scores = probs[:, class_1_idx]
        else:
            scores = probs[:, 0]
            
        for i, item in enumerate(items):
            final_scores.append((item, scores[i]))

    # STATIC WEIGHTS MODE (Fallback)
    else:
        for item, m in candidates.items():
            score = (alpha * m['fp_conf']) + (beta * m['logreg_prob']) + (gamma * m['w2v_sim'])
            final_scores.append((item, score))

    final_scores.sort(key=lambda x: x[1], reverse=True)
    return final_scores[:top_n]