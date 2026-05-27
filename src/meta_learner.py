# src/meta_learner.py
import pandas as pd
import numpy as np
import random
from sklearn.ensemble import RandomForestClassifier
from hybrid_model import extract_candidate_features

def train_meta_learner(train_meta, rules, w2v_model, pred_model, te, le, kmeans, cluster_vec, 
                       item_popularity=None, user_history=None, n_samples=500):
    """
    Trains a Meta-Learner (Random Forest) incorporating Advanced Features (Popularity & User History).
    `train_meta` is a list of dicts containing 'Member_number' and 'itemDescription'.
    """
    print(f"\n[*] Generating Advanced Meta-Learner training set (Sampling {n_samples} trips)...")
    
    if len(train_meta) > n_samples:
        sampled_trans = random.sample(train_meta, n_samples)
    else:
        sampled_trans = train_meta
        
    X_meta = []
    y_meta = []
    
    count = 0
    for trip in sampled_trans:
        basket = trip['itemDescription']
        member_id = trip['Member_number']
        
        if len(basket) < 2:
            continue
            
        for i in range(1, len(basket)):
            current_items = basket[:i]
            target_item = basket[i]
            
            candidates = extract_candidate_features(
                rules, w2v_model, pred_model, te, le, current_items, kmeans, cluster_vec,
                item_popularity, user_history, member_id, top_n=5
            )
            
            target_found = False
            for item, m in candidates.items():
                is_target = 1 if item == target_item else 0
                if is_target:
                    target_found = True
                    
                X_meta.append([
                    m['fp_conf'], m['logreg_prob'], m['w2v_sim'],
                    m['basket_len'], m['cluster_id'],
                    m['popularity']
                ])
                y_meta.append(is_target)

            if not target_found:
                cluster_id = -1
                if kmeans and cluster_vec:
                    from cluster_analysis import get_basket_cluster
                    cluster_id = get_basket_cluster(current_items, kmeans, cluster_vec)
                
                pop_score = item_popularity.get(target_item, 0.0) if item_popularity else 0.0

                X_meta.append([0.0, 0.0, 0.0, len(current_items), cluster_id, pop_score])
                y_meta.append(1)
                
        count += 1
        if count % 100 == 0:
            print(f"    - Processed {count}/{n_samples} sampled baskets...")

    print("\n[*] Training Advanced Meta-Learner (6-Feature RandomForest)...")
    feature_names = ['fp_conf', 'logreg_prob', 'w2v_sim', 'basket_len', 'cluster_id', 'popularity']
    df_X = pd.DataFrame(X_meta, columns=feature_names)
    y = np.array(y_meta)
    
    meta_model = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced', random_state=42)
    meta_model.fit(df_X, y)
    
    print("    - Advanced Meta-Learner training complete.")
    importances = meta_model.feature_importances_
    print("    - Feature importances:")
    for col, imp in zip(feature_names, importances):
        print(f"        {col}: {imp:.4f}")
        
    return meta_model
