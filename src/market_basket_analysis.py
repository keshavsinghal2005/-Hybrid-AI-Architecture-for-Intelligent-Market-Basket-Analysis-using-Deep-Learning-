# src/market_basket_analysis.py
from explore_data import explore
from prepare_data import prepare_transactions
from apriori_analysis import run_apriori
from fp_growth_analysis import run_fp_growth
from utils import recommend_from_rules
# New imports for predictive analysis
from predictive_analysis import prepare_data_for_prediction, train_predictive_model, predict_next_item
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import pandas as pd
import time
from embedding_model import train_word2vec
from hybrid_model import hybrid_recommend
from config import ALPHA, BETA


def comparison_table(apriori_itemsets, fp_itemsets, apriori_rules, fp_rules, apriori_time, fp_time):
    # (This function remains unchanged)
    data = {
        "Metric": ["Frequent Itemsets", "Association Rules", "Execution Time (s)"],
        "Apriori": [len(apriori_itemsets), len(apriori_rules), f"{apriori_time:.2f}"],
        "FP-Growth": [len(fp_itemsets), len(fp_rules), f"{fp_time:.2f}"]
    }
    df = pd.DataFrame(data)
    print("\n=== 📊 Association Rule Algorithm Comparison ===")
    print(df.to_string(index=False))
    return df


def main():
    print("===== Market Basket Analysis =====")

    df = explore()
    transactions = prepare_transactions()

    w2v_model = train_word2vec(transactions)

    # --- Association Rule Analysis ---
    # Apriori
    start = time.time()
    apriori_itemsets, apriori_rules, apriori_golden = run_apriori(transactions)
    apriori_time = time.time() - start

    # FP-Growth
    start = time.time()
    fp_itemsets, fp_rules, fp_golden = run_fp_growth(transactions)
    fp_time = time.time() - start

    # --- Predictive AI Analysis ---
    start = time.time()
    X, y, te, le = prepare_data_for_prediction(transactions)
    predictive_model = train_predictive_model(X, y)
    predictive_time = time.time() - start
    print(f"   - Predictive model training time: {predictive_time:.2f}s")


    # --- Comparisons and Recommendations ---
    df_comparison = comparison_table(apriori_itemsets, fp_itemsets, apriori_rules, fp_rules, apriori_time, fp_time)

    print("\n\n===== RECOMMENDATION EXAMPLES FOR A BASKET: ['whole milk']=====")
    
    print("\n🔹 Association (Apriori):")
    print(recommend_from_rules(apriori_rules, 'whole milk'))

    print("\n🔹 Association (FP-Growth):")
    print(recommend_from_rules(fp_rules, 'whole milk'))

    print("\n🔹 Predictive AI (Logistic Regression):")
    predictive_recs = predict_next_item(predictive_model, ['whole milk'], te, le)
    print(predictive_recs)

    print("\n🔹 Embedding Recommendations:")
    print(w2v_model.wv.most_similar("whole milk", topn=5))

    print("\n🔹 Hybrid Recommendations:")
    print(hybrid_recommend(apriori_rules, w2v_model, "whole milk", alpha=ALPHA, beta=BETA))


if __name__ == "__main__":
    main()