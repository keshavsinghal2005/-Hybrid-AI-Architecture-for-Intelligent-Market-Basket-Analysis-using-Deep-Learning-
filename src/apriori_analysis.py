# src/apriori_analysis.py
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from config import MIN_SUPPORT, CONFIDENCE_THRESHOLD, SUPPORT_THRESHOLD
from utils import encode_transactions

def run_apriori(transactions):
    """Run Apriori algorithm and generate association rules."""

    df_encoded = encode_transactions(transactions)

    print("\n🔹 Shape of encoded dataset:", df_encoded.shape)

    frequent_itemsets = apriori(df_encoded, min_support=MIN_SUPPORT, use_colnames=True)
    print("\n🔹 Number of frequent itemsets (Apriori):", len(frequent_itemsets))

    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=0.5)
    print("\n🔹 Number of rules generated (Apriori):", len(rules))

    golden_rules = rules[
        (rules['support'] > SUPPORT_THRESHOLD) &
        (rules['confidence'] > CONFIDENCE_THRESHOLD)
    ]
    print("\n🔹 Golden Rules (Apriori):")
    print(golden_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

    # ✅ Print Top 15 Rules by Lift
    print("\n===== Top 15 Rules by Lift (Apriori) =====")
    top_lift_rules = rules.sort_values(by="lift", ascending=False).head(15)
    for i, row in top_lift_rules.iterrows():
        print(f"Rule: {list(row['antecedents'])} -> {list(row['consequents'])}")
        print(f"Support: {row['support']:.4f}, Confidence: {row['confidence']:.4f}, Lift: {row['lift']:.4f}")
        print("-" * 60)

    return frequent_itemsets, rules, golden_rules



if __name__ == "__main__":
    from prepare_data import prepare_transactions
    transactions = prepare_transactions()
    run_apriori(transactions)
