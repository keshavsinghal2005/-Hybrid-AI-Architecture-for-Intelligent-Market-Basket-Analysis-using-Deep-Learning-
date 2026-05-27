# src/fp_growth_analysis.py
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from config import MIN_SUPPORT, CONFIDENCE_THRESHOLD, SUPPORT_THRESHOLD
from utils import encode_transactions

def run_fp_growth(transactions):
    """Run FP-Growth algorithm and generate association rules."""

    df_encoded = encode_transactions(transactions)

    print("\n🔹 Shape of encoded dataset:", df_encoded.shape)

    frequent_itemsets = fpgrowth(df_encoded, min_support=MIN_SUPPORT, use_colnames=True)
    print("\n🔹 Number of frequent itemsets (FP-Growth):", len(frequent_itemsets))

    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=0.5)
    print("\n🔹 Number of rules generated (FP-Growth):", len(rules))

    golden_rules = rules[
        (rules['support'] > SUPPORT_THRESHOLD) &
        (rules['confidence'] > CONFIDENCE_THRESHOLD)
    ]
    print("\n🔹 Golden Rules (FP-Growth):")
    print(golden_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

    return frequent_itemsets, rules, golden_rules



if __name__ == "__main__":
    from prepare_data import prepare_transactions
    transactions = prepare_transactions()
    run_fp_growth(transactions)
