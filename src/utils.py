# src/utils.py
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

def encode_transactions(transactions):
    """Encodes a list of transactions into a boolean DataFrame."""
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
    return df_encoded

def recommend_from_rules(rules, current_basket, top_n=5):
    """
    Recommend items based on association rules.

    Uses the FULL current basket as context — matches any rule whose antecedent
    overlaps with the basket, then ranks by coverage (how much of the antecedent
    is in the basket), lift, and confidence.

    Args:
        rules: DataFrame of association rules (from FP-Growth / Apriori).
        current_basket: list of items already in the basket (or a single item string).
        top_n: number of recommendations to return.
    """
    # Support single-item string for backwards compatibility with the GUI
    if isinstance(current_basket, str):
        current_basket = [current_basket]

    basket_set = set(current_basket)

    # Keep rules where at least one antecedent item is in the basket
    relevant_rules = rules[
        rules['antecedents'].apply(lambda x: len(basket_set & set(x)) > 0)
    ].copy()

    if relevant_rules.empty:
        return []

    # Coverage = fraction of the rule's antecedent that is matched by the basket
    relevant_rules['coverage'] = relevant_rules['antecedents'].apply(
        lambda x: len(basket_set & set(x)) / len(x) if len(x) > 0 else 0
    )

    # Sort: best coverage first, then highest lift, then highest confidence
    relevant_rules = relevant_rules.sort_values(
        ['coverage', 'lift', 'confidence'],
        ascending=[False, False, False]
    )

    recommendations = []
    seen = set(current_basket)
    for _, row in relevant_rules.iterrows():
        for item in row['consequents']:
            if item not in seen and item not in recommendations:
                recommendations.append(item)
            if len(recommendations) >= top_n:
                return recommendations

    return recommendations
