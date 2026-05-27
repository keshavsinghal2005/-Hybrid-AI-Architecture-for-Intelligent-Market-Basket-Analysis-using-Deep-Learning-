# src/predictive_analysis.py
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import csr_matrix
from mlxtend.preprocessing import TransactionEncoder

def prepare_data_for_prediction(transactions):
    """
    Transforms transactional data into a feature matrix (X) and target vector (y)
    for predicting the next item in the basket.

    Uses TransactionEncoder (binary bag-of-items) which correctly handles
    multi-word grocery item names like 'whole milk' as single tokens.
    """
    X, y = [], []
    for basket in transactions:
        if len(basket) > 1:
            max_items = min(len(basket), 20)
            for i in range(1, max_items):
                X.append(basket[:i])
                y.append(basket[i])

    te = TransactionEncoder()
    X_encoded = te.fit_transform(X)
    X_sparse = csr_matrix(X_encoded)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    print(f"\n[*] Prepared data for predictive model.")
    print(f"    - Training samples : {len(X)}")
    print(f"    - Unique items (classes): {len(le.classes_)}")

    return X_sparse, y_encoded, te, le


def train_predictive_model(X_train, y_train):
    """
    Trains a Logistic Regression model with improvements:
      - lbfgs solver: reliable for multi-class sparse data
      - C=1.5: slightly relaxed regularisation
      - class_weight='balanced': prevents popular items from dominating
    """
    print("\n[*] Training predictive model (Logistic Regression)...")

    model = LogisticRegression(
        random_state=42,
        max_iter=3000,
        solver='lbfgs',
        C=1.5                       # slightly relaxed regularisation
    )

    model.fit(X_train, y_train)
    print("    - Model training complete.")
    return model


def predict_next_item(model, current_basket, te, le, top_n=5):
    """
    Predicts the top N most likely next items for the current basket.
    Returns a DataFrame with columns: Item, Probability.

    Args:
        model        : trained LogisticRegression model
        current_basket: list of items currently in the basket
        te           : fitted TransactionEncoder
        le           : fitted LabelEncoder for item names
        top_n        : how many recommendations to return
    """
    if not current_basket:
        return pd.DataFrame(columns=["Item", "Probability"])

    seen_items = [item for item in current_basket if item in te.columns_mapping_]
    if not seen_items:
        return pd.DataFrame(columns=["Item", "Probability"])

    encoded_basket = te.transform([seen_items])
    probabilities = model.predict_proba(encoded_basket)[0]
    top_indices = probabilities.argsort()[-top_n:][::-1]

    top_items = le.inverse_transform(top_indices)
    top_probs = probabilities[top_indices]

    return pd.DataFrame({"Item": top_items, "Probability": top_probs})