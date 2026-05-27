# src/prepare_data.py
import pandas as pd
from config import DATA_PATH
import os
from collections import Counter

def prepare_transactions(train_test_split=False, test_size=0.2):
    """Load dataset and group items by transaction (Member_number + Date)."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True)
    df = df.sort_values(by='Date')

    transactions = df.groupby(["Member_number", "Date"])["itemDescription"].apply(list).tolist()

    if train_test_split:
        valid_transactions = [t for t in transactions if len(t) > 1]
        split_idx = int(len(valid_transactions) * (1 - test_size))
        train_trans = valid_transactions[:split_idx]
        test_trans = valid_transactions[split_idx:]
        print(f"\n Split dataset: {len(train_trans)} training, {len(test_trans)} testing")
        return train_trans, test_trans

    return transactions


def prepare_advanced_data(test_size=0.2):
    """
    Advanced data loader that tracks Member IDs for User History,
    and calculates global popularity.
    Returns:
      train_trans, test_trans (for old compatibility)
      train_meta, test_meta (list of dicts containing member info)
      item_popularity (dict item -> probability)
      user_history (dict Member_number -> set(items previously bought))
    """
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True)
    df = df.sort_values(by='Date')

    grouped = df.groupby(["Member_number", "Date"])["itemDescription"].apply(list).reset_index()
    
    # Filter to valid (len > 1) 
    grouped['BasketLen'] = grouped['itemDescription'].apply(len)
    valid_grouped = grouped[grouped['BasketLen'] > 1].copy()
    
    split_idx = int(len(valid_grouped) * (1 - test_size))
    
    train_df = valid_grouped.iloc[:split_idx]
    test_df = valid_grouped.iloc[split_idx:]
    
    train_trans = train_df['itemDescription'].tolist()
    test_trans = test_df['itemDescription'].tolist()
    
    train_meta = train_df.to_dict('records')
    test_meta = test_df.to_dict('records')
    
    # 1. Global Popularity from Train
    all_train_items = [item for basket in train_trans for item in basket]
    item_counts = Counter(all_train_items)
    total_items = sum(item_counts.values())
    item_popularity = {k: v/total_items for k, v in item_counts.items()}
    
    # 2. User Repurchase History from Train
    user_history = {}
    for _, row in train_df.iterrows():
        member = row['Member_number']
        basket = row['itemDescription']
        if member not in user_history:
            user_history[member] = set()
        user_history[member].update(basket)

    print(f"\n Advanced Split: {len(train_trans)} training, {len(test_trans)} testing")
    print(f"    - Extracted history for {len(user_history)} unique users.")
    
    return train_trans, test_trans, train_meta, test_meta, item_popularity, user_history

if __name__ == "__main__":
    prepare_transactions()
