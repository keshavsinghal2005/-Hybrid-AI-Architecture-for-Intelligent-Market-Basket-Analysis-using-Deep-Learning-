# src/explore_data.py
import pandas as pd
from config import DATA_PATH
import os

def explore():
    """Perform exploratory data analysis."""
    
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print("🔹 Dataset Info:")
    print(df.info())
    print("\nFirst 5 rows:\n", df.head())

    print("\nUnique customers:", df["Member_number"].nunique())
    print("Unique items:", df["itemDescription"].nunique())
    print("Average basket size:", df.groupby(["Member_number","Date"])["itemDescription"].count().mean())

    print("\nSample items:", df["itemDescription"].unique()[:20])

    return df

if __name__ == "__main__":
    explore()
