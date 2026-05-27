
# src/config.py
import os

# Get absolute path to the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset path
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "1Groceries_dataset38766.csv")

# Apriori / FP-Growth parameters
MIN_SUPPORT = 0.0005          # lowered: generate more rules, increase coverage
CONFIDENCE_THRESHOLD = 0.15   # slightly wider rules
SUPPORT_THRESHOLD = 0.01      # lower golden-rules bar
LIFT_THRESHOLD = 0.5  # minimum lift threshold for rules

# 3-Model Hybrid Weights (FP-Growth, LogReg, Word2Vec)
ALPHA = 0.15   # FP-Growth association rule confidence
BETA  = 0.65   # LogReg predicted probability  (dominant signal)
GAMMA = 0.20   # Word2Vec semantic similarity  (re-ranker)
