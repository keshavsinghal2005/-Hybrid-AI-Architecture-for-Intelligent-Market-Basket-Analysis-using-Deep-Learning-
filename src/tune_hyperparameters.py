# src/tune_hyperparameters.py
import optuna
import random
from prepare_data import prepare_transactions
from embedding_model import train_word2vec
from utils import encode_transactions
from mlxtend.frequent_patterns import fpgrowth, association_rules
from evaluate_models import evaluate_hybrid

# Pre-train NLP and prep data to save time during trials
print("Preparing Global Data for Tuning...")
train_trans, test_trans = prepare_transactions(train_test_split=True, test_size=0.1)
w2v_model = train_word2vec(train_trans)
df_encoded = encode_transactions(train_trans)

# Sample test set to drastically speed up evaluation for thousands of transactions
sample_size = min(300, len(test_trans))
sampled_test_trans = random.sample(test_trans, sample_size)

def objective(trial):
    # Suggest parameters
    min_support = trial.suggest_float('min_support', 0.001, 0.01, log=True)
    conf_threshold = trial.suggest_float('conf_threshold', 0.05, 0.5)
    alpha = trial.suggest_float('alpha', 0.1, 1.0)
    beta = trial.suggest_float('beta', 0.1, 1.0)
    
    # Run FP-Growth with suggested min_support
    frequent_itemsets = fpgrowth(df_encoded, min_support=min_support, use_colnames=True)
    
    if len(frequent_itemsets) == 0:
        return 0.0

    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=0.1)
    
    # Filter rules based on suggested conf_threshold
    rules = rules[rules['confidence'] >= conf_threshold]
    
    if len(rules) == 0:
        return 0.0
    
    # Evaluate hybrid model on the sampled test set
    hit_rate, _ = evaluate_hybrid(rules, w2v_model, sampled_test_trans, alpha=alpha, beta=beta)
    
    # Optuna will try to maximize this return value
    return hit_rate

def main():
    print("\n===== Hyperparameter Tuning with Optuna =====")
    
    # We want to MAXIMIZE Hit Rate
    study = optuna.create_study(direction='maximize')
    
    # Run 20 trials for demonstration (in production, run 100+)
    study.optimize(objective, n_trials=20)
    
    print("\n✅ Tuning Complete!")
    print(f"Best Trial Hit Rate (Top-5): {study.best_trial.value:.4f}")
    print("Best Parameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()
