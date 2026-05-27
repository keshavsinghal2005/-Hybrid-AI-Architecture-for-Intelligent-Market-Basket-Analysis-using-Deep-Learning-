# src/report_generator.py
import pandas as pd
import time
from prepare_data import prepare_transactions
from apriori_analysis import run_apriori
from fp_growth_analysis import run_fp_growth
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

# ✅ Config thresholds
SUPPORT_THRESHOLD = 0.02
CONFIDENCE_THRESHOLD = 0.2
TOP_N_RULES = 15

def save_rules_to_excel(rules, filename):
    """Save rules dataframe to Excel."""
    rules_df = rules.copy()
    rules_df['antecedents'] = rules_df['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules_df['consequents'] = rules_df['consequents'].apply(lambda x: ', '.join(list(x)))
    rules_df.to_excel(filename, index=False)
    print(f"Saved rules to {filename}")

def plot_support_confidence(rules, algorithm_name, filename):
    golden_rules = rules[(rules['support'] > SUPPORT_THRESHOLD) & (rules['confidence'] > CONFIDENCE_THRESHOLD)]
    other_rules = rules.drop(golden_rules.index)

    plt.figure(figsize=(8,6))
    plt.scatter(other_rules['support'], other_rules['confidence'], alpha=0.5, c='gray', label='Other Rules')
    plt.scatter(golden_rules['support'], golden_rules['confidence'], alpha=0.8, c='red', label='Golden Rules')
    plt.xlabel('Support')
    plt.ylabel('Confidence')
    plt.title(f'{algorithm_name}: Support vs Confidence')
    plt.legend()
    plt.savefig(filename)
    plt.close()
    print(f"Saved plot {filename}")

def plot_lift_heatmap(rules, algorithm_name, filename, top_n=TOP_N_RULES):
    top_rules = rules.sort_values("lift", ascending=False).head(top_n)
    matrix = []
    for _, row in top_rules.iterrows():
        for ant in row['antecedents']:
            for con in row['consequents']:
                matrix.append([ant, con, row['lift']])
    if not matrix:
        return
    df_matrix = pd.DataFrame(matrix, columns=["Antecedent", "Consequent", "Lift"])
    df_matrix = df_matrix.groupby(["Antecedent", "Consequent"], as_index=False).max()
    item_order = df_matrix.groupby("Antecedent")["Lift"].mean().sort_values(ascending=False).index.tolist()
    pivot_table = df_matrix.pivot(index="Antecedent", columns="Consequent", values="Lift")
    pivot_table = pivot_table.reindex(index=item_order, columns=item_order)
    plt.figure(figsize=(10,8))
    sns.heatmap(pivot_table, annot=True, cmap="YlGnBu", fmt=".2f")
    plt.title(f"{algorithm_name} - Lift Heatmap")
    plt.savefig(filename)
    plt.close()
    print(f"Saved plot {filename}")

def main():
    print("===== Generating Market Basket Analysis Report =====")
    transactions = prepare_transactions()

    # Benchmark Apriori
    start = time.time()
    apr_itemsets, apr_rules, apr_golden = run_apriori(transactions)
    apr_time = time.time() - start

    # Benchmark FP-Growth
    start = time.time()
    fp_itemsets, fp_rules, fp_golden = run_fp_growth(transactions)
    fp_time = time.time() - start

    # Save rules to Excel
    save_rules_to_excel(apr_rules, "Apriori_rules.xlsx")
    save_rules_to_excel(fp_rules, "FP-Growth_rules.xlsx")

    # Generate plots
    plot_support_confidence(apr_rules, "Apriori", "Apriori_support_confidence.png")
    plot_support_confidence(fp_rules, "FP-Growth", "FP_support_confidence.png")

    plot_lift_heatmap(apr_rules, "Apriori", "Apriori_lift_heatmap.png")
    plot_lift_heatmap(fp_rules, "FP-Growth", "FP_lift_heatmap.png")

    # Benchmark summary
    benchmark_df = pd.DataFrame({
        "Algorithm": ["Apriori", "FP-Growth"],
        "Frequent Itemsets": [len(apr_itemsets), len(fp_itemsets)],
        "Rules Generated": [len(apr_rules), len(fp_rules)],
        "Runtime (seconds)": [apr_time, fp_time]
    })
    benchmark_df.to_excel("Algorithm_Benchmark.xlsx", index=False)
    print("Saved benchmark summary to Algorithm_Benchmark.xlsx")

    print("\n✅ Report generation complete!")

if __name__ == "__main__":
    main()
