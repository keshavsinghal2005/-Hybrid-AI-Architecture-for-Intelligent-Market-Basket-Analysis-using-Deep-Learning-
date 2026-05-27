import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
from config import DATA_PATH, ALPHA, BETA, GAMMA
from prepare_data import prepare_transactions
from fp_growth_analysis import run_fp_growth
from utils import recommend_from_rules
from embedding_model import train_word2vec, plot_word2vec_embeddings, analyze_embedding_similarity
from hybrid_model import hybrid_recommend
from predictive_analysis import predict_next_item, prepare_data_for_prediction, train_predictive_model
from cluster_analysis import train_basket_clusterer
from meta_learner import train_meta_learner

class RecommendationApp:
    def __init__(self, root, items, apriori_rules, fp_rules, predictive_model, te, le, w2v_model, meta_model, kmeans, cluster_vec):
        self.w2v_model = w2v_model
        self.root = root
        self.items = items
        self.apriori_rules = apriori_rules
        self.fp_rules = fp_rules
        self.predictive_model = predictive_model
        self.te = te
        self.le = le
        self.meta_model = meta_model
        self.kmeans = kmeans
        self.cluster_vec = cluster_vec

        self.selected_items = []

        self.root.title("Market Basket Recommender Suite")
        self.root.geometry("1000x800")
        self.root.configure(bg="#F0F4F8")

        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure(
            "TButton", font=("Helvetica", 10, "bold"), background="#4A90E2", foreground="white", padding=6
        )
        self.style.configure("TLabel", background="#F0F4F8", font=("Helvetica", 11))
        self.style.configure(
            "Header.TLabel", font=("Helvetica", 16, "bold"), foreground="#333333", background="#F0F4F8"
        )
        self.style.configure(
            "TFrame", background="#FFFFFF", relief="flat", borderwidth=0
        )
        self.style.map("TButton", background=[("active", "#357ABD")])

        self.create_widgets()

    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        header = ttk.Label(main_frame, text="🛒 Market Basket Recommender Suite", style="Header.TLabel")
        header.pack(pady=(0, 20))

        # -----------------------------
        # 1. Item Selection Section
        # -----------------------------
        item_frame = ttk.LabelFrame(main_frame, text=" 1. Build Your Basket ", padding=15)
        item_frame.pack(fill=tk.X, pady=5)

        ttk.Label(item_frame, text="Add Item:").grid(row=0, column=0, padx=5, sticky=tk.W)

        self.item_combo = ttk.Combobox(item_frame, values=self.items, state="readonly", width=30)
        self.item_combo.grid(row=0, column=1, padx=5)

        ttk.Button(item_frame, text="Add", command=self.add_item).grid(row=0, column=2, padx=5)
        ttk.Button(item_frame, text="Clear Basket", command=self.clear_basket).grid(row=0, column=3, padx=5)

        self.basket_label = ttk.Label(
            item_frame, text="Current Basket: []", font=("Helvetica", 12, "bold"), foreground="#E74C3C"
        )
        self.basket_label.grid(row=1, column=0, columnspan=4, pady=10, sticky=tk.W)

        # -----------------------------
        # 2. Results Section (Tabs)
        # -----------------------------
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=15)

        # Tab frames
        self.tab_fp = ttk.Frame(self.notebook, padding=10)
        self.tab_pred = ttk.Frame(self.notebook, padding=10)
        self.tab_w2v = ttk.Frame(self.notebook, padding=10)
        self.tab_hybrid = ttk.Frame(self.notebook, padding=10)

        self.notebook.add(self.tab_fp, text=" FP-Growth (Rules) ")
        self.notebook.add(self.tab_pred, text=" Predictive (LogReg) ")
        self.notebook.add(self.tab_w2v, text=" Embedding (Word2Vec) ")
        self.notebook.add(self.tab_hybrid, text=" Meta-Learner Hybrid ")

        # Prepare text widgets for output
        self.output_fp = self.create_text_widget(self.tab_fp)
        self.output_pred = self.create_text_widget(self.tab_pred)
        self.output_w2v = self.create_text_widget(self.tab_w2v)

        self.setup_hybrid_tab()

        # -----------------------------
        # 3. Visualization Buttons
        # -----------------------------
        vis_frame = ttk.Frame(main_frame)
        vis_frame.pack(fill=tk.X, pady=5)
        ttk.Button(vis_frame, text="Visualize Network (Apriori)", command=self.show_chart).pack(side=tk.LEFT, padx=5)

    def setup_hybrid_tab(self):
        # We replace the sliders with a simple label stating we are using the Meta-Learner Stack
        info = ttk.Label(
            self.tab_hybrid, 
            text="✨ Powered by a Random Forest Meta-Learner\nAutomatically weighs Association, Probability, and Embeddings based on basket cluster.",
            foreground="#2E86C1", font=("Helvetica", 10, "italic")
        )
        info.pack(pady=(0, 10))
        self.output_hybrid = self.create_text_widget(self.tab_hybrid)

    def create_text_widget(self, parent):
        text_widget = tk.Text(parent, height=15, state=tk.DISABLED, font=("Consolas", 10), bg="#FAFAFA")
        scrollbar = ttk.Scrollbar(parent, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        return text_widget

    def update_text_widget(self, text_widget, content):
        text_widget.config(state=tk.NORMAL)
        text_widget.delete(1.0, tk.END)
        text_widget.insert(tk.END, content)
        text_widget.config(state=tk.DISABLED)

    def add_item(self):
        item = self.item_combo.get()
        if item and item not in self.selected_items:
            self.selected_items.append(item)
            self.basket_label.config(text=f"Current Basket: {self.selected_items}")
            self.generate_all_recommendations()

    def clear_basket(self):
        self.selected_items.clear()
        self.basket_label.config(text="Current Basket: []")
        for widget in [self.output_fp, self.output_pred, self.output_w2v, self.output_hybrid]:
            self.update_text_widget(widget, "")

    def generate_all_recommendations(self):
        if not self.selected_items:
            return

        # ===============================
        # 🔹 FP-Growth Model
        # ===============================
        fp_recs = recommend_from_rules(self.fp_rules, self.selected_items, top_n=5)
        fp_text = "FP-Growth Recommendations:\n" + ("-"*30) + "\n"
        if fp_recs:
            for idx, item in enumerate(fp_recs, 1):
                fp_text += f"{idx}. {item}\n"
        else:
            fp_text += "No strong association rules found for this basket.\n"
        self.update_text_widget(self.output_fp, fp_text)

        # ===============================
        # 🔹 Predictive Model
        # ===============================
        predictive_recs_df = predict_next_item(
            self.predictive_model, self.selected_items, self.te, self.le
        )

        predictive_recs_df = predictive_recs_df[
            ~predictive_recs_df["Item"].isin(self.selected_items)
        ]

        pred_text = "Logistic Regression Recommendations:\n" + ("-"*35) + "\n"
        if not predictive_recs_df.empty:
            for idx, row in enumerate(predictive_recs_df.head(5).itertuples(), 1):
                pred_text += f"{idx}. {row.Item} (Prob: {row.Probability:.4f})\n"
        else:
            pred_text += "No predictive recommendations available.\n"
        self.update_text_widget(self.output_pred, pred_text)

        # ===============================
        # 🔹 Embedding (Word2Vec)
        # ===============================
        last_item = self.selected_items[-1]
        w2v_text = f"Semantic Similarities for '{last_item}':\n" + ("-"*40) + "\n"

        if last_item in self.w2v_model.wv:
            similar_items = self.w2v_model.wv.most_similar(last_item, topn=10)
            seen = 0
            for item, sim in similar_items:
                if item not in self.selected_items:
                    w2v_text += f"{seen+1}. {item} (Similarity: {sim:.4f})\n"
                    seen += 1
                if seen == 5:
                    break
        else:
            w2v_text += "Item not found in embedding vocabulary.\n"
        self.update_text_widget(self.output_w2v, w2v_text)

        # ===============================
        # 🔹 Meta-Learner Hybrid
        # ===============================
        try:
            hybrid_recs = hybrid_recommend(
                self.fp_rules,
                self.w2v_model,
                self.predictive_model,
                self.te,
                self.le,
                self.selected_items,
                meta_model=self.meta_model,
                kmeans=self.kmeans,
                cluster_vec=self.cluster_vec,
                top_n=5
            )

            hybrid_text = "Meta-Learner Stacked Recommendations:\n" + ("-"*40) + "\n"
            if hybrid_recs:
                for idx, (item, score) in enumerate(hybrid_recs, 1):
                    hybrid_text += f"{idx}. {item} (Meta-Score: {score:.4f})\n"
            else:
                hybrid_text += "No hybrid recommendations could be generated.\n"

        except Exception as e:
            hybrid_text = f"Error in hybrid recommendation: {str(e)}"

        self.update_text_widget(self.output_hybrid, hybrid_text)

    def show_chart(self):
        messagebox.showinfo("Network Graph", "This will display the Apriori network.\n(matplotlib window will open)")
        from report_generator import plot_network_graph
        plot_network_graph(self.apriori_rules, top_n=15)


def main():
    print("Loading data and training ALL pipelines...")
    transactions, _ = prepare_transactions(train_test_split=True, test_size=0.1)

    print("\n1. Training Association Rules...")
    apriori_rules, fp_rules, _ = run_fp_growth(transactions)
    
    print("2. Training Word2Vec...")
    w2v_model = train_word2vec(transactions)

    # Unique items for combobox
    items = sorted(set(i for t in transactions for i in t))

    print("3. Training Predictive Model...")
    X, y, te, le = prepare_data_for_prediction(transactions)
    predictive_model = train_predictive_model(X, y)
    
    print("4. Training Clusters & Meta-Learner Stack...")
    kmeans, cluster_vec = train_basket_clusterer(transactions, n_clusters=5)
    meta_model = train_meta_learner(transactions, fp_rules, w2v_model, predictive_model, te, le, kmeans, cluster_vec, n_samples=500)

    print("\n✅ All models ready. Launching GUI...")

    root = tk.Tk()
    app = RecommendationApp(
        root,
        items,
        apriori_rules,
        fp_rules,
        predictive_model,
        te,
        le,
        w2v_model,
        meta_model,
        kmeans,
        cluster_vec
    )
    root.mainloop()

if __name__ == "__main__":
    main()