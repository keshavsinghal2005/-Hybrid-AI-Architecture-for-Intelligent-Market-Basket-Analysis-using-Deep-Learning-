## Overview

Hybrid AI Architecture for Intelligent Market Basket Analysis is an advanced recommendation framework that combines **Association Rule Mining**, **Predictive Machine Learning**, **Semantic Deep Learning Embeddings**, **Shopper Clustering**, and a **Stacked Random Forest Meta-Learner** to generate intelligent real-time product recommendations and customer purchasing insights. 

The system integrates multiple recommendation engines into a unified hybrid architecture capable of improving retail analytics, customer behavior understanding, and recommendation accuracy through ensemble learning techniques. 


#  Key Features

* Hybrid AI-powered recommendation architecture
* Apriori and FP-Growth association mining
* Logistic Regression–based predictive recommendation engine
* Word2Vec semantic embedding model for product similarity learning
* K-Means shopper segmentation and clustering
* Random Forest stacked meta-learning recommender
* Real-time recommendation generation
* Interactive Tkinter-based recommendation GUI
* Performance evaluation using Hit Rate and Precision@K metrics
* Automated analytics and visualization reporting



#  Core Technologies

* Python
* Deep Learning
* Machine Learning
* Random Forest
* Logistic Regression
* Word2Vec
* FP-Growth
* Apriori Algorithm
* K-Means Clustering
* Scikit-learn
* Gensim
* Pandas
* NumPy
* Tkinter
* Matplotlib
* Optuna



#  System Architecture

```text id="n98m3c"
Dataset
   ↓
Data Preprocessing
   ↓
Association Mining + Predictive ML + Word2Vec + Clustering
   ↓
Feature Extraction & Candidate Generation
   ↓
Random Forest Meta-Learner
   ↓
Hybrid Recommendation Engine
   ↓
GUI Visualization & Evaluation
```



#  Project Structure

```text id="4j6n0t"
Hybrid-AI-Market-Basket-Analysis/
│
├── config.py
├── prepare_data.py
├── apriori_analysis.py
├── fp_growth_analysis.py
├── predictive_analysis.py
├── embedding_model.py
├── cluster_analysis.py
├── hybrid_model.py
├── meta_learner.py
├── evaluate_models.py
├── tune_hyperparameters.py
├── recommendation_gui.py
├── report_generator.py
└── dataset/
```



#  Recommender Subsystems

## 1️ Association Rule Mining

Uses **Apriori** and **FP-Growth** algorithms to identify frequent itemsets and strong purchasing relationships based on support, confidence, and lift metrics.

## 2️ Predictive Machine Learning

Implements a multi-class **Logistic Regression** classifier to predict the next likely product in a shopping basket using transaction encoding techniques.

## 3️ Deep Learning Embeddings

Trains a **Skip-Gram Word2Vec** model on transaction sequences to capture semantic product relationships and latent purchasing similarities.

## 4️ Shopper Segmentation

Applies **TF-IDF vectorization** and **K-Means Clustering** to categorize transactions into distinct shopper behavior profiles.

## 5️ Random Forest Meta-Learner

Combines outputs from all base recommenders using stacked ensemble learning to produce optimized recommendation rankings.



#  Evaluation Metrics

The system evaluates model performance using:

* Hit Rate @5 (HR@5)
* Precision @5
* Recommendation Ranking Accuracy
* Association Strength Analysis

The hybrid stacked architecture consistently outperforms standalone recommendation models through adaptive ensemble fusion. 



#  Interactive GUI

The project includes a Tkinter-based desktop interface featuring:

* Basket Builder
* Multi-engine recommendation comparison
* Interactive recommendation visualization
* Association rule graph rendering
* Real-time recommendation updates



#  Installation

Clone repository:

```bash id="5by8u2"
git clone https://github.com/keshavsinghal2005/Hybrid-AI-Architecture-for-Intelligent-Market-Basket-Analysis-using-Deep-Learning.git
```

Move into directory:

```bash id="o1e0iq"
cd Hybrid-AI-Architecture-for-Intelligent-Market-Basket-Analysis-using-Deep-Learning
```

Install dependencies:

```bash id="gjm4qg"
pip install -r requirements.txt
```



#  Usage

Run the application:

```bash id="c5pxi4"
python recommendation_gui.py
```



#  Applications

* Retail Analytics
* E-Commerce Recommendation Systems
* Customer Purchase Prediction
* Consumer Behavior Analysis
* Intelligent Sales Forecasting
* Personalized Product Recommendation



#  Future Enhancements

* Transformer-based recommendation models
* Real-time streaming recommendation pipeline
* Cloud deployment support
* Explainable AI recommendation analysis
* Reinforcement learning–based personalization




#  Author

**Keshav Singhal**
AI/ML enthusiast


