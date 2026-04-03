# E-Commerce User Behavior Analysis - ML Web System

## Project Overview
A machine learning-driven web application that analyzes e-commerce user behavior 
and predicts purchase probability using 4 ML models.

## Setup Instructions

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your dataset
Put your Kaggle dataset file as:
```
data/event.xlsx
```

### 3. Train the models
```bash
python ml_pipeline.py
```

### 4. Run the web app
```bash
python app.py
```

### 5. Open in browser
```
http://localhost:5000
```

---

## Features
- **Overview Dashboard** — Event distribution, sales funnel, price analysis
- **Behavior Analytics** — Top brands, categories, hourly activity patterns
- **Model Comparison** — Logistic Regression, Decision Tree, Random Forest, Neural Network
  - Accuracy, F1-Score, Precision, Recall, AUC-ROC
  - ROC Curves per model
  - Confusion Matrix
  - Feature Importance
- **Prediction Form** — Real-time purchase probability prediction using best model

## ML Pipeline
1. Data loading from Excel
2. Timestamp parsing & feature extraction
3. Session-level feature engineering
4. Label encoding for brand/category
5. Train/test split (80/20, stratified)
6. Model training with class balancing
7. Best model selected by F1-Score

## Models Trained
| Model | Notes |
|---|---|
| Logistic Regression | Scaled features, balanced classes |
| Decision Tree | Max depth 8, balanced |
| Random Forest | 100 estimators, balanced |
| Neural Network | (64,32) hidden layers, MLP |
