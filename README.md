# Intern Details

Intern ID: CT-642  
Full Name: JONNA ABHISHEK  
Duration: 4 Weeks

# Fraud Detection in Banking

An intermediate-level Machine Learning project that classifies banking transactions as
fraudulent or legitimate. The project is designed to be internship-friendly: it uses a
clear folder structure, modular Python files, readable comments, practical evaluation
metrics, and saved visual outputs.

## Project Objective

Banks process thousands of transactions every day, and only a small percentage are
fraudulent. This creates a class imbalance problem where a model can look accurate while
still missing fraud cases. This project builds and compares multiple classification
models while focusing on recall, precision, F1-score, ROC-AUC, and confusion matrices.

## Dataset

The project supports two dataset options:

1. A real banking or card transaction fraud CSV placed in `data/raw/`.
2. A generated sample banking transaction dataset created automatically when no CSV is
   available.

The generated dataset includes realistic transaction fields:

- transaction amount
- transaction type
- merchant category
- account age
- transaction hour
- customer age
- account balance before transaction
- device type
- location risk score
- previous failed transactions
- fraud label

Target column:

- `is_fraud`: `1` means fraud and `0` means legitimate.

Recommended public dataset:

- Kaggle Credit Card Fraud Detection dataset by Machine Learning Group - ULB.
  If you use it, place the CSV in `data/raw/`. The code automatically renames `Class`
  to `is_fraud`.

## Folder Structure

```text
Fraud_Detection_in_Banking/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   └── figures/
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── visualization.py
│   ├── modeling.py
│   └── main.py
├── requirements.txt
└── README.md
```

## Methodology

1. Data loading
   - Loads the first CSV from `data/raw/`.
   - Creates a sample banking fraud dataset if no CSV is found.

2. Data cleaning
   - Standardizes column names.
   - Removes duplicate rows.
   - Validates the target column.
   - Handles missing values using median imputation for numeric features and most
     frequent imputation for categorical features.

3. Exploratory Data Analysis
   - Fraud vs legitimate transaction distribution.
   - Transaction amount by fraud label.
   - Transaction patterns by hour of day.
   - Numeric feature correlation heatmap.

4. Feature engineering
   - Amount-to-balance ratio.
   - Square-root transformed transaction amount.
   - Night transaction indicator.
   - High-risk location indicator.

5. Data preprocessing
   - Numeric scaling with `StandardScaler`.
   - Categorical encoding with `OneHotEncoder`.
   - Class imbalance handling with `SMOTE`.

6. Model training
   - Logistic Regression.
   - Decision Tree.
   - Random Forest.

7. Model evaluation
   - Accuracy.
   - Precision.
   - Recall.
   - F1-Score.
   - ROC-AUC.
   - Confusion Matrix.

## How to Run

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the complete pipeline:

```bash
python src/main.py
```

## Outputs

After running the project, these files are created:

```text
data/raw/banking_transactions_sample.csv
data/processed/cleaned_featured_transactions.csv
reports/model_comparison.csv
models/best_fraud_detection_model.pkl
```

The project also saves supporting visualizations in `reports/figures/` for review.

## Output Images

### Fraud Distribution

![Fraud Distribution](reports/figures/fraud_distribution.png)

### Transaction Amount by Fraud Label

![Transaction Amount by Fraud Label](reports/figures/amount_by_fraud.png)

### Transaction Hour Patterns

![Transaction Hour Patterns](reports/figures/transaction_hour_patterns.png)

### Correlation Heatmap

![Correlation Heatmap](reports/figures/correlation_heatmap.png)

### Logistic Regression Confusion Matrix

![Logistic Regression Confusion Matrix](reports/figures/logistic_regression_confusion_matrix.png)

### Logistic Regression ROC Curve

![Logistic Regression ROC Curve](reports/figures/logistic_regression_roc_curve.png)

### Decision Tree Confusion Matrix

![Decision Tree Confusion Matrix](reports/figures/decision_tree_confusion_matrix.png)

### Decision Tree ROC Curve

![Decision Tree ROC Curve](reports/figures/decision_tree_roc_curve.png)

### Random Forest Confusion Matrix

![Random Forest Confusion Matrix](reports/figures/random_forest_confusion_matrix.png)

### Random Forest ROC Curve

![Random Forest ROC Curve](reports/figures/random_forest_roc_curve.png)

### Random Forest Feature Importance

![Random Forest Feature Importance](reports/figures/random_forest_feature_importance.png)

## Results and Interpretation

The final ranking is saved in `reports/model_comparison.csv`. In fraud detection,
accuracy alone is not enough because legitimate transactions usually dominate the data.
The most useful metrics are:

- Recall: how many fraud cases the model catches.
- Precision: how many predicted fraud alerts are actually fraud.
- F1-Score: balance between precision and recall.
- ROC-AUC: ability to separate fraud from legitimate transactions across thresholds.

The best model can vary by dataset. On imbalanced fraud data, a simpler model may achieve
stronger recall, while a tree-based model may provide better interpretability through
feature importance. Use the saved comparison table and confusion matrices to choose the
model that fits the business goal.

## Conclusion

This project demonstrates a practical end-to-end fraud detection workflow for banking
transactions. It covers data cleaning, EDA, feature engineering, preprocessing, class
imbalance handling, model training, evaluation, and visualization. The structure is easy
to extend with real datasets, additional models, hyperparameter tuning, or model
explainability tools such as SHAP.
