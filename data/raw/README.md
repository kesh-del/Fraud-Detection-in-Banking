# Raw Dataset

Place a banking transaction fraud CSV file in this folder.

Expected target column:

- `is_fraud`: `1` for fraudulent transactions and `0` for legitimate transactions.

The project can run without an external file. If no CSV is found, `src/data_loader.py`
creates a realistic sample banking transaction dataset for demonstration and learning.

Recommended public dataset option:

- Kaggle: Credit Card Fraud Detection by Machine Learning Group - ULB
  - Target column in the Kaggle file is `Class`; rename it to `is_fraud`, or update
    `TARGET_COLUMN` in `src/config.py`.
