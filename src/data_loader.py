import numpy as np
import pandas as pd

from config import RAW_DATA_DIR, SAMPLE_DATA_FILE, TARGET_COLUMN, create_directories


def generate_sample_banking_data(rows: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """Generate a practical imbalanced banking transaction dataset for demo use."""
    rng = np.random.default_rng(random_state)

    transaction_types = ["POS", "Online Transfer", "ATM Withdrawal", "Bill Payment", "Wire Transfer"]
    merchant_categories = ["Grocery", "Electronics", "Travel", "Fuel", "Restaurants", "Luxury", "Digital Goods"]
    device_types = ["Mobile", "Desktop", "ATM", "POS Terminal"]

    df = pd.DataFrame(
        {
            "transaction_id": np.arange(100000, 100000 + rows),
            "customer_id": rng.integers(1000, 1800, rows),
            "transaction_amount": rng.lognormal(mean=4.0, sigma=1.0, size=rows).round(2),
            "transaction_type": rng.choice(transaction_types, rows, p=[0.36, 0.25, 0.18, 0.15, 0.06]),
            "merchant_category": rng.choice(merchant_categories, rows),
            "account_age_days": rng.integers(15, 3650, rows),
            "transaction_hour": rng.integers(0, 24, rows),
            "customer_age": rng.integers(18, 75, rows),
            "balance_before": rng.lognormal(mean=8.0, sigma=0.8, size=rows).round(2),
            "device_type": rng.choice(device_types, rows, p=[0.45, 0.25, 0.12, 0.18]),
            "location_risk_score": rng.beta(a=2, b=8, size=rows).round(3),
            "previous_failed_transactions": rng.poisson(lam=0.35, size=rows),
        }
    )

    risk_score = (
        0.020
        + 0.090 * (df["transaction_amount"] > df["transaction_amount"].quantile(0.92))
        + 0.070 * df["transaction_type"].isin(["Wire Transfer", "Online Transfer"])
        + 0.070 * df["merchant_category"].isin(["Luxury", "Digital Goods", "Travel"])
        + 0.080 * df["transaction_hour"].between(0, 5)
        + 0.100 * (df["location_risk_score"] > 0.55)
        + 0.080 * (df["previous_failed_transactions"] >= 2)
        + 0.050 * (df["account_age_days"] < 90)
    )
    df[TARGET_COLUMN] = (rng.random(rows) < risk_score).astype(int)

    missing_columns = ["transaction_amount", "merchant_category", "balance_before", "device_type"]
    for column in missing_columns:
        missing_mask = rng.random(rows) < 0.025
        df.loc[missing_mask, column] = np.nan

    duplicates = df.sample(n=12, random_state=random_state)
    df = pd.concat([df, duplicates], ignore_index=True)
    return df


def load_dataset() -> pd.DataFrame:
    """Load the first CSV in data/raw, or create a sample dataset if none exists."""
    create_directories()
    csv_files = sorted(path for path in RAW_DATA_DIR.glob("*.csv") if path.name != SAMPLE_DATA_FILE.name)

    if csv_files:
        data_path = csv_files[0]
        print(f"Loading dataset: {data_path}")
        return pd.read_csv(data_path)

    if not SAMPLE_DATA_FILE.exists():
        print("No raw CSV found. Creating sample banking transaction dataset...")
        sample_df = generate_sample_banking_data()
        sample_df.to_csv(SAMPLE_DATA_FILE, index=False)

    print(f"Loading sample dataset: {SAMPLE_DATA_FILE}")
    return pd.read_csv(SAMPLE_DATA_FILE)
