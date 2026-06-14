import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import TARGET_COLUMN


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, standardize column names, and validate the target column."""
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip().str.lower().str.replace(" ", "_")

    if "class" in cleaned.columns and TARGET_COLUMN not in cleaned.columns:
        cleaned = cleaned.rename(columns={"class": TARGET_COLUMN})

    if TARGET_COLUMN not in cleaned.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' was not found in the dataset.")

    cleaned = cleaned.drop_duplicates()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create fraud-relevant features from banking transaction behavior."""
    featured = df.copy()

    if {"transaction_amount", "balance_before"}.issubset(featured.columns):
        featured["amount_to_balance_ratio"] = featured["transaction_amount"] / (featured["balance_before"] + 1)

    if "transaction_amount" in featured.columns:
        featured["log_transaction_amount"] = featured["transaction_amount"].clip(lower=0).add(1).pow(0.5)

    if "transaction_hour" in featured.columns:
        featured["is_night_transaction"] = featured["transaction_hour"].between(0, 5).astype(int)

    if "location_risk_score" in featured.columns:
        featured["high_risk_location"] = (featured["location_risk_score"] >= 0.55).astype(int)

    return featured


def split_features_target(df: pd.DataFrame):
    """Separate model features from the fraud label."""
    columns_to_drop = [TARGET_COLUMN]
    for optional_id in ["transaction_id", "customer_id"]:
        if optional_id in df.columns:
            columns_to_drop.append(optional_id)

    X = df.drop(columns=columns_to_drop)
    y = df[TARGET_COLUMN]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing for numeric and categorical columns."""
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
