import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from config import FIGURES_DIR, TARGET_COLUMN


sns.set_theme(style="whitegrid", palette="Set2")


def save_eda_plots(df: pd.DataFrame) -> None:
    """Create core EDA plots for fraud distribution and transaction behavior."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x=TARGET_COLUMN)
    ax.set_title("Fraud vs Legitimate Transactions")
    ax.set_xlabel("Is Fraud")
    ax.set_ylabel("Transaction Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fraud_distribution.png", dpi=150)
    plt.close()

    if "transaction_amount" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x=TARGET_COLUMN, y="transaction_amount", showfliers=False)
        plt.title("Transaction Amount by Fraud Label")
        plt.xlabel("Is Fraud")
        plt.ylabel("Transaction Amount")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "amount_by_fraud.png", dpi=150)
        plt.close()

    if "transaction_hour" in df.columns:
        plt.figure(figsize=(9, 5))
        sns.histplot(data=df, x="transaction_hour", hue=TARGET_COLUMN, multiple="stack", bins=24)
        plt.title("Transaction Hour Patterns")
        plt.xlabel("Hour of Day")
        plt.ylabel("Transaction Count")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "transaction_hour_patterns.png", dpi=150)
        plt.close()

    numeric_df = df.select_dtypes(include=["int64", "float64", "int32", "float32"])
    if TARGET_COLUMN in numeric_df.columns and len(numeric_df.columns) > 2:
        plt.figure(figsize=(10, 7))
        corr = numeric_df.corr(numeric_only=True)
        sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.3)
        plt.title("Numeric Feature Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
        plt.close()


def save_confusion_matrix(model, X_test, y_test, model_name: str) -> None:
    """Save a confusion matrix for one trained model."""
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap="Blues", values_format="d")
    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()
    file_name = model_name.lower().replace(" ", "_") + "_confusion_matrix.png"
    plt.savefig(FIGURES_DIR / file_name, dpi=150)
    plt.close()


def save_roc_curve(model, X_test, y_test, model_name: str) -> None:
    """Save an ROC curve when the model supports predicted probabilities."""
    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.title(f"{model_name} ROC Curve")
    plt.tight_layout()
    file_name = model_name.lower().replace(" ", "_") + "_roc_curve.png"
    plt.savefig(FIGURES_DIR / file_name, dpi=150)
    plt.close()


def save_feature_importance(feature_names, importances, top_n: int = 15) -> None:
    """Save a Random Forest feature importance chart."""
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(9, 6))
    sns.barplot(data=importance_df, x="importance", y="feature", hue="feature", palette="viridis", legend=False)
    plt.title(f"Top {top_n} Random Forest Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "random_forest_feature_importance.png", dpi=150)
    plt.close()
