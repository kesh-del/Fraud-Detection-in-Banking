import pandas as pd

from config import PROCESSED_DATA_DIR, create_directories
from data_loader import load_dataset
from modeling import train_and_evaluate_models
from preprocessing import clean_data, engineer_features, split_features_target
from visualization import save_eda_plots


def main() -> None:
    """Run the full banking fraud detection machine learning pipeline."""
    create_directories()

    raw_df = load_dataset()
    cleaned_df = clean_data(raw_df)
    featured_df = engineer_features(cleaned_df)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    featured_df.to_csv(PROCESSED_DATA_DIR / "cleaned_featured_transactions.csv", index=False)

    save_eda_plots(featured_df)
    X, y = split_features_target(featured_df)
    results_df = train_and_evaluate_models(X, y)

    pd.set_option("display.max_columns", None)
    print("\nPipeline completed successfully.")
    print(f"Processed rows: {len(featured_df)}")
    print(f"Fraud rate: {y.mean():.2%}")
    print(f"Best ROC-AUC: {results_df.iloc[0]['ROC-AUC']:.4f}")


if __name__ == "__main__":
    main()
