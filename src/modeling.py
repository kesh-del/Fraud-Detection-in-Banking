import joblib
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from preprocessing import build_preprocessor
from visualization import save_confusion_matrix, save_feature_importance, save_roc_curve


def get_models() -> dict:
    """Return baseline classification models for comparison."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_and_evaluate_models(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Train models with preprocessing and SMOTE, then save metrics and artifacts."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(X_train)
    models = get_models()
    results = []
    trained_models = {}

    for model_name, classifier in models.items():
        pipeline = ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("classifier", classifier),
            ]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-Score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_proba),
            }
        )

        save_confusion_matrix(pipeline, X_test, y_test, model_name)
        save_roc_curve(pipeline, X_test, y_test, model_name)
        trained_models[model_name] = pipeline

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    joblib.dump(best_model, MODELS_DIR / "best_fraud_detection_model.pkl")

    rf_pipeline = trained_models["Random Forest"]
    feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipeline.named_steps["classifier"].feature_importances_
    save_feature_importance(feature_names, importances)

    print("\nModel Comparison:")
    print(results_df.round(4).to_string(index=False))
    print(f"\nBest model saved: {best_model_name}")
    return results_df
