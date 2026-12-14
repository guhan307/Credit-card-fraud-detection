"""Train, evaluate, and save the Credit Card Fraud Detection ML model."""

import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import Config
from ml.generate_sample_data import FEATURE_COLUMNS, generate_sample_dataset


def load_dataset() -> tuple[pd.DataFrame, str]:
    """Load Kaggle creditcard.csv if available, otherwise generate/use sample data."""
    real_path = Config.get_real_dataset_path()
    if real_path:
        print(f"Loading Kaggle dataset from: {real_path}")
        df = pd.read_csv(real_path)
        return df, f"Kaggle Credit Card Fraud Dataset ({os.path.basename(real_path)})"

    if not os.path.exists(Config.SAMPLE_DATASET_PATH):
        print(f"Kaggle dataset not found. Generating sample dataset at: {Config.SAMPLE_DATASET_PATH}")
        df = generate_sample_dataset(Config.SAMPLE_DATASET_PATH)
    else:
        print(f"Loading sample dataset from: {Config.SAMPLE_DATASET_PATH}")
        df = pd.read_csv(Config.SAMPLE_DATASET_PATH)
    return df, "Sample Credit Card Dataset (Kaggle Schema)"


def validate_dataset_columns(df: pd.DataFrame) -> None:
    """Ensure a dataset CSV has all required Kaggle Credit Card Fraud columns."""
    expected_cols = FEATURE_COLUMNS + ["Class"]
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")


def clean_and_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, duplicates, and validate required schema."""
    validate_dataset_columns(df)
    expected_cols = FEATURE_COLUMNS + ["Class"]
    cleaned = df[expected_cols].copy()
    cleaned = cleaned.dropna().drop_duplicates().reset_index(drop=True)
    cleaned["Class"] = cleaned["Class"].astype(int)
    return cleaned


def oversample_minority_class(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    max_majority_samples: int = 25000,
) -> tuple[pd.DataFrame, pd.Series]:
    """Balance training classes cleanly (scales to full 284k-row Kaggle dataset)."""
    rng = np.random.default_rng(random_state)
    majority_idx = y_train[y_train == 0].index.to_numpy()
    minority_idx = y_train[y_train == 1].index.to_numpy()

    if len(minority_idx) == 0:
        return X_train, y_train

    if len(majority_idx) > max_majority_samples:
        majority_idx = rng.choice(majority_idx, size=max_majority_samples, replace=False)

    keep_idx = np.concatenate([majority_idx, minority_idx])
    X_base = X_train.loc[keep_idx].reset_index(drop=True)
    y_base = y_train.loc[keep_idx].reset_index(drop=True)

    n_majority = len(majority_idx)
    n_minority = len(minority_idx)
    if n_minority >= n_majority:
        return X_base, y_base

    needed = n_majority - n_minority
    sampled_idx = rng.choice(minority_idx, size=needed, replace=True)

    X_minority_synth = X_train.loc[sampled_idx].copy().reset_index(drop=True)
    # Add tiny Gaussian noise to avoid exact copies while preserving feature bounds
    feature_stds = X_train.std(axis=0).replace(0, 1.0)
    noise = rng.normal(0.0, 0.03, size=X_minority_synth.shape) * feature_stds.to_numpy()
    X_minority_synth = pd.DataFrame(
        X_minority_synth.to_numpy() + noise,
        columns=X_train.columns,
    )
    X_minority_synth["Time"] = np.clip(X_minority_synth["Time"], 0.0, None)
    X_minority_synth["Amount"] = np.clip(X_minority_synth["Amount"], 0.01, None)

    y_minority_synth = pd.Series(np.ones(needed, dtype=int))

    X_balanced = pd.concat([X_base, X_minority_synth], ignore_index=True)
    y_balanced = pd.concat([y_base, y_minority_synth], ignore_index=True)

    shuffle_order = rng.permutation(len(X_balanced))
    return (
        X_balanced.iloc[shuffle_order].reset_index(drop=True),
        y_balanced.iloc[shuffle_order].reset_index(drop=True),
    )


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }


def save_sample_test_cases(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Save verified Low, Medium, and High risk test cases for the frontend form."""
    probs = model.predict_proba(X_test)[:, 1]
    test_with_probs = X_test.copy()
    test_with_probs["_prob"] = probs
    test_with_probs["_true"] = y_test.values

    low_candidates = test_with_probs[test_with_probs["_prob"] < 0.15]
    high_candidates = test_with_probs[test_with_probs["_prob"] >= 0.80]
    med_candidates = test_with_probs[
        (test_with_probs["_prob"] >= Config.MEDIUM_RISK_THRESHOLD)
        & (test_with_probs["_prob"] < Config.HIGH_RISK_THRESHOLD)
    ]

    def row_to_features(row: pd.Series) -> dict:
        return {col: round(float(row[col]), 4) for col in FEATURE_COLUMNS}

    low_case = row_to_features(low_candidates.iloc[0]) if not low_candidates.empty else row_to_features(X_test.iloc[0])
    high_case = row_to_features(high_candidates.iloc[0]) if not high_candidates.empty else row_to_features(X_test.iloc[-1])

    if not med_candidates.empty:
        med_case = row_to_features(med_candidates.iloc[0])
    else:
        # Blend genuine and fraud features to create a borderline sample verified by the model
        blended = {}
        for alpha in np.linspace(0.25, 0.75, 11):
            candidate = {
                col: round(float((1 - alpha) * low_case[col] + alpha * high_case[col]), 4)
                for col in FEATURE_COLUMNS
            }
            p = float(model.predict_proba(pd.DataFrame([candidate])[FEATURE_COLUMNS])[0, 1])
            if Config.MEDIUM_RISK_THRESHOLD <= p < Config.HIGH_RISK_THRESHOLD:
                blended = candidate
                break
        med_case = blended if blended else {
            col: round(float(0.5 * low_case[col] + 0.5 * high_case[col]), 4)
            for col in FEATURE_COLUMNS
        }

    cases = {
        "genuine": {
            "label": "Genuine Retail Purchase",
            "description": "Typical low-risk everyday card transaction.",
            "features": low_case,
        },
        "medium": {
            "label": "Borderline Unusual Activity",
            "description": "Elevated anomaly score requiring closer verification.",
            "features": med_case,
        },
        "fraud": {
            "label": "Suspicious High-Risk Transaction",
            "description": "Strong fraud signature across key PCA components.",
            "features": high_case,
        },
    }

    os.makedirs(Config.DATA_DIR, exist_ok=True)
    with open(Config.SAMPLE_CASES_PATH, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2)
    print(f"Saved sample test cases to: {Config.SAMPLE_CASES_PATH}")


def train_and_save() -> dict:
    """Run the full ML workflow and save the best trained model."""
    raw_df, dataset_source = load_dataset()
    df = clean_and_preprocess(raw_df)

    X = df[FEATURE_COLUMNS]
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    X_train_bal, y_train_bal = oversample_minority_class(X_train, y_train, random_state=42)

    candidates = {
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=14,
                        min_samples_split=4,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    results = {}
    best_name = None
    best_f1 = -1.0
    best_model = None

    for name, pipeline in candidates.items():
        print(f"Training {name}...")
        pipeline.fit(X_train_bal, y_train_bal)
        metrics = evaluate_model(pipeline, X_test, y_test)
        results[name] = metrics
        print(
            f"  -> Precision: {metrics['precision']:.4f}, "
            f"Recall: {metrics['recall']:.4f}, "
            f"F1: {metrics['f1_score']:.4f}, "
            f"ROC-AUC: {metrics['roc_auc']:.4f}"
        )
        print(f"  -> Confusion Matrix: {metrics['confusion_matrix']}")

        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_name = name
            best_model = pipeline

    os.makedirs(Config.ML_DIR, exist_ok=True)
    bg_rows = min(100, len(X_train_bal))
    bg_scaled = best_model.named_steps["scaler"].transform(X_train_bal.iloc[:bg_rows])
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": FEATURE_COLUMNS,
            "background_scaled": bg_scaled,
            "sklearn_version": sklearn.__version__,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
        Config.MODEL_PATH,
    )
    print(f"\nSaved best model ({best_name}) to: {Config.MODEL_PATH}")

    summary = {
        "selected_model": best_name,
        "dataset_source": dataset_source,
        "total_rows": int(len(df)),
        "genuine_rows": int((y == 0).sum()),
        "fraud_rows": int((y == 1).sum()),
        "train_rows_before_balancing": int(len(X_train)),
        "train_rows_after_balancing": int(len(X_train_bal)),
        "test_rows": int(len(X_test)),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "models": results,
    }

    with open(Config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved evaluation metrics to: {Config.METRICS_PATH}")

    save_sample_test_cases(best_model, X_test, y_test)
    return summary


if __name__ == "__main__":
    train_and_save()

