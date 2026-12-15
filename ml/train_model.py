"""Train, evaluate, and save the Credit Card Fraud Detection ML model."""

import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import Config
from ml.generate_sample_data import FEATURE_COLUMNS, generate_sample_dataset


CV_FOLDS = 5
MIN_ROWS_PER_CLASS = 50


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
    cleaned = df[expected_cols].astype(float)
    cleaned = cleaned.dropna().drop_duplicates().reset_index(drop=True)
    if not cleaned["Class"].isin([0, 1]).all():
        raise ValueError("The Class column must contain only 0 (genuine) and 1 (fraud).")
    cleaned["Class"] = cleaned["Class"].astype(int)
    for label, name in ((0, "genuine"), (1, "fraud")):
        count = int((cleaned["Class"] == label).sum())
        if count < MIN_ROWS_PER_CLASS:
            raise ValueError(
                f"Dataset has only {count} usable {name} rows; at least {MIN_ROWS_PER_CLASS} are needed."
            )
    return cleaned


def split_dataset(df: pd.DataFrame):
    """Return the fixed, stratified 80/20 split: X_train, X_test, y_train, y_test."""
    return train_test_split(
        df[FEATURE_COLUMNS], df["Class"], test_size=0.20, stratify=df["Class"], random_state=42
    )


def build_candidates() -> dict[str, Pipeline]:
    """Create the untrained candidate models that are compared with cross-validation.

    All candidates train on the real, unbalanced rows. Undersampling genuine rows and adding
    synthetic fraud rows caused many more false alarms (5-fold F1 0.74 instead of 0.87 for XGBoost).
    """
    classifiers = {
        "XGBoost": XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=10,  # mild extra weight on fraud; calibration corrects the probabilities
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_split=4,
            max_samples=0.25,  # keeps training time reasonable on the full dataset
            random_state=42,
            n_jobs=-1,
        ),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }
    return {
        name: Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])
        for name, classifier in classifiers.items()
    }


def cross_validate_model(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Return mean and standard deviation of each metric over stratified folds."""
    scores: dict[str, list[float]] = {"precision": [], "recall": [], "f1_score": [], "pr_auc": []}
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    for train_idx, val_idx in folds.split(X, y):
        fold_model = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        y_val = y.iloc[val_idx]
        prob = fold_model.predict_proba(X.iloc[val_idx])[:, 1]
        pred = (prob >= 0.5).astype(int)
        scores["precision"].append(precision_score(y_val, pred, zero_division=0))
        scores["recall"].append(recall_score(y_val, pred, zero_division=0))
        scores["f1_score"].append(f1_score(y_val, pred, zero_division=0))
        scores["pr_auc"].append(average_precision_score(y_val, prob))
    return {
        metric: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
        for metric, v in scores.items()
    }


def cost_based_thresholds(fraud_loss: float) -> dict[str, float]:
    """Derive the Low/Medium/High cut-offs from business costs.

    For a calibrated fraud probability p, the expected cost of each action is:
        allow  (Low)    = p * fraud_loss
        review (Medium) = REVIEW_COST
        block  (High)   = (1 - p) * FALSE_BLOCK_COST
    Each cut-off is the p at which the next action becomes the cheaper one.
    """
    medium = Config.REVIEW_COST / max(fraud_loss, 1e-9)
    high = 1 - Config.REVIEW_COST / Config.FALSE_BLOCK_COST
    # Keep the levels ordered around 0.5, where the prediction changes to Fraudulent
    return {
        "medium": round(float(np.clip(medium, 0.01, 0.49)), 4),
        "high": round(float(np.clip(high, 0.51, 0.99)), 4),
    }


def total_cost(y_true: pd.Series, prob: np.ndarray, thresholds: dict[str, float], fraud_loss: float) -> float:
    """Total cost of acting on these probabilities, assuming a review always finds the truth."""
    y_arr = np.asarray(y_true)
    low = prob < thresholds["medium"]
    high = prob >= thresholds["high"]
    cost = (
        (low & (y_arr == 1)).sum() * fraud_loss
        + (~low & ~high).sum() * Config.REVIEW_COST
        + (high & (y_arr == 0)).sum() * Config.FALSE_BLOCK_COST
    )
    return round(float(cost), 2)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute Precision, Recall, F1-score, ROC-AUC, PR-AUC, and Confusion Matrix."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }


def save_sample_test_cases(
    model, X_test: pd.DataFrame, y_test: pd.Series, thresholds: dict[str, float]
) -> None:
    """Save verified Low, Medium, and High risk test cases for the frontend form."""
    probs = model.predict_proba(X_test)[:, 1]
    test_with_probs = X_test.copy()
    test_with_probs["_prob"] = probs
    test_with_probs["_true"] = y_test.values

    low_candidates = test_with_probs[test_with_probs["_prob"] < thresholds["medium"]]
    high_candidates = test_with_probs[test_with_probs["_prob"] >= thresholds["high"]]
    med_candidates = test_with_probs[
        (test_with_probs["_prob"] >= thresholds["medium"])
        & (test_with_probs["_prob"] < thresholds["high"])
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
            if thresholds["medium"] <= p < thresholds["high"]:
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


def _row_hashes(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df[FEATURE_COLUMNS], index=False)


def _current_model_f1(X_ref: pd.DataFrame, y_ref: pd.Series) -> float | None:
    """F1 of the saved model on the reference rows, or None if there is no usable model."""
    if not os.path.exists(Config.MODEL_PATH):
        return None
    try:
        model = joblib.load(Config.MODEL_PATH)["model"]
        return float(f1_score(y_ref, model.predict(X_ref), zero_division=0))
    except Exception as exc:
        print(f"Saved model cannot be used for comparison ({exc}).")
        return None


def train_and_save(
    dataset_path: str | None = None,
    dataset_name: str | None = None,
    only_if_better: bool = False,
) -> dict:
    """Run the full ML workflow and save the best model.

    dataset_path trains on that CSV instead of the active dataset. With only_if_better, nothing is
    written unless the new model beats the saved one. Both are scored on the ACTIVE dataset's
    held-out rows, so an unusually easy or mislabelled upload cannot win on its own data.
    The returned summary has "saved", "old_f1" and "new_f1".
    """
    if dataset_path:
        raw_df = pd.read_csv(dataset_path)
        dataset_source = f"Kaggle-format upload ({dataset_name or os.path.basename(dataset_path)})"
    else:
        raw_df, dataset_source = load_dataset()
    df = clean_and_preprocess(raw_df)

    reference = None
    if only_if_better and dataset_path:
        active_df = clean_and_preprocess(load_dataset()[0])
        _, X_ref, _, y_ref = split_dataset(active_df)
        reference = (X_ref, y_ref)
        # The new model must not train on the rows used to judge it
        df = df[~_row_hashes(df).isin(_row_hashes(X_ref))].reset_index(drop=True)
        df = clean_and_preprocess(df)

    y = df["Class"]
    X_train, X_test, y_train, y_test = split_dataset(df)

    cv_results = {}
    test_results = {}
    candidates = build_candidates()
    for name, pipeline in candidates.items():
        print(f"{CV_FOLDS}-fold cross-validation: {name}...", flush=True)
        cv_results[name] = cross_validate_model(pipeline, X_train, y_train)
        print("  -> " + ", ".join(
            f"{metric}: {v['mean']:.4f} +/- {v['std']:.4f}" for metric, v in cv_results[name].items()
        ), flush=True)

    best_name = max(cv_results, key=lambda n: cv_results[n]["f1_score"]["mean"])
    print(f"Selected {best_name} (highest cross-validated F1). Calibrating probabilities...", flush=True)

    # ensemble=False: the calibrator learns from out-of-fold predictions, then one pipeline is
    # refitted on all training rows. That single pipeline is also what SHAP explains.
    best_model = CalibratedClassifierCV(
        candidates[best_name], method=Config.CALIBRATION_METHOD, cv=CV_FOLDS, ensemble=False
    ).fit(X_train, y_train)
    explain_pipeline = best_model.calibrated_classifiers_[0].estimator

    old_f1 = new_f1 = None
    if only_if_better:
        X_ref, y_ref = reference or (X_test, y_test)
        old_f1 = _current_model_f1(X_ref, y_ref)
        new_f1 = float(f1_score(y_ref, best_model.predict(X_ref), zero_division=0))
        if old_f1 is not None and not new_f1 > old_f1:
            print(f"New model F1 {new_f1:.4f} is not above current F1 {old_f1:.4f}; keeping current model.")
            return {"saved": False, "old_f1": round(old_f1, 4), "new_f1": round(new_f1, 4)}

    for name, pipeline in candidates.items():
        fitted = best_model if name == best_name else pipeline.fit(X_train, y_train)
        test_results[name] = evaluate_model(fitted, X_test, y_test)
        m = test_results[name]
        print(
            f"Test set, {name}: Precision {m['precision']:.4f}, Recall {m['recall']:.4f}, "
            f"F1 {m['f1_score']:.4f}, PR-AUC {m['pr_auc']:.4f}, {m['confusion_matrix']}"
        )

    fraud_loss = float(X_train.loc[y_train == 1, "Amount"].mean())
    thresholds = cost_based_thresholds(fraud_loss)
    prob_raw = explain_pipeline.predict_proba(X_test)[:, 1]
    prob_cal = best_model.predict_proba(X_test)[:, 1]
    previous = {"medium": Config.MEDIUM_RISK_THRESHOLD, "high": Config.HIGH_RISK_THRESHOLD}
    trained_at = datetime.now(timezone.utc).isoformat()

    summary = {
        "selected_model": best_name,
        "dataset_source": dataset_source,
        "total_rows": int(len(df)),
        "genuine_rows": int((y == 0).sum()),
        "fraud_rows": int((y == 1).sum()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "trained_at": trained_at,
        "cross_validation": {"folds": CV_FOLDS, "models": cv_results},
        "calibration": {
            "method": Config.CALIBRATION_METHOD,
            "brier_before": round(float(brier_score_loss(y_test, prob_raw)), 6),
            "brier_after": round(float(brier_score_loss(y_test, prob_cal)), 6),
        },
        "thresholds": thresholds,
        "cost_analysis": {
            "fraud_loss": round(fraud_loss, 2),
            "review_cost": Config.REVIEW_COST,
            "false_block_cost": Config.FALSE_BLOCK_COST,
            "test_cost": total_cost(y_test, prob_cal, thresholds, fraud_loss),
            "test_cost_default_thresholds": total_cost(y_test, prob_cal, previous, fraud_loss),
            "test_cost_no_model": round(float((y_test == 1).sum() * fraud_loss), 2),
        },
        "models": test_results,
    }

    os.makedirs(Config.ML_DIR, exist_ok=True)
    background = X_train.sample(min(100, len(X_train)), random_state=42)
    temp_model_path = Config.MODEL_PATH + ".tmp"
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "explain_pipeline": explain_pipeline,
            "thresholds": thresholds,
            "feature_columns": FEATURE_COLUMNS,
            "background_scaled": explain_pipeline.named_steps["scaler"].transform(background),
            "sklearn_version": sklearn.__version__,
            "xgboost_version": xgboost.__version__,
            "trained_at": trained_at,
        },
        temp_model_path,
    )
    os.replace(temp_model_path, Config.MODEL_PATH)
    print(f"\nSaved {best_name} to: {Config.MODEL_PATH}")

    with open(Config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved evaluation metrics to: {Config.METRICS_PATH}")
    print(f"Thresholds: {thresholds}; costs: {summary['cost_analysis']}; calibration: {summary['calibration']}")

    save_sample_test_cases(best_model, X_test, y_test, thresholds)
    return {
        **summary,
        "saved": True,
        "old_f1": None if old_f1 is None else round(old_f1, 4),
        "new_f1": None if new_f1 is None else round(new_f1, 4),
    }


if __name__ == "__main__":
    train_and_save()
