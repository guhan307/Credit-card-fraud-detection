"""Generate example CSV files for testing the Batch CSV Transaction Upload feature.

Rows come from the real Kaggle dataset's held-out TEST split (the same split used in
train_model.py), so the model has never seen them and the results are honest.
Each file keeps the true "Class" column (0 = genuine, 1 = fraud) so you can compare
it with the app's predictions; the app ignores this column during upload.

Run:  python ml/generate_batch_examples.py
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import Config
from ml.generate_sample_data import FEATURE_COLUMNS
from ml.train_model import clean_and_preprocess, load_dataset

OUT_DIR = os.path.join(Config.DATA_DIR, "batch_upload_examples")


def _with_ids(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Add a unique transaction_id column in front of the features."""
    out = df[FEATURE_COLUMNS + ["Class"]].reset_index(drop=True).copy()
    out.insert(0, "transaction_id", [f"{prefix}-{i:04d}" for i in range(1, len(out) + 1)])
    return out


def main() -> None:
    raw_df, source = load_dataset()
    df = clean_and_preprocess(raw_df)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURE_COLUMNS], df["Class"], test_size=0.20, stratify=df["Class"], random_state=42
    )
    test = X_test.copy()
    test["Class"] = y_test.values
    genuine = test[test["Class"] == 0]
    fraud = test[test["Class"] == 1]
    rng = np.random.default_rng(7)

    def pick(frame: pd.DataFrame, n: int) -> pd.DataFrame:
        return frame.iloc[rng.choice(len(frame), size=n, replace=False)]

    def shuffle(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.iloc[rng.permutation(len(frame))]

    os.makedirs(OUT_DIR, exist_ok=True)
    files = {}

    # 1. Only genuine everyday purchases -> expect (almost) no alerts
    files["01_all_genuine_25_rows.csv"] = _with_ids(pick(genuine, 25), "EX1-GEN")

    # 2. Realistic mix like a day of card traffic (~2% fraud)
    files["02_realistic_mix_100_rows.csv"] = _with_ids(
        shuffle(pd.concat([pick(genuine, 98), pick(fraud, 2)])), "EX2-MIX"
    )

    # 3. Suspicious batch dominated by fraud -> many alerts + admin email
    files["03_high_fraud_40_rows.csv"] = _with_ids(
        shuffle(pd.concat([pick(fraud, 30), pick(genuine, 10)])), "EX3-FRD"
    )

    # 4. No transaction_id column -> app auto-generates IDs (can be uploaded repeatedly)
    files["04_no_transaction_id_30_rows.csv"] = shuffle(
        pd.concat([pick(genuine, 25), pick(fraud, 5)])
    )[FEATURE_COLUMNS + ["Class"]].reset_index(drop=True)

    # 5. Large batch at the 2,000-row upload limit
    n_fraud = min(40, len(fraud))
    files["05_large_batch_2000_rows.csv"] = _with_ids(
        shuffle(pd.concat([pick(genuine, Config.MAX_BATCH_PREDICT_ROWS - n_fraud), pick(fraud, n_fraud)])),
        "EX5-BIG",
    )

    # 6. High-value transactions (amount >= $500) -> checks large-amount behaviour
    high_val = test[test["Amount"] >= 500]
    hv_fraud = high_val[high_val["Class"] == 1]
    hv_gen = high_val[high_val["Class"] == 0]
    files["06_high_value_50_rows.csv"] = _with_ids(
        shuffle(pd.concat([pick(hv_gen, 50 - min(8, len(hv_fraud))), pick(hv_fraud, min(8, len(hv_fraud)))])),
        "EX6-HVL",
    )

    for name, frame in files.items():
        path = os.path.join(OUT_DIR, name)
        frame.to_csv(path, index=False, float_format="%.6f")
        print(f"{name}: {len(frame)} rows ({int(frame['Class'].sum())} actual fraud)")
    print(f"\nSource: {source}\nSaved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
