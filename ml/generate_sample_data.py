"""Generate a realistic Kaggle-compatible credit card transaction dataset.

Columns match the Kaggle Credit Card Fraud Detection Dataset:
Time, V1..V28, Amount, Class (0 = Genuine, 1 = Fraudulent).
"""

import os
import numpy as np
import pandas as pd

from config import Config

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def generate_sample_dataset(
    output_path: str = Config.SAMPLE_DATASET_PATH,
    n_samples: int = 6000,
    fraud_ratio: float = 0.025,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create and save a synthetic Kaggle-schema credit card dataset."""
    rng = np.random.default_rng(random_state)
    n_fraud = max(50, int(n_samples * fraud_ratio))
    n_genuine = n_samples - n_fraud

    # Genuine transactions
    gen_time = np.sort(rng.uniform(0, 172800, size=n_genuine))
    gen_v = rng.normal(0.0, 1.0, size=(n_genuine, 28))
    gen_amount = np.round(np.clip(rng.exponential(scale=68.0, size=n_genuine), 0.5, 2500.0), 2)
    gen_df = pd.DataFrame(gen_v, columns=[f"V{i}" for i in range(1, 29)])
    gen_df.insert(0, "Time", np.round(gen_time, 1))
    gen_df["Amount"] = gen_amount
    gen_df["Class"] = 0

    # Fraudulent transactions with realistic PCA-feature shifts + partial overlap
    fraud_time = rng.uniform(0, 172800, size=n_fraud)
    fraud_v = rng.normal(0.0, 1.35, size=(n_fraud, 28))
    # Characteristic fraud shifts on key anonymized components (V1-V28 are 0-indexed here)
    fraud_v[:, 2] += rng.normal(-2.4, 1.1, size=n_fraud)   # V3
    fraud_v[:, 3] += rng.normal(2.6, 1.0, size=n_fraud)    # V4
    fraud_v[:, 9] += rng.normal(-2.8, 1.1, size=n_fraud)   # V10
    fraud_v[:, 10] += rng.normal(2.5, 1.0, size=n_fraud)   # V11
    fraud_v[:, 11] += rng.normal(-3.1, 1.2, size=n_fraud)  # V12
    fraud_v[:, 13] += rng.normal(-3.5, 1.2, size=n_fraud)  # V14
    fraud_v[:, 16] += rng.normal(-2.7, 1.2, size=n_fraud)  # V17

    fraud_amount = np.round(
        np.clip(rng.gamma(shape=1.6, scale=160.0, size=n_fraud), 1.0, 5000.0), 2
    )
    fraud_df = pd.DataFrame(fraud_v, columns=[f"V{i}" for i in range(1, 29)])
    fraud_df.insert(0, "Time", np.round(fraud_time, 1))
    fraud_df["Amount"] = fraud_amount
    fraud_df["Class"] = 1

    df = pd.concat([gen_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    dataframe = generate_sample_dataset()
    print(f"Generated sample dataset at {Config.SAMPLE_DATASET_PATH} with shape {dataframe.shape}")
    print(dataframe["Class"].value_counts())

