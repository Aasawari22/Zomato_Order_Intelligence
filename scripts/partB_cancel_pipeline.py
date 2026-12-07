
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.cancel_features import RestaurantFrequencyFeatureBuilder
from src.cancel_preprocessing import make_cancel_preprocessor


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"

TARGET = "cancelled"


def main():
    print("Loading training data...")

    train_df = pd.read_csv(TRAIN_PATH)

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].astype(int)

    print(f"Training rows: {len(X_train)}")
    print(f"Training features before engineering: {X_train.shape[1]}")

    # Reuse the same preprocessing configuration as Task 12.
    preprocessing = make_cancel_preprocessor(
        freq_counts={},
        drop_first=True
    ).named_steps["preprocessing"]

    # The first step learns restaurant frequencies and calls build_features.
    pipeline = Pipeline([
        (
            "feature_engineering",
            RestaurantFrequencyFeatureBuilder()
        ),
        ("preprocessing", preprocessing),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    print("\nFitting final Logistic Regression pipeline...")
    pipeline.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)

    file_size_bytes = MODEL_PATH.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)

    print("\nFINAL PIPELINE SAVED")
    print(f"Path: {MODEL_PATH}")
    print(f"Size: {file_size_bytes:,} bytes")
    print(f"Size: {file_size_mb:.4f} MB")

    assert file_size_mb < 25, (
        "Pipeline exceeds the 25 MB requirement."
    )

    print("\nTask 16 pipeline size requirement: PASSED")


if __name__ == "__main__":
    main()
