
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
TEST_PATH = ROOT / "data" / "test.csv"

TARGET = "cancelled"


def main():
    print("Loading saved cancellation pipeline...")

    pipeline = joblib.load(MODEL_PATH)

    print("Pipeline loaded successfully.")

    test_df = pd.read_csv(TEST_PATH)

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].astype(int)

    # Use only five test orders for a quick inference check.
    X_sample = X_test.head(5)
    y_sample = y_test.head(5)

    predictions = pipeline.predict(X_sample)
    probabilities = pipeline.predict_proba(X_sample)[:, 1]

    assert len(predictions) == 5
    assert len(probabilities) == 5
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    results = pd.DataFrame({
        "actual_cancelled": y_sample.to_numpy(),
        "predicted_cancelled": predictions,
        "cancellation_probability": probabilities
    })

    print("\nFive sample predictions:")
    print(results.to_string(index=False))

    print("\nAll reload and prediction checks passed.")


if __name__ == "__main__":
    main()
