
import hashlib
import joblib
import pandas as pd

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.eta_preprocessing import make_eta_preprocessor


# --------------------------------------------------
# 1. Load the Part A training data
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

print("Training rows:", len(train))


# --------------------------------------------------
# 2. Recreate the selected final Ridge pipeline
# --------------------------------------------------

best_alpha = 10.0

# Counts are calculated from all training data.
freq_counts = train["restaurant_id"].value_counts().to_dict()

preprocessor = make_eta_preprocessor(freq_counts)

final_pipeline = Pipeline(
    preprocessor.steps + [
        ("model", Ridge(alpha=best_alpha))
    ]
)


# --------------------------------------------------
# 3. Fit the complete pipeline on all training data
# --------------------------------------------------

print("\nFitting final ETA pipeline...")

final_pipeline.fit(X_train, y_train)


# --------------------------------------------------
# 4. Save the pipeline
# --------------------------------------------------

model_directory = Path("models")
model_directory.mkdir(exist_ok=True)

model_path = model_directory / "eta_pipeline.joblib"

joblib.dump(
    final_pipeline,
    model_path,
    compress=3
)

file_size_bytes = model_path.stat().st_size
file_size_mb = file_size_bytes / (1024 * 1024)

print("\nModel saved:", model_path)
print(f"Model file size: {file_size_mb:.4f} MB")
print(f"Model file size in bytes: {file_size_bytes}")

assert file_size_mb < 25, (
    "Model exceeds the 25 MB size requirement."
)


# --------------------------------------------------
# 5. Calculate SHA-256 hash of the saved model
# --------------------------------------------------

model_hash = hashlib.sha256(
    model_path.read_bytes()
).hexdigest()

print("\nModel SHA-256:")
print(model_hash)

assert len(model_hash) == 64


# --------------------------------------------------
# 6. Load the saved pipeline and test prediction
# --------------------------------------------------

# Only load model files created and trusted by this project.
loaded_pipeline = joblib.load(model_path)

test = pd.read_csv("data/test.csv")

X_test_sample = (
    test
    .drop(columns=["delivery_time_min"])
    .head(5)
)

sample_predictions = loaded_pipeline.predict(X_test_sample)

sample_results = pd.DataFrame({
    "order_id": X_test_sample["order_id"].values,
    "predicted_delivery_time_min": sample_predictions
})

print("\nPREDICTIONS FOR FIVE TEST ORDERS")
print(sample_results.to_string(index=False))

assert len(sample_predictions) == 5
assert all(pd.notna(sample_predictions))


# --------------------------------------------------
# 7. Confirm the saved pipeline structure
# --------------------------------------------------

first_step = loaded_pipeline.steps[0][0]

print("\nFirst pipeline step:", first_step)
print("Final model:", type(loaded_pipeline.named_steps["model"]).__name__)
print("Final Ridge alpha:", loaded_pipeline.named_steps["model"].alpha)

assert first_step == "feature_engineering"
assert loaded_pipeline.named_steps["model"].alpha == 10.0

print("\nTASK 8 ARTEFACT VALIDATION COMPLETED.")
