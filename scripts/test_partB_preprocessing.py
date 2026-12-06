
import pandas as pd

from src.eta_preprocessing import (
    make_eta_preprocessor,
    check_linear_design_matrix,
)


# Load Part A training data only.
train = pd.read_csv("data/train.csv")

# Calculate restaurant frequency counts from training data only.
freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)

# Create the preprocessing pipeline.
preprocessor = make_eta_preprocessor(freq_counts)

# Verify the first pipeline step.
first_step = preprocessor.steps[0][1]

print("FIRST PIPELINE STEP:", first_step.func.__name__)

assert first_step.func.__name__ == "build_features"

# Verify linear design matrix and full column rank.
X_train = check_linear_design_matrix(
    preprocessor,
    train
)

print("\nPREPROCESSING TEST COMPLETED.")
print("Training matrix shape:", X_train.shape)
