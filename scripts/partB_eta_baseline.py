
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


# 1. Load the Part A datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# 2. Select the target column
target = "delivery_time_min"

y_train = train[target]
y_test = test[target]

# 3. Baseline prediction:
# Use the training-set mean for every test order
baseline_prediction = np.full(
    shape=len(test),
    fill_value=y_train.mean()
)

# 4. Calculate baseline RMSE on the test set
baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_prediction)
)

# 5. Calculate the required 30% improvement target
required_rmse = baseline_rmse * 0.70

# 6. Display results
print("PART B - TASK 1: ETA BASELINE")
print("-" * 40)

print(f"Training rows: {len(train)}")
print(f"Test rows: {len(test)}")
print(f"Training mean delivery time: {y_train.mean():.4f} minutes")
print(f"Baseline test RMSE: {baseline_rmse:.4f} minutes")

print("\nSUCCESS CRITERION")
print(
    "Final model must achieve test RMSE <= "
    f"{required_rmse:.4f} minutes"
)
print("This represents at least a 30% reduction.")

# 7. Basic validation
assert len(baseline_prediction) == len(test)
assert np.isfinite(baseline_rmse)
assert baseline_rmse > 0

print("\nBaseline calculation completed successfully.")
