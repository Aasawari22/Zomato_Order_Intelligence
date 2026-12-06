
import hashlib
import json
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.pipeline import Pipeline

from src.eta_preprocessing import make_eta_preprocessor


# --------------------------------------------------
# 1. Load the experiment log and confirm selection
# --------------------------------------------------

log_path = Path("experiments/experiment_log.csv")
log = pd.read_csv(log_path)

assert len(log) == 28, "Expected exactly 28 candidate experiment rows."
assert "FINAL" not in log["run_id"].values, (
    "A FINAL row already exists. Do not evaluate the test set again."
)

selected = log.loc[log["run_id"] == "RIDGE_GRID_06"].iloc[0]

assert selected["model"] == "Ridge"

best_alpha = json.loads(selected["params_json"])["model__alpha"]
validation_rmse = float(selected["val_rmse"])

print("Selected model:", selected["model"])
print("Selected run:", selected["run_id"])
print("Selected alpha:", best_alpha)
print("Previously recorded validation RMSE:", validation_rmse)


# --------------------------------------------------
# 2. Load the complete Part A train and test datasets
# --------------------------------------------------

train_path = Path("data/train.csv")

train = pd.read_csv(train_path)
test = pd.read_csv("data/test.csv")

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

X_test = test.drop(columns=["delivery_time_min"])
y_test = test["delivery_time_min"]

print("\nFull training rows:", len(train))
print("Test rows:", len(test))


# --------------------------------------------------
# 3. Verify the training data hash
# --------------------------------------------------

data_version = hashlib.sha256(
    train_path.read_bytes()
).hexdigest()

assert data_version == selected["data_version"]

print("\nTraining data SHA-256 verified:", data_version)


# --------------------------------------------------
# 4. Build the final Ridge pipeline
# --------------------------------------------------

# Frequency counts are now calculated from all Part A
# training rows because the final model is being refitted.

freq_counts = train["restaurant_id"].value_counts().to_dict()

preprocessor = make_eta_preprocessor(freq_counts)

final_pipeline = Pipeline(
    preprocessor.steps + [
        ("model", Ridge(alpha=best_alpha))
    ]
)


# --------------------------------------------------
# 5. Refit on the complete training set
# --------------------------------------------------

print("\nFitting selected Ridge model on all training rows...")

final_pipeline.fit(X_train, y_train)


# --------------------------------------------------
# 6. Perform the one-time test evaluation
# --------------------------------------------------

print("\nEvaluating final model on the test set...")

test_predictions = final_pipeline.predict(X_test)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_r2 = r2_score(
    y_test,
    test_predictions
)

baseline_rmse = 14.7496
required_rmse = baseline_rmse * 0.70

reduction_percent = (
    (baseline_rmse - test_rmse) / baseline_rmse
) * 100

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print(f"Baseline test RMSE: {baseline_rmse:.4f} minutes")
print(f"Required maximum RMSE: {required_rmse:.4f} minutes")
print(f"Final Ridge test RMSE: {test_rmse:.4f} minutes")
print(f"Final Ridge test MAE: {test_mae:.4f} minutes")
print(f"Final Ridge test R-squared: {test_r2:.4f}")
print(f"RMSE reduction: {reduction_percent:.2f}%")

if test_rmse <= required_rmse:
    print("30% RMSE reduction criterion: PASSED")
else:
    print("30% RMSE reduction criterion: NOT MET")


# --------------------------------------------------
# 7. Append exactly one FINAL row to the experiment log
# --------------------------------------------------

final_row = {
    "run_id": "FINAL",
    "model": "Ridge",
    "data_version": data_version,
    "params_json": json.dumps(
        {"model__alpha": best_alpha},
        sort_keys=True
    ),
    "cv_rmse_mean": selected["cv_rmse_mean"],
    "cv_rmse_std": selected["cv_rmse_std"],
    "val_rmse": validation_rmse,
    "test_rmse": test_rmse,
    "test_mae": test_mae,
    "test_r2": test_r2,
    "notes": (
        "Selected by fixed ETA validation RMSE; "
        "validation score recorded before refitting on all training rows; "
        "final test evaluation performed once"
    )
}

updated_log = pd.concat(
    [log, pd.DataFrame([final_row])],
    ignore_index=True
)

updated_log.to_csv(log_path, index=False)


# --------------------------------------------------
# 8. Validate experiment log acceptance conditions
# --------------------------------------------------

check_log = pd.read_csv(log_path)

assert len(check_log) == 29
assert (check_log["run_id"] == "FINAL").sum() == 1

non_final = check_log[check_log["run_id"] != "FINAL"]
final = check_log[check_log["run_id"] == "FINAL"].iloc[0]

assert non_final[
    ["test_rmse", "test_mae", "test_r2"]
].isna().all().all()

assert final[
    ["test_rmse", "test_mae", "test_r2"]
].notna().all()

assert check_log["data_version"].nunique() == 1
assert check_log["data_version"].str.len().eq(64).all()

print("\nEXPERIMENT LOG VALIDATION PASSED")
print("Total rows:", len(check_log))
print("FINAL rows:", (check_log["run_id"] == "FINAL").sum())
print("Non-FINAL rows with test metrics:",
      non_final[["test_rmse", "test_mae", "test_r2"]].notna().any(axis=1).sum())

print("\nUpdated file: experiments/experiment_log.csv")
