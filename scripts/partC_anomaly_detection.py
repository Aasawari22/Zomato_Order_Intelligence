
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
)


# ---------------------------------------------------------
# 1. Paths and configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

RANDOM_STATE = 42


# ---------------------------------------------------------
# 2. Load cleaned training and test data together
# ---------------------------------------------------------

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

orders = pd.concat(
    [train, test],
    ignore_index=True,
)

assert len(orders) == 11960
assert orders["order_id"].is_unique

print("Combined cleaned orders:", len(orders))


# ---------------------------------------------------------
# 3. Load anomaly ground truth
# ---------------------------------------------------------

truth = pd.read_csv(DATA_DIR / "anomaly_truth.csv")

assert truth["order_id"].is_unique
assert len(truth) == 120

unknown_ids = set(truth["order_id"]) - set(orders["order_id"])

assert not unknown_ids, (
    f"Ground-truth order IDs not found: {len(unknown_ids)}"
)

y_true = orders["order_id"].isin(
    set(truth["order_id"])
).astype(int).to_numpy()

assert int(y_true.sum()) == 120

print("Known abnormal orders:", int(y_true.sum()))


# ---------------------------------------------------------
# 4. Impute missing numeric values using the median
# ---------------------------------------------------------

X_raw = orders[NUMERIC_FEATURES].copy()

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X_raw)

assert X_imputed.shape == (11960, 5)
assert np.isfinite(X_imputed).all()

print("\nMedian imputation completed.")
print("Remaining missing values:", int(np.isnan(X_imputed).sum()))


# ---------------------------------------------------------
# 5. Metric calculation
# ---------------------------------------------------------

def calculate_metrics(method_name, y_true, y_pred):
    return {
        "Method": method_name,
        "Flagged_Count": int(y_pred.sum()),
        "True_Positives": int(
            np.sum((y_true == 1) & (y_pred == 1))
        ),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
    }


# ---------------------------------------------------------
# 6. Method A: Z-score rule on order value
# ---------------------------------------------------------

order_values = orders["order_value_inr"].astype(float)

mean_value = order_values.mean()
std_value = order_values.std(ddof=0)

assert std_value > 0

z_scores = (order_values - mean_value) / std_value

z_score_flags = (
    z_scores.abs() > 3
).astype(int).to_numpy()

z_result = calculate_metrics(
    "Z-score (|z| > 3)",
    y_true,
    z_score_flags,
)


# ---------------------------------------------------------
# 7. Method B: IQR rule on order value
# ---------------------------------------------------------

q1 = order_values.quantile(0.25)
q3 = order_values.quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

iqr_flags = (
    (order_values < lower_bound)
    | (order_values > upper_bound)
).astype(int).to_numpy()

iqr_result = calculate_metrics(
    "IQR (1.5 x IQR)",
    y_true,
    iqr_flags,
)


# ---------------------------------------------------------
# 8. Method C: Isolation Forest at contamination 0.01
# ---------------------------------------------------------

def run_isolation_forest(X, contamination):
    model = IsolationForest(
        contamination=contamination,
        random_state=RANDOM_STATE,
    )

    predictions = model.fit_predict(X)

    # Isolation Forest returns:
    #  1 = normal
    # -1 = anomaly
    flags = (predictions == -1).astype(int)

    return flags


iforest_flags = run_isolation_forest(
    X_imputed,
    contamination=0.01,
)

iforest_result = calculate_metrics(
    "Isolation Forest (0.01)",
    y_true,
    iforest_flags,
)


# ---------------------------------------------------------
# 9. Print and save the three-method comparison
# ---------------------------------------------------------

comparison = pd.DataFrame([
    z_result,
    iqr_result,
    iforest_result,
])

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

output_path = REPORTS_DIR / "partC_anomaly_comparison.csv"
comparison.to_csv(output_path, index=False)

print("\nTHREE-METHOD ANOMALY COMPARISON")
print(comparison.to_string(index=False))

print("\nIQR lower bound:", lower_bound)
print("IQR upper bound:", upper_bound)
print("Order-value mean:", mean_value)
print("Order-value standard deviation:", std_value)

print("\nSaved:", output_path.relative_to(ROOT))
print("\nTask 3 anomaly detection completed.")
