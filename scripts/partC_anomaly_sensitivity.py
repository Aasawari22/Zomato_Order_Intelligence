
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

RANDOM_STATE = 42
CONTAMINATION_LEVELS = [0.005, 0.01, 0.02]


# 1. Load cleaned orders and combine train + test
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

orders = pd.concat([train, test], ignore_index=True)

assert len(orders) == 11960
assert orders["order_id"].is_unique

print("Combined cleaned orders:", len(orders))


# 2. Load known anomaly labels
truth = pd.read_csv(DATA_DIR / "anomaly_truth.csv")

assert truth["order_id"].is_unique
assert len(truth) == 120

unknown_ids = set(truth["order_id"]) - set(orders["order_id"])
assert not unknown_ids

y_true = (
    orders["order_id"]
    .isin(set(truth["order_id"]))
    .astype(int)
    .to_numpy()
)

assert int(y_true.sum()) == 120

print("Known abnormal orders:", int(y_true.sum()))


# 3. Median-impute the five numeric features
X_raw = orders[FEATURES].copy()

imputer = SimpleImputer(strategy="median")
X = imputer.fit_transform(X_raw)

assert X.shape == (11960, 5)
assert np.isfinite(X).all()

print("Median imputation completed.")
print("Remaining missing values:", int(np.isnan(X).sum()))


# 4. Evaluate each contamination level
results = []

for contamination in CONTAMINATION_LEVELS:

    model = IsolationForest(
        contamination=contamination,
        random_state=RANDOM_STATE,
    )

    predictions = model.fit_predict(X)

    # Isolation Forest: -1 means anomaly, 1 means normal
    y_pred = (predictions == -1).astype(int)

    flagged_count = int(y_pred.sum())
    true_positives = int(
        np.sum((y_true == 1) & (y_pred == 1))
    )

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    results.append({
        "Contamination": contamination,
        "Flagged_Count": flagged_count,
        "True_Positives": true_positives,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    })


# 5. Save and display sensitivity results
comparison = pd.DataFrame(results)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

output_path = (
    REPORTS_DIR / "partC_anomaly_sensitivity.csv"
)

comparison.to_csv(output_path, index=False)

print("\nISOLATION FOREST SENSITIVITY ANALYSIS")
print(comparison.to_string(index=False))

print("\nSaved:", output_path.relative_to(ROOT))
print("\nTask 4 sensitivity analysis completed.")
