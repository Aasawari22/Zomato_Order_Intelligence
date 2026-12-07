
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------
# 1. Project paths
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"


# ---------------------------------------------------------
# 2. Load the Part A datasets
# ---------------------------------------------------------
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

TARGET = "cancelled"

assert TARGET in train_df.columns
assert TARGET in test_df.columns

y_train = train_df[TARGET]
y_test = test_df[TARGET]


# ---------------------------------------------------------
# 3. Define the positive and negative classes
# ---------------------------------------------------------
NEGATIVE_CLASS = 0
POSITIVE_CLASS = 1

assert set(y_train.unique()).issubset({0, 1})
assert set(y_test.unique()).issubset({0, 1})

train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()

train_positive_rate = (y_train == POSITIVE_CLASS).mean()
test_positive_rate = (y_test == POSITIVE_CLASS).mean()


# ---------------------------------------------------------
# 4. Never-cancelled dummy baseline
# ---------------------------------------------------------
train_dummy_predictions = [NEGATIVE_CLASS] * len(y_train)
test_dummy_predictions = [NEGATIVE_CLASS] * len(y_test)

train_dummy_accuracy = accuracy_score(
    y_train, train_dummy_predictions
)

test_dummy_accuracy = accuracy_score(
    y_test, test_dummy_predictions
)


# ---------------------------------------------------------
# 5. Display Task 9 results
# ---------------------------------------------------------
print("=" * 65)
print("PART B - STAGE 2 - TASK 9: CANCELLATION BASELINE")
print("=" * 65)

print("\nPositive class: cancelled = 1")
print("Negative class: cancelled = 0")

print("\nTRAINING SET")
print("-" * 40)
print(f"Total orders: {len(y_train)}")
print(f"Not cancelled (0): {train_counts.get(0, 0)}")
print(f"Cancelled (1): {train_counts.get(1, 0)}")
print(f"Cancellation rate: {train_positive_rate:.4%}")
print(f"Never-cancelled dummy accuracy: {train_dummy_accuracy:.4%}")
print(f"No-skill PR-AUC baseline: {train_positive_rate:.4f}")

print("\nTEST SET - BASELINE REPORTING ONLY")
print("-" * 40)
print(f"Total orders: {len(y_test)}")
print(f"Not cancelled (0): {test_counts.get(0, 0)}")
print(f"Cancelled (1): {test_counts.get(1, 0)}")
print(f"Cancellation rate: {test_positive_rate:.4%}")
print(f"Never-cancelled dummy accuracy: {test_dummy_accuracy:.4%}")
print(f"No-skill PR-AUC baseline: {test_positive_rate:.4f}")

print("\nINTERPRETATION")
print("-" * 40)
print(
    "Accuracy is misleading because the majority class dominates; "
    "a model predicting no cancellations can achieve high accuracy "
    "without identifying any cancelled orders."
)
print(
    "PR-AUC is preferred as a headline metric because it evaluates "
    "the precision-recall trade-off for the minority cancellation "
    "class and can reveal whether the model identifies cancellations."
)

print("\nTask 9 baseline calculations completed.")

