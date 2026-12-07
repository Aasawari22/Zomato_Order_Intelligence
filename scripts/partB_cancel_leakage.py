
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------
# 1. Project paths and reproducibility
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

train_df = pd.read_csv(ROOT / "data" / "train.csv")
test_df = pd.read_csv(ROOT / "data" / "test.csv")

TARGET = "cancelled"

# Deliberately include two post-outcome leakage columns.
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "delivery_time_min",  # LEAKAGE
    "refund_issued",      # LEAKAGE
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET]

X_test = test_df[FEATURES].copy()
y_test = test_df[TARGET]

assert "delivery_time_min" in FEATURES
assert "refund_issued" in FEATURES
assert TARGET not in FEATURES


# ---------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
            ),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ]
)


# ---------------------------------------------------------
# 3. Plain logistic regression
# ---------------------------------------------------------
leaky_model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression()),
    ]
)

leaky_model.fit(X_train, y_train)


# ---------------------------------------------------------
# 4. Test ROC-AUC: reporting only
# ---------------------------------------------------------
test_probabilities = leaky_model.predict_proba(X_test)[:, 1]

test_roc_auc = roc_auc_score(
    y_test,
    test_probabilities,
)


# ---------------------------------------------------------
# 5. Display evidence and leakage audit
# ---------------------------------------------------------
print("=" * 65)
print("PART B - STAGE 2 - TASK 10: LEAKAGE DEMONSTRATION")
print("=" * 65)

print("\nModel: Plain Logistic Regression")
print("Features:", FEATURES)

print("\nTraining rows:", len(X_train))
print("Test rows:", len(X_test))

print("\nLEAKAGE COLUMNS INCLUDED")
print("-" * 40)
print("refund_issued")
print("delivery_time_min")

print("\nTEST ROC-AUC - REPORTING ONLY")
print("-" * 40)
print(f"Leaky model test ROC-AUC: {test_roc_auc:.6f}")

print("\nLEAKAGE EXPLANATION")
print("-" * 40)
print(
    "refund_issued is recorded after the order outcome, "
    "so it is unavailable when predicting cancellation at order time."
)
print(
    "delivery_time_min is the actual delivery duration, "
    "which is not known when the order is placed."
)

print("\nIMPORTANT")
print("-" * 40)
print(
    "This model is intentionally leaky and is used only "
    "to demonstrate target leakage."
)
print(
    "Both leakage columns must be excluded from every "
    "subsequent cancellation-risk model."
)

print("\nTask 10 leakage demonstration completed.")
