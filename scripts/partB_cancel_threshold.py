
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
)

from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.base import BaseEstimator, TransformerMixin

from src.cancel_preprocessing import make_cancel_preprocessor
from src.features import build_features


# --------------------------------------------------
# 1. Project paths and business costs
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

THRESHOLD_PATH = PROJECT_ROOT / "models" / "cancel_threshold.json"

FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15

TARGET = "cancelled"


# --------------------------------------------------
# 2. Load training and test datasets
# --------------------------------------------------

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET].astype(int)

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET].astype(int)

print("\nTASK 14 - COST-SENSITIVE THRESHOLD OPTIMIZATION")
print("=" * 70)

print("Training rows:", len(train))
print("Test rows:", len(test))


# --------------------------------------------------
# 3. Restaurant frequency builder
# --------------------------------------------------

class RestaurantFrequencyFeatureBuilder(
    BaseEstimator,
    TransformerMixin
):
    """
    Calculate restaurant frequencies using only
    the data passed to fit().
    """

    def fit(self, X, y=None):
        self.freq_counts_ = (
            X["restaurant_id"]
            .value_counts()
            .to_dict()
        )
        return self

    def transform(self, X):
        return build_features(
            X,
            freq_counts=self.freq_counts_
        )


# --------------------------------------------------
# 4. Create the selected Logistic Regression pipeline
# --------------------------------------------------

column_preprocessor = (
    make_cancel_preprocessor(
        {},
        drop_first=True
    )
    .named_steps["preprocessing"]
)

model_pipeline = ImbPipeline(
    steps=[
        (
            "feature_engineering",
            RestaurantFrequencyFeatureBuilder()
        ),
        ("preprocessing", column_preprocessor),
        (
            "model",
            LogisticRegression()
        ),
    ]
)


# --------------------------------------------------
# 5. Generate out-of-fold training probabilities
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

shared_splits = list(
    cv.split(X_train, y_train)
)

print("\nGenerating five-fold out-of-fold probabilities...")

oof_probabilities = cross_val_predict(
    model_pipeline,
    X_train,
    y_train,
    cv=shared_splits,
    method="predict_proba",
    n_jobs=1
)[:, 1]

assert len(oof_probabilities) == len(y_train)
assert np.isfinite(oof_probabilities).all()

print("OOF predictions generated:", len(oof_probabilities))


# --------------------------------------------------
# 6. Define business cost calculation
# --------------------------------------------------

def calculate_business_cost(y_true, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost_inr": int(total_cost),
        "cost_per_1000": float(cost_per_1000),
    }


# --------------------------------------------------
# 7. Sweep thresholds from 0.05 to 0.95
# --------------------------------------------------

thresholds = np.round(
    np.arange(0.05, 0.951, 0.01),
    2
)

threshold_results = []

for threshold in thresholds:

    result = calculate_business_cost(
        y_train,
        oof_probabilities,
        threshold
    )

    threshold_results.append(result)


threshold_results_df = pd.DataFrame(
    threshold_results
)

best_index = threshold_results_df[
    "cost_per_1000"
].idxmin()

best_result = threshold_results_df.loc[
    best_index
]

best_threshold = float(
    best_result["threshold"]
)

print("\nTHRESHOLD OPTIMIZATION RESULTS")
print("-" * 70)

print("Thresholds evaluated:", len(thresholds))
print("Threshold range: 0.05 to 0.95")
print("Threshold step: 0.01")

print("\nSelected threshold:", best_threshold)

print(
    "Minimum OOF cost per 1,000 orders:",
    round(best_result["cost_per_1000"], 2)
)


# --------------------------------------------------
# 8. Fit final model on the complete training dataset
# --------------------------------------------------

print("\nFitting final Logistic Regression pipeline...")

model_pipeline.fit(
    X_train,
    y_train
)

test_probabilities = model_pipeline.predict_proba(
    X_test
)[:, 1]


# --------------------------------------------------
# 9. Evaluate fixed threshold and default threshold
# --------------------------------------------------

def evaluate_threshold(y_true, probabilities, threshold):

    result = calculate_business_cost(
        y_true,
        probabilities,
        threshold
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    result["precision"] = float(precision)
    result["recall"] = float(recall)

    return result


chosen_test_result = evaluate_threshold(
    y_test,
    test_probabilities,
    best_threshold
)

default_test_result = evaluate_threshold(
    y_test,
    test_probabilities,
    0.50
)


# --------------------------------------------------
# 10. Display test-set results
# --------------------------------------------------

print("\nFINAL TEST-SET EVALUATION")
print("=" * 70)

for label, result in [
    ("OPTIMIZED THRESHOLD", chosen_test_result),
    ("DEFAULT THRESHOLD 0.50", default_test_result),
]:

    print(f"\n{label}")
    print("-" * 50)

    print("Threshold:", result["threshold"])

    print(
        "Confusion matrix [TN, FP, FN, TP]:",
        [
            result["tn"],
            result["fp"],
            result["fn"],
            result["tp"],
        ]
    )

    print("Precision:", round(result["precision"], 4))
    print("Recall:", round(result["recall"], 4))

    print(
        "Cost per 1,000 orders (INR):",
        round(result["cost_per_1000"], 2)
    )


# --------------------------------------------------
# 11. Save the selected threshold
# --------------------------------------------------

threshold_data = {
    "selected_model": "Logistic Regression",
    "threshold": best_threshold,
    "selection_method": "Five-fold out-of-fold training probabilities",
    "cv_n_splits": 5,
    "cv_shuffle": True,
    "cv_random_state": 42,
    "threshold_min": 0.05,
    "threshold_max": 0.95,
    "threshold_step": 0.01,
    "false_negative_cost_inr": FALSE_NEGATIVE_COST,
    "false_positive_cost_inr": FALSE_POSITIVE_COST,
    "minimum_oof_cost_per_1000_inr": float(
        best_result["cost_per_1000"]
    ),
}

THRESHOLD_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(THRESHOLD_PATH, "w", encoding="utf-8") as file:
    json.dump(
        threshold_data,
        file,
        indent=4
    )

print("\nSaved threshold configuration:")
print(THRESHOLD_PATH)

print("\nTASK 14 COMPLETED.")
