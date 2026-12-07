
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from sklearn.pipeline import Pipeline

from src.cancel_preprocessing import make_cancel_preprocessor


# --------------------------------------------------
# 1. Load the Part A train and test datasets
# --------------------------------------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

target = "cancelled"

X_train = train.drop(columns=[target])
y_train = train[target]

X_test = test.drop(columns=[target])
y_test = test[target]

print("\nTASK 11 - LOGISTIC REGRESSION")
print("=" * 60)

print("Training rows:", len(train))
print("Test rows:", len(test))


# --------------------------------------------------
# 2. Calculate restaurant frequencies from training only
# --------------------------------------------------

freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)


# --------------------------------------------------
# 3. Helper to create the complete modelling pipeline
# --------------------------------------------------

def make_cancel_model(class_weight=None):

    preprocessing_steps = make_cancel_preprocessor(
        freq_counts
    ).steps

    return Pipeline(
        steps=preprocessing_steps + [
            (
                "model",
                LogisticRegression(
                    class_weight=class_weight
                ),
            )
        ]
    )


# --------------------------------------------------
# 4. Helper to calculate and verify classification metrics
# --------------------------------------------------

def evaluate_model(model, X, y, model_name):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    # Metrics calculated manually from the confusion matrix.
    manual_precision = tp / (tp + fp) if (tp + fp) else 0.0
    manual_recall = tp / (tp + fn) if (tp + fn) else 0.0

    manual_f1 = (
        2 * manual_precision * manual_recall
        / (manual_precision + manual_recall)
        if (manual_precision + manual_recall)
        else 0.0
    )

    # Metrics calculated using scikit-learn.
    library_precision = precision_score(
        y, predictions, zero_division=0
    )

    library_recall = recall_score(
        y, predictions, zero_division=0
    )

    library_f1 = f1_score(
        y, predictions, zero_division=0
    )

    # Required manual-versus-library checks.
    assert abs(manual_precision - library_precision) < 1e-9
    assert abs(manual_recall - library_recall) < 1e-9
    assert abs(manual_f1 - library_f1) < 1e-9

    roc_auc = roc_auc_score(y, probabilities)

    print(f"\n{model_name}")
    print("-" * 60)

    print("\nConfusion matrix:")
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    print(f"Precision: {library_precision:.4f}")
    print(f"Recall:    {library_recall:.4f}")
    print(f"F1-score:  {library_f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nManual metric verification:")
    print(f"Manual precision: {manual_precision:.4f}")
    print(f"Manual recall:    {manual_recall:.4f}")
    print(f"Manual F1-score:  {manual_f1:.4f}")
    print("All manual metric assertions passed.")

    return predictions, probabilities


# --------------------------------------------------
# 5. Default Logistic Regression
# --------------------------------------------------

default_model = make_cancel_model(
    class_weight=None
)

default_model.fit(X_train, y_train)

default_predictions, default_probabilities = evaluate_model(
    default_model,
    X_test,
    y_test,
    "DEFAULT LOGISTIC REGRESSION - TEST REPORTING"
)


# --------------------------------------------------
# 6. Balanced Logistic Regression
# --------------------------------------------------

balanced_model = make_cancel_model(
    class_weight="balanced"
)

balanced_model.fit(X_train, y_train)

balanced_predictions, balanced_probabilities = evaluate_model(
    balanced_model,
    X_test,
    y_test,
    "BALANCED LOGISTIC REGRESSION - TEST REPORTING"
)


# --------------------------------------------------
# 7. Show predictions and probabilities for five test orders
# --------------------------------------------------

five_orders = test[
    ["order_id", "cancelled"]
].head(5).copy()

five_orders["default_probability"] = default_probabilities[:5]
five_orders["default_prediction"] = default_predictions[:5]

five_orders["balanced_probability"] = balanced_probabilities[:5]
five_orders["balanced_prediction"] = balanced_predictions[:5]

print("\nFIVE TEST ORDER PREDICTIONS")
print("-" * 60)

print(
    five_orders.to_string(index=False)
)


# --------------------------------------------------
# 8. Save five-order prediction examples
# --------------------------------------------------

five_orders.to_csv(
    "reports/partB_cancel_five_predictions.csv",
    index=False
)

print("\nSaved:")
print("reports/partB_cancel_five_predictions.csv")

print("\nTASK 11 MODELLING COMPLETED.")
