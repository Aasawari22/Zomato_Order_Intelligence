
from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    mean_squared_error,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

ETA_MODEL_PATH = PROJECT_ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = PROJECT_ROOT / "models" / "cancel_pipeline.joblib"

EXPECTED_COLUMNS = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "is_value_outlier",
]

EXPECTED_COLUMN_COUNT = 17
MINORITY_SHARE_THRESHOLD = 0.05
ETA_MINIMUM_RMSE_REDUCTION = 0.30


def print_gate_result(name, checks):
    """Print individual checks and return the combined verdict."""

    print(f"\n{name}")
    print("-" * 60)

    failures = []

    for description, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {description}: {detail}")

        if not passed:
            failures.append(description)

    if failures:
        print(f"{name} VERDICT: FAIL")
        return False

    print(f"{name} VERDICT: PASS")
    return True


def data_gate(train_path=TRAIN_PATH):
    """
    Validate training-data schema, target, feature variation,
    class balance and missing values after fitted pipeline imputation.
    """

    train = pd.read_csv(train_path)

    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)

    checks = []

    checks.append((
        "Expected column count",
        len(train.columns) == EXPECTED_COLUMN_COUNT,
        f"Observed {len(train.columns)}; expected {EXPECTED_COLUMN_COUNT}",
    ))

    checks.append((
        "Expected column names and order",
        train.columns.tolist() == EXPECTED_COLUMNS,
        "Schema matches the Part E training-data specification"
        if train.columns.tolist() == EXPECTED_COLUMNS
        else "Column names or order differ from the expected schema",
    ))

    target_valid = (
        "cancelled" in train.columns
        and set(train["cancelled"].dropna().unique()).issubset({0, 1})
        and train["cancelled"].notna().all()
    )

    checks.append((
        "Binary cancelled target",
        target_valid,
        "Target contains only 0 and 1"
        if target_valid
        else "Target is missing or contains values outside 0 and 1",
    ))

    if "cancelled" in train.columns and train["cancelled"].notna().all():
        target_share = train["cancelled"].value_counts(normalize=True)
        minority_share = float(target_share.min())
    else:
        minority_share = 0.0

    checks.append((
        "Minority-class share at least 5%",
        minority_share >= MINORITY_SHARE_THRESHOLD,
        f"Observed {minority_share:.4%}; required at least "
        f"{MINORITY_SHARE_THRESHOLD:.0%}",
    ))

    feature_columns = [
        column for column in train.columns
        if column != "cancelled"
    ]

    constant_columns = [
        column for column in feature_columns
        if train[column].nunique(dropna=False) <= 1
    ]

    checks.append((
        "No constant feature",
        len(constant_columns) == 0,
        "No constant columns found"
        if not constant_columns
        else f"Constant columns: {constant_columns}",
    ))

    # Check the output of both already-fitted preprocessing pipelines.
    # Do not fit or modify the pipelines using the release-gate data.
    try:
        eta_transformed = eta_pipeline[:-1].transform(train)
        cancel_transformed = cancel_pipeline[:-1].transform(train)

        eta_values = np.asarray(eta_transformed)
        cancel_values = np.asarray(cancel_transformed)

        eta_finite = bool(np.isfinite(eta_values).all())
        cancel_finite = bool(np.isfinite(cancel_values).all())

        checks.append((
            "ETA pipeline has no missing/non-finite transformed values",
            eta_finite,
            f"Transformed shape: {eta_values.shape}",
        ))

        checks.append((
            "Cancellation pipeline has no missing/non-finite transformed values",
            cancel_finite,
            f"Transformed shape: {cancel_values.shape}",
        ))

    except Exception as exc:
        checks.append((
            "Pipeline transformation and imputation",
            False,
            f"{type(exc).__name__}: {exc}",
        ))

    return print_gate_result("DATA GATE", checks)


def model_gate():
    """
    Independently evaluate the saved ETA and cancellation models
    on the held-out test dataset.
    """

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)

    checks = []

    # ETA model: compare against a mean-prediction baseline.
    y_eta = test["delivery_time_min"].to_numpy(dtype=float)
    eta_predictions = np.asarray(
        eta_pipeline.predict(test),
        dtype=float,
    )

    baseline_prediction = float(train["delivery_time_min"].mean())
    baseline_predictions = np.full(
        len(test),
        baseline_prediction,
    )

    baseline_rmse = float(np.sqrt(
        mean_squared_error(y_eta, baseline_predictions)
    ))

    eta_rmse = float(np.sqrt(
        mean_squared_error(y_eta, eta_predictions)
    ))

    rmse_reduction = (
        1 - eta_rmse / baseline_rmse
        if baseline_rmse > 0
        else float("-inf")
    )

    checks.append((
        "ETA RMSE at least 30% below baseline",
        rmse_reduction >= ETA_MINIMUM_RMSE_REDUCTION,
        f"Baseline RMSE={baseline_rmse:.4f}; "
        f"Model RMSE={eta_rmse:.4f}; "
        f"Reduction={rmse_reduction:.2%}",
    ))

    # Cancellation-risk model: evaluate average precision (PR-AUC).
    y_cancel = test["cancelled"].to_numpy(dtype=int)

    cancel_probabilities = np.asarray(
        cancel_pipeline.predict_proba(test)[:, 1],
        dtype=float,
    )

    positive_rate = float(np.mean(y_cancel))
    cancel_pr_auc = float(
        average_precision_score(y_cancel, cancel_probabilities)
    )

    required_pr_auc = 2 * positive_rate

    checks.append((
        "Cancellation PR-AUC at least twice the positive rate",
        cancel_pr_auc >= required_pr_auc,
        f"PR-AUC={cancel_pr_auc:.4f}; "
        f"Positive rate={positive_rate:.4f}; "
        f"Required PR-AUC={required_pr_auc:.4f}",
    ))

    checks.append((
        "Cancellation probabilities contain no NaN or infinity",
        bool(np.isfinite(cancel_probabilities).all()),
        f"Checked {len(cancel_probabilities)} probabilities",
    ))

    checks.append((
        "Cancellation probabilities within [0, 1]",
        bool(
            ((cancel_probabilities >= 0)
             & (cancel_probabilities <= 1)).all()
        ),
        "All probabilities are within the valid range",
    ))

    return print_gate_result("MODEL GATE", checks)


def output_gate():
    """Validate predictions produced by both saved models."""

    test = pd.read_csv(TEST_PATH)

    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)

    eta_predictions = np.asarray(
        eta_pipeline.predict(test),
        dtype=float,
    )

    cancel_labels = np.asarray(
        cancel_pipeline.predict(test)
    )

    checks = []

    checks.append((
        "All ETA predictions are positive",
        bool(
            np.isfinite(eta_predictions).all()
            and (eta_predictions > 0).all()
        ),
        f"Checked {len(eta_predictions)} ETA predictions",
    ))

    valid_labels = set(np.unique(cancel_labels)).issubset({0, 1})

    checks.append((
        "Cancellation labels contain only 0 and 1",
        valid_labels,
        f"Observed labels: {np.unique(cancel_labels).tolist()}",
    ))

    return print_gate_result("OUTPUT GATE", checks)


def main():
    parser = argparse.ArgumentParser(
        description="Run Part E release gates."
    )

    parser.add_argument(
        "--train-path",
        type=Path,
        default=TRAIN_PATH,
        help="Optional training CSV path for data-gate testing.",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("ZOMATO ORDER INTELLIGENCE - PART E RELEASE GATES")
    print("=" * 60)

    data_passed = data_gate(args.train_path)
    model_passed = model_gate()
    output_passed = output_gate()

    all_passed = (
        data_passed
        and model_passed
        and output_passed
    )

    print("\n" + "=" * 60)

    if all_passed:
        print("FINAL RELEASE VERDICT: PASS")
        print("All three release gates passed.")
        return 0

    print("FINAL RELEASE VERDICT: FAIL")
    print("One or more release gates failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
