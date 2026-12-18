
"""Part E Task 6: cancellation-model fairness audit by city."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "test.csv"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
CSV_OUTPUT = ROOT / "reports" / "partE_task6_fairness_by_city.csv"
MD_OUTPUT = ROOT / "reports" / "partE_task6_fairness.md"


def safe_rate(numerator, denominator):
    """Return NaN when a rate has no valid denominator."""
    return numerator / denominator if denominator else np.nan


def main():
    test = pd.read_csv(TEST_PATH)

    with open(THRESHOLD_PATH, encoding="utf-8") as file:
        threshold_config = json.load(file)

    threshold = float(threshold_config["threshold"])
    model = joblib.load(MODEL_PATH)

    actual = test["cancelled"].astype(int).to_numpy()
    probabilities = model.predict_proba(test)[:, 1]
    predicted = (probabilities >= threshold).astype(int)

    if len(actual) != len(predicted):
        raise AssertionError("Actual and predicted lengths differ.")

    if not np.isfinite(probabilities).all():
        raise AssertionError("Non-finite prediction probabilities found.")

    if not set(np.unique(actual)).issubset({0, 1}):
        raise AssertionError("Actual target is not binary.")

    results = []

    for city in sorted(test["city"].dropna().unique()):
        mask = test["city"].eq(city).to_numpy()

        y_true = actual[mask]
        y_pred = predicted[mask]

        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())

        total = len(y_true)
        actual_positive = tp + fn
        actual_negative = tn + fp
        predicted_positive = tp + fp

        results.append({
            "city": city,
            "orders": total,
            "actual_cancellations": actual_positive,
            "predicted_cancellations": predicted_positive,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "selection_rate": safe_rate(predicted_positive, total),
            "TPR": safe_rate(tp, actual_positive),
            "FPR": safe_rate(fp, actual_negative),
            "precision": safe_rate(tp, predicted_positive),
        })

    result = pd.DataFrame(results)

    # Group fairness differences use the range across city-level rates.
    dp_difference = (
        result["selection_rate"].max()
        - result["selection_rate"].min()
    )

    valid_tpr = result["TPR"].dropna()
    eo_difference = (
        valid_tpr.max() - valid_tpr.min()
        if len(valid_tpr) >= 2 else np.nan
    )

    min_selection = result["selection_rate"].min()
    max_selection = result["selection_rate"].max()

    selection_ratio = (
        min_selection / max_selection
        if max_selection > 0 else np.nan
    )

    result["selection_ratio_min_over_max"] = selection_ratio
    result["selection_ratio_below_0_80"] = (
        selection_ratio < 0.80
        if np.isfinite(selection_ratio) else False
    )

    CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(CSV_OUTPUT, index=False)

    display_columns = [
        "city", "orders", "actual_cancellations",
        "predicted_cancellations", "TP", "FP", "TN", "FN",
        "selection_rate", "TPR", "FPR", "precision",
    ]

    lines = [
        "# Part E Task 6 — Cancellation Model Fairness Audit",
        "",
        f"- Model: {threshold_config['selected_model']}",
        f"- Decision threshold: {threshold:.2f}",
        "- Evaluation data: held-out test set (`data/test.csv`)",
        f"- Total test orders: {len(test)}",
        f"- Actual cancellations: {int(actual.sum())}",
        f"- Predicted cancellations: {int(predicted.sum())}",
        "",
        "## Metrics by city",
        "",
        result[display_columns].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Group fairness comparisons",
        "",
        f"- Demographic parity difference: {dp_difference:.4f}",
        f"- Equal-opportunity difference: {eo_difference:.4f}",
        f"- Selection ratio (minimum / maximum): {selection_ratio:.4f}",
        f"- Selection ratio below 0.80: {selection_ratio < 0.80}",
        "",
        "## Interpretation notes",
        "",
        "- Selection rate is the share of orders predicted as cancellations.",
        "- TPR is calculated among actual cancellations.",
        "- FPR is calculated among orders that did not cancel.",
        "- Precision is calculated among predicted cancellations.",
        "- Demographic parity difference is the range of city selection rates.",
        "- Equal-opportunity difference is the range of city TPR values.",
        "- City-level metrics must be interpreted with their support counts.",
        "- Small numbers of actual cancellations can make TPR estimates unstable.",
        "- These are group-level comparisons, not proof of discrimination or causation.",
        "- The 0.80 selection-ratio rule is a screening flag, not a definitive legal test.",
        "",
    ]

    MD_OUTPUT.write_text("\n".join(lines), encoding="utf-8")

    print("FAIRNESS AUDIT COMPLETED")
    print(f"Model: {threshold_config['selected_model']}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Test orders: {len(test)}")
    print(f"Actual cancellations: {int(actual.sum())}")
    print(f"Predicted cancellations: {int(predicted.sum())}")
    print()
    print(result[display_columns].to_string(index=False))
    print()
    print(f"Demographic parity difference: {dp_difference:.4f}")
    print(f"Equal-opportunity difference: {eo_difference:.4f}")
    print(f"Selection ratio: {selection_ratio:.4f}")
    print(f"Selection ratio below 0.80: {selection_ratio < 0.80}")
    print()
    print(f"CSV saved: {CSV_OUTPUT.relative_to(ROOT)}")
    print(f"Markdown saved: {MD_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
