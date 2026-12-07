
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from xgboost import XGBClassifier

from src.cancel_preprocessing import make_cancel_preprocessor
from src.features import build_features

from sklearn.base import BaseEstimator, TransformerMixin


# --------------------------------------------------
# 1. Project paths and dataset loading
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

TARGET = "cancelled"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET].astype(int)

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET].astype(int)

print("\nTASK 15 - SHAP EXPLAINABILITY")
print("=" * 70)

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))


# --------------------------------------------------
# 2. Training-only restaurant frequency builder
# --------------------------------------------------

class RestaurantFrequencyFeatureBuilder(
    BaseEstimator,
    TransformerMixin
):
    """
    Calculate restaurant frequencies from training data
    and reuse them for test data.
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


feature_builder = RestaurantFrequencyFeatureBuilder()

X_train_features = feature_builder.fit_transform(X_train)
X_test_features = feature_builder.transform(X_test)


# --------------------------------------------------
# 3. Full one-hot preprocessing for XGBoost
# --------------------------------------------------

preprocessor = make_cancel_preprocessor(
    freq_counts={},
    drop_first=False
).named_steps["preprocessing"]

X_train_processed = preprocessor.fit_transform(
    X_train_features
)

X_test_processed = preprocessor.transform(
    X_test_features
)

feature_names = preprocessor.get_feature_names_out()

X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_test_processed = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

print("\nPreprocessed training shape:", X_train_processed.shape)
print("Preprocessed test shape:", X_test_processed.shape)


# --------------------------------------------------
# 4. Calculate positive-class weight
# --------------------------------------------------

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

print(
    "\nXGBoost scale_pos_weight:",
    round(scale_pos_weight, 4)
)


# --------------------------------------------------
# 5. Fit XGBoost using Task 12 configuration
# --------------------------------------------------

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=1
)

print("\nFitting XGBoost...")

xgb_model.fit(
    X_train_processed,
    y_train
)

test_probabilities = xgb_model.predict_proba(
    X_test_processed
)[:, 1]

print("XGBoost training completed.")


# --------------------------------------------------
# 6. Calculate SHAP values using TreeExplainer
# --------------------------------------------------

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(xgb_model)

shap_values = explainer.shap_values(
    X_test_processed,
    check_additivity=False
)

base_values = np.asarray(
    explainer.expected_value
)

base_value = float(base_values.reshape(-1)[0])

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

assert shap_values.shape == X_test_processed.shape

print("SHAP calculation completed.")
print("SHAP matrix shape:", shap_values.shape)


# --------------------------------------------------
# 7. Global feature importance - top five
# --------------------------------------------------

mean_abs_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_abs_shap
})

importance_df = importance_df.sort_values(
    "mean_abs_shap",
    ascending=False
).reset_index(drop=True)

top_five = importance_df.head(5)

print("\nGLOBAL TOP FIVE FEATURES")
print("-" * 70)

print(
    top_five.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

top_five.to_csv(
    PROJECT_ROOT / "reports" / "partB_cancel_shap_top5.csv",
    index=False
)


# --------------------------------------------------
# 8. Select highest, median and lowest risk orders
# --------------------------------------------------

highest_idx = int(np.argmax(test_probabilities))

median_probability = np.median(test_probabilities)

median_idx = int(
    np.argmin(
        np.abs(test_probabilities - median_probability)
    )
)

lowest_idx = int(np.argmin(test_probabilities))

selected_orders = [
    ("Highest risk", highest_idx),
    ("Near-median risk", median_idx),
    ("Lowest risk", lowest_idx),
]


# --------------------------------------------------
# 9. Verify SHAP additivity and explain each order
# --------------------------------------------------

report_lines = []

report_lines.append("# Task 15 – SHAP Individual Order Explanations")
report_lines.append("")
report_lines.append(
    "SHAP contributions are expressed in XGBoost raw-margin "
    "(log-odds) units."
)
report_lines.append("")

print("\nINDIVIDUAL ORDER EXPLANATIONS")
print("=" * 70)

for risk_label, row_idx in selected_orders:

    row_shap = shap_values[row_idx]

    raw_margin = float(
        xgb_model.predict(
            X_test_processed.iloc[[row_idx]],
            output_margin=True
        )[0]
    )

    shap_sum = base_value + float(row_shap.sum())

    difference = abs(shap_sum - raw_margin)

    assert difference < 1e-4, (
        f"SHAP additivity failed for {risk_label}: "
        f"difference={difference}"
    )

    top_three_indices = np.argsort(
        np.abs(row_shap)
    )[::-1][:3]

    order_id = X_test.iloc[row_idx]["order_id"]
    probability = float(test_probabilities[row_idx])
    actual = int(y_test.iloc[row_idx])

    print(f"\n{risk_label.upper()}")
    print("-" * 60)

    print("Test row index:", row_idx)
    print("Order ID:", order_id)
    print("Actual cancellation:", actual)
    print("Predicted cancellation probability:", round(probability, 6))
    print("SHAP base value:", round(base_value, 6))
    print("XGBoost raw output:", round(raw_margin, 6))
    print("Base + all SHAP values:", round(shap_sum, 6))
    print("Additivity difference:", difference)

    report_lines.append(f"## {risk_label}")
    report_lines.append("")
    report_lines.append(f"- Test row index: {row_idx}")
    report_lines.append(f"- Order ID: {order_id}")
    report_lines.append(f"- Actual cancellation: {actual}")
    report_lines.append(
        f"- Predicted cancellation probability: {probability:.6f}"
    )
    report_lines.append(f"- SHAP base value: {base_value:.6f}")
    report_lines.append(f"- XGBoost raw output (log-odds): {raw_margin:.6f}")
    report_lines.append(
        f"- Base plus all SHAP values: {shap_sum:.6f}"
    )
    report_lines.append(
        f"- Additivity absolute difference: {difference:.10f}"
    )
    report_lines.append("")
    report_lines.append("Top three SHAP contributions:")
    report_lines.append("")
    report_lines.append("| Feature | SHAP contribution |")
    report_lines.append("|---|---:|")

    for feature_idx in top_three_indices:

        feature_name = feature_names[feature_idx]
        contribution = float(row_shap[feature_idx])

        print(
            f"{feature_name}: {contribution:+.6f}"
        )

        report_lines.append(
            f"| {feature_name} | {contribution:+.6f} |"
        )

    print("SHAP additivity verification: PASSED")

    report_lines.append("")
    report_lines.append(
        "Operational interpretation: Review the three largest "
        "feature contributions together with the predicted risk "
        "before deciding whether an operational cancellation "
        "intervention is appropriate."
    )
    report_lines.append("")


# --------------------------------------------------
# 10. Save individual SHAP explanations
# --------------------------------------------------

individual_report_path = (
    PROJECT_ROOT / "reports" / "partB_cancel_shap_details.md"
)

individual_report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print("\nSaved global top-five SHAP results.")
print("Saved individual SHAP explanations:")
print(individual_report_path)

print("\nTASK 15 COMPLETED.")
