
import pandas as pd
import numpy as np
from pathlib import Path

# ----------------------------------------
# 1. Load TRAINING data only
# ----------------------------------------

train = pd.read_csv("data/train_imputed.csv")

print("Training dataset shape:", train.shape)

assert len(train) == 9568

# ----------------------------------------
# 2. Skewness before and after log transform
# ----------------------------------------

skewness_results = []

columns_to_analyse = [
    "delivery_time_min",
    "order_value_inr"
]

for column in columns_to_analyse:

    original_skewness = train[column].skew()

    # log1p handles zero values safely
    log_values = np.log1p(train[column])

    transformed_skewness = log_values.skew()

    skewness_results.append({
        "Variable": column,
        "Skewness_before_log": original_skewness,
        "Skewness_after_log": transformed_skewness
    })

skewness_table = pd.DataFrame(skewness_results)

print("\nSKEWNESS BEFORE AND AFTER LOG TRANSFORMATION")
print(skewness_table.to_string(index=False))

# ----------------------------------------
# 3. Top three correlations with delivery time
# ----------------------------------------

numeric_df = train.select_dtypes(
    include="number"
)

correlation_matrix = numeric_df.corr()

delivery_correlations = (
    correlation_matrix["delivery_time_min"]
    .drop("delivery_time_min")
)

top_three_correlations = (
    delivery_correlations
    .sort_values(
        key=lambda values: values.abs(),
        ascending=False
    )
    .head(3)
)

correlation_table = pd.DataFrame({
    "Variable": top_three_correlations.index,
    "Correlation_with_delivery_time": (
        top_three_correlations.values
    )
})

print("\nTOP THREE CORRELATIONS WITH DELIVERY TIME")
print(correlation_table.to_string(index=False))

# ----------------------------------------
# 4. Data quality assessment
# ----------------------------------------

# Accuracy: identify rows with suspicious or invalid values
accuracy_defects = int(
    (
        (train["items"] < 1)
        | (train["distance_km"] <= 0)
        | (train["delivery_time_min"] <= 0)
    ).sum()
)

# Completeness: count rows that originally had missing values
# in the four columns, using the original training split.
raw_train = pd.read_csv(
    "data/train.csv",
    keep_default_na=True
)

completeness_defects = int(
    raw_train[
        ["distance_km", "prep_time_min", "rider_load", "weather"]
    ].isna().any(axis=1).sum()
)

# Consistency: check whether city values match the five allowed names
expected_cities = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}

consistency_defects = int(
    (~train["city"].isin(expected_cities)).sum()
)

# Timeliness: check timestamps outside the project date range
train["order_ts"] = pd.to_datetime(
    train["order_ts"],
    errors="coerce"
)

start_date = pd.Timestamp("2026-01-01 00:00:00")
end_date = pd.Timestamp("2026-04-30 23:59:00")

timeliness_defects = int(
    (
        (train["order_ts"] < start_date)
        | (train["order_ts"] > end_date)
        | (train["order_ts"].isna())
    ).sum()
)

data_quality_table = pd.DataFrame([
    {
        "Quality_dimension": "Accuracy",
        "Defect": "Invalid items, non-positive distance or delivery time",
        "Affected_rows": accuracy_defects,
        "Cleaning_step": "Cleaning Step 4 and validation"
    },
    {
        "Quality_dimension": "Completeness",
        "Defect": "Rows with missing values in four specified columns before imputation",
        "Affected_rows": completeness_defects,
        "Cleaning_step": "Training-only median and weather-mode imputation"
    },
    {
        "Quality_dimension": "Consistency",
        "Defect": "City values outside the five standard city names",
        "Affected_rows": consistency_defects,
        "Cleaning_step": "Cleaning Step 2: Standardise strings"
    },
    {
        "Quality_dimension": "Timeliness",
        "Defect": "Invalid or out-of-range order timestamps",
        "Affected_rows": timeliness_defects,
        "Cleaning_step": "Cleaning Step 3: Parse timestamps and validation"
    }
])

print("\nDATA QUALITY ASSESSMENT")
print(data_quality_table.to_string(index=False))

# ----------------------------------------
# 5. Save EDA tables
# ----------------------------------------

Path("reports").mkdir(parents=True, exist_ok=True)

skewness_table.to_csv(
    "reports/eda_skewness.csv",
    index=False
)

correlation_table.to_csv(
    "reports/eda_top_correlations.csv",
    index=False
)

data_quality_table.to_csv(
    "reports/eda_data_quality.csv",
    index=False
)

# ----------------------------------------
# 6. Save combined Markdown report
# ----------------------------------------

report = """# Part A – Exploratory Data Analysis

All EDA calculations below use the imputed training dataset only.

## 1. Skewness before and after log transformation

"""

report += skewness_table.to_markdown(index=False)

report += """

## 2. Top three correlations with delivery time

"""

report += correlation_table.to_markdown(index=False)

report += """

## 3. Data quality assessment

"""

report += data_quality_table.to_markdown(index=False)

Path("reports/partA_eda.md").write_text(
    report,
    encoding="utf-8"
)

print("\nEDA REPORTS SAVED")
print("reports/eda_skewness.csv")
print("reports/eda_top_correlations.csv")
print("reports/eda_data_quality.csv")
print("reports/partA_eda.md")

print("\nPART A TASK 7 EDA COMPLETED")
