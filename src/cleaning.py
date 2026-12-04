
import pandas as pd
from pathlib import Path


# Columns used to calculate missing cells in the audit table
MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

AUDIT_PATH = Path("reports/partA_data_audit.md")


def count_missing_cells(df):
    """Count missing cells in the four specified columns."""
    return int(df[MISSING_COLUMNS].isnull().sum().sum())


def append_audit_row(stage, rows, missing_cells,
                     train_outliers="-", test_outliers="-",
                     imputation_status="-"):
    """Append a result to the common Markdown audit table."""

    with AUDIT_PATH.open("a", encoding="utf-8") as file:
        file.write(
            f"| {stage} | {rows} | {missing_cells} | "
            f"{train_outliers} | {test_outliers} | "
            f"{imputation_status} |\n"
        )


def clean_orders(df):
    """
    Perform all four required cleaning steps:

    1. Remove exact duplicate rows.
    2. Standardise strings.
    3. Correct data types.
    4. Remove rows with zero items or non-positive distance.
    """

    df = df.copy()

    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    audit_rows = []

    # Record raw dataset counts
    audit_rows.append(
        ("Raw dataset", len(df), count_missing_cells(df))
    )

    # ------------------------------------------------
    # CLEANING STEP 1: Remove exact duplicate rows
    # ------------------------------------------------

    df = df.drop_duplicates(keep="first").copy()

    audit_rows.append(
        ("Cleaning Step 1: Remove exact duplicates",
         len(df), count_missing_cells(df))
    )

    # ------------------------------------------------
    # CLEANING STEP 2: Standardise strings
    # ------------------------------------------------

    string_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in string_columns:
        df[column] = df[column].str.strip()

    # Standardise city names
    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace(
        "Bangalore", "Bengaluru"
    )

    # Convert text NA into genuine missing values
    df["weather"] = df["weather"].replace(
        "NA", pd.NA
    )

    audit_rows.append(
        ("Cleaning Step 2: Standardise strings",
         len(df), count_missing_cells(df))
    )

    # ------------------------------------------------
    # CLEANING STEP 3: Correct data types
    # ------------------------------------------------

    # A. Convert order_value_inr into numeric values
    order_value_text = (
        df["order_value_inr"]
        .astype("string")
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df["order_value_inr"] = pd.to_numeric(
        order_value_text,
        errors="raise"
    )

    # B. Parse the two timestamp formats separately
    original_timestamps = df["order_ts"].astype("string")

    parsed_timestamps = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    # Identify year-first timestamps
    year_first_mask = original_timestamps.str.match(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$",
        na=False
    )

    # Identify day-first timestamps
    day_first_mask = original_timestamps.str.match(
        r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$",
        na=False
    )

    # Parse year-first timestamps explicitly
    parsed_timestamps.loc[year_first_mask] = pd.to_datetime(
        original_timestamps.loc[year_first_mask],
        format="%Y-%m-%d %H:%M",
        errors="raise"
    )

    # Parse day-first timestamps explicitly
    parsed_timestamps.loc[day_first_mask] = pd.to_datetime(
        original_timestamps.loc[day_first_mask],
        format="%d/%m/%Y %H:%M",
        errors="raise"
    )

    assert parsed_timestamps.notna().all(), (
        "Some order_ts values did not match either expected format."
    )

    df["order_ts"] = parsed_timestamps

    audit_rows.append(
        ("Cleaning Step 3: Correct data types",
         len(df), count_missing_cells(df))
    )

    # ------------------------------------------------
    # CLEANING STEP 4: Remove impossible values
    # ------------------------------------------------

    zero_item_rows = (df["items"] == 0).sum()

    non_positive_distance_rows = (
        (df["distance_km"] <= 0).sum()
    )

    print("\nImpossible values before removal:")
    print("Rows with items = 0:", int(zero_item_rows))
    print(
        "Rows with distance <= 0:",
        int(non_positive_distance_rows)
    )

    # Keep missing distances.
    # Remove rows where items are zero or distance is <= 0.
    valid_rows = (
        (df["items"] >= 1)
        & (
            df["distance_km"].isna()
            | (df["distance_km"] > 0)
        )
    )

    df = df.loc[valid_rows].copy()

    audit_rows.append(
        ("Cleaning Step 4: Remove impossible values",
         len(df), count_missing_cells(df))
    )

    print("\nAfter Cleaning Step 4:")
    print("Remaining rows:", len(df))
    print("Remaining missing cells:", count_missing_cells(df))
    print("Rows removed:", 12000 - len(df))

    # ------------------------------------------------
    # WRITE AUDIT REPORT
    # ------------------------------------------------

    report = """# Part A – Data Audit

## Cleaning, outlier and imputation log

| Stage | Rows | Missing cells | Train outliers | Test outliers | Imputation status |
|---|---:|---:|---:|---:|---|
"""

    for stage, rows, missing in audit_rows:
        report += (
            f"| {stage} | {rows} | {missing} "
            f"| - | - | - |\n"
        )

    AUDIT_PATH.write_text(report, encoding="utf-8")

    # ------------------------------------------------
    # PRINT RESULTS
    # ------------------------------------------------

    print("\nCLEANING RESULTS")

    for stage, rows, missing in audit_rows:
        print(
            f"{stage}: Rows = {rows}, "
            f"Missing cells = {missing}"
        )

    print("\nOrder value data type:")
    print(df["order_value_inr"].dtype)

    print("\nTimestamp data type:")
    print(df["order_ts"].dtype)

    print("\nFirst five converted order values:")
    print(df["order_value_inr"].head().tolist())

    print("\nFirst five converted timestamps:")
    print(df["order_ts"].head().tolist())

    print("\nTimestamp format counts:")
    print("Year-first:", int(year_first_mask.sum()))
    print("Day-first:", int(day_first_mask.sum()))

    return df


def flag_outliers(train, test):
    """
    Calculate IQR fences from training data only.
    Apply the same fences to training and testing data.
    Keep all flagged rows.
    """

    train = train.copy()
    test = test.copy()

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_fence)
        | (train["order_value_inr"] > upper_fence)
    ).astype("int64")

    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_fence)
        | (test["order_value_inr"] > upper_fence)
    ).astype("int64")

    train_count = int(train["is_value_outlier"].sum())
    test_count = int(test["is_value_outlier"].sum())

    print("\nTRAINING-ONLY IQR OUTLIER REPORT")
    print("Q1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower fence:", lower_fence)
    print("Upper fence:", upper_fence)
    print("Training outliers:", train_count)
    print("Testing outliers:", test_count)

    # Append outlier results to the same audit table
    missing_total = (
        count_missing_cells(train)
        + count_missing_cells(test)
    )

    append_audit_row(
        stage="Outlier detection",
        rows=f"{len(train)} train / {len(test)} test",
        missing_cells=missing_total,
        train_outliers=train_count,
        test_outliers=test_count
    )

    return train, test


def impute_train_test(train, test):
    """
    Impute missing values without data leakage.

    Numeric medians are calculated from training data only.
    Weather mode is calculated from training data only.
    The same values are applied to both datasets.
    """

    train = train.copy()
    test = test.copy()

    # --------------------------------------------
    # 1. Find numeric columns
    # --------------------------------------------

    numeric_columns = train.select_dtypes(
        include="number"
    ).columns.tolist()

    # Calculate medians using TRAINING data only
    numeric_medians = train[numeric_columns].median()

    print("\nTRAINING-ONLY NUMERIC MEDIANS")

    for column in numeric_columns:
        if train[column].isna().any() or test[column].isna().any():
            print(column, ":", numeric_medians[column])

    # Apply training medians to both datasets
    train[numeric_columns] = train[numeric_columns].fillna(
        numeric_medians
    )

    test[numeric_columns] = test[numeric_columns].fillna(
        numeric_medians
    )

    # --------------------------------------------
    # 2. Impute weather using training mode
    # --------------------------------------------

    weather_mode = train["weather"].mode(dropna=True).iloc[0]

    print("\nTRAINING-ONLY WEATHER MODE:", weather_mode)

    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    # --------------------------------------------
    # 3. Verify missing values
    # --------------------------------------------

    train_missing = int(train.isna().sum().sum())
    test_missing = int(test.isna().sum().sum())

    print("\nMISSING VALUES AFTER IMPUTATION")
    print("Training missing cells:", train_missing)
    print("Testing missing cells:", test_missing)

    assert train_missing == 0, (
        "Training data still contains missing values."
    )

    assert test_missing == 0, (
        "Testing data still contains missing values."
    )

    # --------------------------------------------
    # 4. Append imputation results to audit table
    # --------------------------------------------

    append_audit_row(
        stage="Imputation",
        rows=f"{len(train)} train / {len(test)} test",
        missing_cells=(
            f"train: {count_missing_cells(train)}, "
            f"test: {count_missing_cells(test)}"
        ),
        imputation_status=(
            f"Zero missing values; weather mode: {weather_mode}"
        )
    )

    print("\nIMPUTATION COMPLETED SUCCESSFULLY")

    return train, test
