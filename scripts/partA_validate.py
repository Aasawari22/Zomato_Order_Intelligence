
import pandas as pd

from src.cleaning import clean_orders

# Load raw data using the exact project requirement
df = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# Apply all four cleaning steps
cleaned_df = clean_orders(df)

print("\n========== PART A TASK 3: ASSERTIONS ==========")

# 1. No duplicate rows
assert cleaned_df.duplicated().sum() == 0
print("PASS: No duplicate rows")

# 2. Exactly five city values
expected_cities = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}

actual_cities = set(cleaned_df["city"].unique())

assert actual_cities == expected_cities
print("PASS: Exactly five expected cities")

# 3. Every order must have at least one item
assert (cleaned_df["items"] >= 1).all()
print("PASS: All orders have at least one item")

# 4. Distance must be positive wherever present
valid_distances = cleaned_df["distance_km"].dropna()

assert (valid_distances > 0).all()
print("PASS: All available distances are positive")

# 5. Every timestamp must be parsed
assert cleaned_df["order_ts"].notna().all()

# Timestamp must be within the specified date range
start_date = pd.Timestamp("2026-01-01 00:00")
end_date = pd.Timestamp("2026-04-30 23:59")

assert cleaned_df["order_ts"].between(
    start_date, end_date, inclusive="both"
).all()

print("PASS: All timestamps are valid and within date range")

# 6. Order value must be numeric
assert pd.api.types.is_numeric_dtype(
    cleaned_df["order_value_inr"]
)

assert cleaned_df["order_value_inr"].notna().all()

print("PASS: Order values are numeric")

# Final row count
assert len(cleaned_df) == 11960

print("\n========== FINAL VALIDATION ==========")
print("Cleaned dataset rows:", len(cleaned_df))
print("Total columns:", len(cleaned_df.columns))
print("Duplicate rows:", cleaned_df.duplicated().sum())

print("\nALL PART A TASK 3 ASSERTIONS PASSED!")
