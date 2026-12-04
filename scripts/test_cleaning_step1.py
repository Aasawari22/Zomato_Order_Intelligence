
import pandas as pd

from src.cleaning import clean_orders, count_missing_cells

# Load raw data
df = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# Apply all four cleaning steps
cleaned_df = clean_orders(df)

# --------------------------------
# TEST STEP 1: Duplicate removal
# --------------------------------
assert len(df.drop_duplicates()) == 12000
assert cleaned_df.duplicated().sum() == 0

# --------------------------------
# TEST STEP 2: String standardisation
# --------------------------------
assert "Bangalore" not in cleaned_df["city"].unique()
assert cleaned_df["weather"].isna().sum() <= 240
assert cleaned_df["city"].str.strip().equals(
    cleaned_df["city"]
)

# --------------------------------
# TEST STEP 3: Correct data types
# --------------------------------
assert pd.api.types.is_numeric_dtype(
    cleaned_df["order_value_inr"]
)

assert pd.api.types.is_datetime64_any_dtype(
    cleaned_df["order_ts"]
)

assert cleaned_df["order_ts"].notna().all()

# --------------------------------
# TEST STEP 4: Impossible values
# --------------------------------
assert len(cleaned_df) == 11960

assert (cleaned_df["items"] >= 1).all()

assert (
    cleaned_df["distance_km"].dropna() >= 0
).all()

# Extreme baskets must remain
assert cleaned_df["items"].max() >= 25

# Missing values must not be imputed yet
assert cleaned_df["distance_km"].isna().sum() > 0

# --------------------------------
# FINAL MISSING VALUE CHECK
# --------------------------------
assert count_missing_cells(cleaned_df) == 1437

print("\nALL FOUR CLEANING STEPS VERIFIED SUCCESSFULLY")

print("Final cleaned rows:", len(cleaned_df))
print("Remaining missing cells:",
      count_missing_cells(cleaned_df))
print("Remaining duplicates:",
      cleaned_df.duplicated().sum())
