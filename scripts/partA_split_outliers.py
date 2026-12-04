
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers

# ----------------------------------------
# 1. Load raw data
# ----------------------------------------

df = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# ----------------------------------------
# 2. Apply all four cleaning steps
# ----------------------------------------

cleaned_df = clean_orders(df)

assert len(cleaned_df) == 11960

print("\nCleaned dataset rows:", len(cleaned_df))

# ----------------------------------------
# 3. Stratified train-test split
# ----------------------------------------

train, test = train_test_split(
    cleaned_df,
    test_size=0.20,
    random_state=42,
    stratify=cleaned_df["cancelled"]
)

train = train.copy()
test = test.copy()

print("\nTRAIN-TEST SPLIT")
print("Training rows:", len(train))
print("Testing rows:", len(test))

# Verify expected sizes
assert len(train) == 9568
assert len(test) == 2392

# Verify cancellation proportions
print("\nCancellation proportions:")
print("Full dataset:", cleaned_df["cancelled"].mean())
print("Training set:", train["cancelled"].mean())
print("Testing set:", test["cancelled"].mean())

# ----------------------------------------
# 4. Apply reusable outlier detection
#    IQR fences are calculated using TRAIN only
# ----------------------------------------

train, test = flag_outliers(train, test)

train_outliers = int(train["is_value_outlier"].sum())
test_outliers = int(test["is_value_outlier"].sum())

print("\nOUTLIER COUNTS")
print("Training outliers:", train_outliers)
print("Testing outliers:", test_outliers)

# ----------------------------------------
# 5. Save split datasets
# ----------------------------------------

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("\nDATASETS SAVED")
print("data/train.csv")
print("data/test.csv")

# ----------------------------------------
# 6. Final verification
# ----------------------------------------

assert "is_value_outlier" in train.columns
assert "is_value_outlier" in test.columns

assert len(train) + len(test) == len(cleaned_df)

assert set(train.index).isdisjoint(set(test.index))

print("\nPART A TASK 4 SPLIT AND OUTLIER FLAGGING COMPLETED")
