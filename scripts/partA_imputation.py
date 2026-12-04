
import pandas as pd

from src.cleaning import impute_train_test

# ----------------------------------------
# 1. Load split datasets
# ----------------------------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("Original training rows:", len(train))
print("Original testing rows:", len(test))

# ----------------------------------------
# 2. Apply training-only imputation
# ----------------------------------------

train_imputed, test_imputed = impute_train_test(
    train,
    test
)

# ----------------------------------------
# 3. Verify dataset sizes
# ----------------------------------------

assert len(train_imputed) == 9568
assert len(test_imputed) == 2392

# ----------------------------------------
# 4. Verify zero missing values
# ----------------------------------------

assert train_imputed.isna().sum().sum() == 0
assert test_imputed.isna().sum().sum() == 0

print("\nFINAL MISSING VALUE CHECK")
print("Training missing values:",
      train_imputed.isna().sum().sum())

print("Testing missing values:",
      test_imputed.isna().sum().sum())

# ----------------------------------------
# 5. Save imputed datasets separately
# ----------------------------------------

train_imputed.to_csv(
    "data/train_imputed.csv",
    index=False
)

test_imputed.to_csv(
    "data/test_imputed.csv",
    index=False
)

print("\nIMPUTED DATASETS SAVED")
print("data/train_imputed.csv")
print("data/test_imputed.csv")

print("\nPART A IMPUTATION COMPLETED SUCCESSFULLY")
