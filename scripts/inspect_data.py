
import pandas as pd

# Load raw data using the loading rule from your project brief
df = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# 1. Dataset shape
print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. Column names
print("\n========== COLUMN NAMES ==========")
for column in df.columns:
    print(column)

# 3. First five rows
print("\n========== FIRST 5 ROWS ==========")
print(df.head().to_string())

# 4. Data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# 5. Missing values in each column
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 6. Total missing cells
print("\nTotal missing cells:", df.isnull().sum().sum())

# 7. Duplicate rows
print("\n========== DUPLICATE ROWS ==========")
print("Exact duplicate rows:", df.duplicated().sum())

# 8. Unique order IDs
print("\n========== UNIQUE ORDER IDs ==========")
print("Unique order IDs:", df["order_id"].nunique())

# 9. Cancellation counts
print("\n========== CANCELLATION COUNTS ==========")
print(df["cancelled"].value_counts(dropna=False))

# 10. Cancellation percentage
print("\n========== CANCELLATION RATE ==========")
print(df["cancelled"].mean() * 100, "%")

# 11. Weather values
print("\n========== WEATHER VALUES ==========")
print(df["weather"].value_counts(dropna=False))

print("\n========== INSPECTION COMPLETED ==========")
