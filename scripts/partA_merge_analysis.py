
import pandas as pd
from pathlib import Path

# ----------------------------------------
# 1. Load imputed training data and lookup files
# ----------------------------------------

train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

print("TRAINING DATA:", train.shape)
print("RESTAURANTS DATA:", restaurants.shape)
print("CUSTOMERS DATA:", customers.shape)

# ----------------------------------------
# 2. Merge orders with restaurants
# ----------------------------------------

merged_df = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant",
    suffixes=("", "_restaurant")
)

print("\nRESTAURANT MERGE CHECK")
print(merged_df["_merge_restaurant"].value_counts())

# Every order must have a matching restaurant
assert (merged_df["_merge_restaurant"] == "both").all(), (
    "Some orders do not have a matching restaurant."
)

# ----------------------------------------
# 3. Merge result with customers
# ----------------------------------------

merged_df = merged_df.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer",
    suffixes=("", "_customer")
)

print("\nCUSTOMER MERGE CHECK")
print(merged_df["_merge_customer"].value_counts())

# Every order must have a matching customer
assert (merged_df["_merge_customer"] == "both").all(), (
    "Some orders do not have a matching customer."
)

# ----------------------------------------
# 4. Verify merged dataset
# ----------------------------------------

assert len(merged_df) == len(train)

assert not merged_df["_merge_restaurant"].eq("left_only").any()
assert not merged_df["_merge_customer"].eq("left_only").any()

print("\nMERGE COMPLETED SUCCESSFULLY")
print("Training rows:", len(train))
print("Merged rows:", len(merged_df))

# ----------------------------------------
# 5. Mean delivery time, order count and
#    cancellation rate by city and weather
# ----------------------------------------

city_weather_summary = (
    merged_df
    .groupby(["city", "weather"], as_index=False)
    .agg(
        mean_delivery_time_min=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    )
)

# Convert cancellation rate into percentage
city_weather_summary["cancellation_rate"] = (
    city_weather_summary["cancellation_rate"] * 100
)

print("\nCITY AND WEATHER DELIVERY SUMMARY")
print(city_weather_summary.to_string(index=False))

# ----------------------------------------
# 6. Percentage of deliveries taking
#    more than 60 minutes in each city
# ----------------------------------------

merged_df["delivery_over_60"] = (
    merged_df["delivery_time_min"] > 60
)

city_over_60_summary = (
    merged_df
    .groupby("city", as_index=False)
    .agg(
        total_orders=("order_id", "count"),
        orders_over_60=("delivery_over_60", "sum"),
        percentage_over_60=("delivery_over_60", "mean")
    )
)

city_over_60_summary["percentage_over_60"] = (
    city_over_60_summary["percentage_over_60"] * 100
)

print("\nDELIVERIES TAKING MORE THAN 60 MINUTES BY CITY")
print(city_over_60_summary.to_string(index=False))

# ----------------------------------------
# 7. Save analysis tables
# ----------------------------------------

Path("reports").mkdir(parents=True, exist_ok=True)

city_weather_summary.to_csv(
    "reports/city_weather_delivery_summary.csv",
    index=False
)

city_over_60_summary.to_csv(
    "reports/city_delivery_over_60_summary.csv",
    index=False
)

print("\nREPORTS SAVED")
print("reports/city_weather_delivery_summary.csv")
print("reports/city_delivery_over_60_summary.csv")

print("\nPART A TASK 5 MERGE AND GROUP ANALYSIS COMPLETED")
