
import numpy as np
import pandas as pd

# ----------------------------------------
# 1. Load imputed training data
# ----------------------------------------

train = pd.read_csv("data/train_imputed.csv")

print("Training rows:", len(train))

# ----------------------------------------
# 2. Pandas reference calculations
# ----------------------------------------

# Percentage of deliveries over 60 minutes by city
pandas_city_percentage = (
    train.assign(
        delivery_over_60=train["delivery_time_min"] > 60
    )
    .groupby("city")["delivery_over_60"]
    .mean()
    .sort_index()
    * 100
)

# Mean delivery time by city and weather
pandas_city_weather = (
    train.pivot_table(
        index="city",
        columns="weather",
        values="delivery_time_min",
        aggfunc="mean"
    )
    .sort_index()
    .reindex(columns=["clear", "rain", "heavy_rain"])
)

# ----------------------------------------
# 3. NumPy city-wise percentage
# ----------------------------------------

cities = sorted(train["city"].unique())

city_values = train["city"].to_numpy()
delivery_values = train["delivery_time_min"].to_numpy()

numpy_city_percentage = []

for city in cities:
    city_mask = city_values == city

    over_60_mask = (
        delivery_values[city_mask] > 60
    )

    percentage = over_60_mask.mean() * 100

    numpy_city_percentage.append(percentage)

numpy_city_percentage = np.array(numpy_city_percentage)

# ----------------------------------------
# 4. NumPy 5 x 3 city-weather mean matrix
# ----------------------------------------

weather_categories = ["clear", "rain", "heavy_rain"]

weather_values = train["weather"].to_numpy()

numpy_mean_matrix = np.empty(
    (len(cities), len(weather_categories))
)

for i, city in enumerate(cities):
    for j, weather in enumerate(weather_categories):

        mask = (
            (city_values == city)
            & (weather_values == weather)
        )

        numpy_mean_matrix[i, j] = (
            delivery_values[mask].mean()
        )

# ----------------------------------------
# 5. Compare NumPy and pandas results
# ----------------------------------------

pandas_percentage_array = (
    pandas_city_percentage.to_numpy()
)

pandas_mean_matrix = (
    pandas_city_weather.to_numpy()
)

percentage_difference = np.max(
    np.abs(
        numpy_city_percentage
        - pandas_percentage_array
    )
)

matrix_difference = np.max(
    np.abs(
        numpy_mean_matrix
        - pandas_mean_matrix
    )
)

max_difference = max(
    percentage_difference,
    matrix_difference
)

print("\nCITY ORDER:")
print(cities)

print("\nNUMPY CITY-WISE PERCENTAGES OVER 60 MINUTES:")
print(numpy_city_percentage)

print("\nNUMPY 5 x 3 CITY-WEATHER MEAN MATRIX:")
print(numpy_mean_matrix)

print("\nPANDAS CITY-WISE PERCENTAGES:")
print(pandas_percentage_array)

print("\nPANDAS CITY-WEATHER MEAN MATRIX:")
print(pandas_mean_matrix)

print("\nMAXIMUM ABSOLUTE DIFFERENCE:")
print(max_difference)

# ----------------------------------------
# 6. Assertions
# ----------------------------------------

assert np.allclose(
    numpy_city_percentage,
    pandas_percentage_array,
    atol=1e-6
)

assert np.allclose(
    numpy_mean_matrix,
    pandas_mean_matrix,
    atol=1e-6
)

print("\nPART A TASK 6 NUMPY VALIDATION PASSED")
