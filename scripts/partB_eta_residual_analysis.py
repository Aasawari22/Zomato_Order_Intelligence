
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline

from src.eta_preprocessing import make_eta_preprocessor


# --------------------------------------------------
# 1. Load the same Part A train and test datasets
# --------------------------------------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

X_test = test.drop(columns=["delivery_time_min"])
y_test = test["delivery_time_min"]

print("Training rows:", len(train))
print("Test rows:", len(test))


# --------------------------------------------------
# 2. Recreate the selected final Ridge pipeline
# --------------------------------------------------

# These are the selected parameters from the FINAL run.
best_alpha = 10.0

freq_counts = train["restaurant_id"].value_counts().to_dict()

preprocessor = make_eta_preprocessor(freq_counts)

final_pipeline = Pipeline(
    preprocessor.steps + [
        ("model", Ridge(alpha=best_alpha))
    ]
)


# --------------------------------------------------
# 3. Fit the selected model on all training data
# --------------------------------------------------

final_pipeline.fit(X_train, y_train)


# --------------------------------------------------
# 4. Generate final test predictions and residuals
# --------------------------------------------------

predictions = final_pipeline.predict(X_test)

analysis = test.copy()

analysis["predicted_delivery_time_min"] = predictions
analysis["residual_min"] = (
    analysis["delivery_time_min"]
    - analysis["predicted_delivery_time_min"]
)

analysis["absolute_error_min"] = (
    analysis["residual_min"].abs()
)

print("\nResidual definition: actual - predicted")


# --------------------------------------------------
# 5. Overall residual statistics
# --------------------------------------------------

overall_residual_mean = analysis["residual_min"].mean()
overall_residual_std = analysis["residual_min"].std(ddof=1)
overall_rmse = np.sqrt(
    mean_squared_error(
        analysis["delivery_time_min"],
        analysis["predicted_delivery_time_min"]
    )
)

print("\n" + "=" * 60)
print("OVERALL TEST RESIDUAL ANALYSIS")
print("=" * 60)

print(f"Residual mean: {overall_residual_mean:.4f} minutes")
print(f"Residual standard deviation: {overall_residual_std:.4f} minutes")
print(f"Test RMSE: {overall_rmse:.4f} minutes")


# --------------------------------------------------
# 6. RMSE by city
# --------------------------------------------------

city_results = (
    analysis.groupby("city")
    .apply(
        lambda group: pd.Series({
            "order_count": len(group),
            "rmse_min": np.sqrt(
                mean_squared_error(
                    group["delivery_time_min"],
                    group["predicted_delivery_time_min"]
                )
            ),
            "residual_mean_min": group["residual_min"].mean(),
            "residual_std_min": group["residual_min"].std(ddof=1)
        }),
        include_groups=False
    )
    .reset_index()
    .sort_values("rmse_min", ascending=False)
)

print("\n" + "=" * 60)
print("TEST RMSE BY CITY")
print("=" * 60)

print(city_results.to_string(index=False))


# --------------------------------------------------
# 7. Create three distance bands
# --------------------------------------------------

# Short: 0 < distance <= 2 km
# Medium: 2 < distance <= 5 km
# Long: distance > 5 km

analysis["distance_band"] = pd.cut(
    analysis["distance_km"],
    bins=[0, 2, 5, np.inf],
    labels=["short", "medium", "long"],
    right=True
)


# --------------------------------------------------
# 8. Calculate distance-band metrics
# --------------------------------------------------

distance_results = (
    analysis.dropna(subset=["distance_band"])
    .groupby("distance_band", observed=True)
    .apply(
        lambda group: pd.Series({
            "order_count": len(group),
            "rmse_min": np.sqrt(
                mean_squared_error(
                    group["delivery_time_min"],
                    group["predicted_delivery_time_min"]
                )
            ),
            "residual_mean_min": group["residual_min"].mean(),
            "residual_std_min": group["residual_min"].std(ddof=1)
        }),
        include_groups=False
    )
    .reset_index()
)

print("\n" + "=" * 60)
print("TEST RMSE BY DISTANCE BAND")
print("=" * 60)

print(distance_results.to_string(index=False))


# --------------------------------------------------
# 9. Analyse missing-distance orders separately
# --------------------------------------------------

missing_distance = analysis[
    analysis["distance_km"].isna()
]

missing_distance_results = pd.DataFrame([{
    "distance_band": "distance missing",
    "order_count": len(missing_distance),
    "rmse_min": np.sqrt(
        mean_squared_error(
            missing_distance["delivery_time_min"],
            missing_distance["predicted_delivery_time_min"]
        )
    ),
    "residual_mean_min": missing_distance["residual_min"].mean(),
    "residual_std_min": missing_distance["residual_min"].std(ddof=1)
}])

print("\n" + "=" * 60)
print("MISSING DISTANCE ANALYSIS")
print("=" * 60)

print(missing_distance_results.to_string(index=False))


# --------------------------------------------------
# 10. Save all analysis results
# --------------------------------------------------

Path("reports").mkdir(exist_ok=True)

analysis.to_csv(
    "reports/partB_eta_test_residuals.csv",
    index=False
)

city_results.to_csv(
    "reports/partB_eta_rmse_by_city.csv",
    index=False
)

distance_results.to_csv(
    "reports/partB_eta_rmse_by_distance.csv",
    index=False
)

missing_distance_results.to_csv(
    "reports/partB_eta_missing_distance.csv",
    index=False
)

print("\nSaved analysis files:")
print("reports/partB_eta_test_residuals.csv")
print("reports/partB_eta_rmse_by_city.csv")
print("reports/partB_eta_rmse_by_distance.csv")
print("reports/partB_eta_missing_distance.csv")

print("\nTASK 7 RESIDUAL ANALYSIS COMPLETED.")
