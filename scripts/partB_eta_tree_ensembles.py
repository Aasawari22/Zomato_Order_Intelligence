
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor

from src.features import make_eta_validation_split
from src.eta_preprocessing import make_eta_preprocessor


# --------------------------------------------------
# 1. Load Part A training data
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

print("Original Part A training shape:", train.shape)

# Create the one fixed ETA validation split.
eta_train, eta_validation = make_eta_validation_split(train)

print("ETA model training rows:", len(eta_train))
print("ETA validation rows:", len(eta_validation))


# --------------------------------------------------
# 2. Separate features and target
# --------------------------------------------------

X_fit = eta_train.drop(columns=["delivery_time_min"])
y_fit = eta_train["delivery_time_min"]

X_val = eta_validation.drop(columns=["delivery_time_min"])
y_val = eta_validation["delivery_time_min"]

# Frequency encoding counts come from the ETA fitting portion only.
freq_counts = eta_train["restaurant_id"].value_counts().to_dict()


# --------------------------------------------------
# 3. Fit preprocessing on ETA training portion only
# --------------------------------------------------

preprocessor = make_eta_preprocessor(freq_counts)

X_fit_processed = preprocessor.fit_transform(X_fit)
X_val_processed = preprocessor.transform(X_val)

feature_names = (
    preprocessor
    .named_steps["preprocessing"]
    .get_feature_names_out()
)

print("\nProcessed training shape:", X_fit_processed.shape)
print("Processed validation shape:", X_val_processed.shape)


# --------------------------------------------------
# 4. Random Forest with OOB scoring
# --------------------------------------------------

print("\n" + "=" * 60)
print("RANDOM FOREST REGRESSOR")
print("=" * 60)

random_forest = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_leaf=5,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

random_forest.fit(X_fit_processed, y_fit)

rf_val_predictions = random_forest.predict(X_val_processed)

rf_oob_r2 = random_forest.oob_score_
rf_validation_r2 = r2_score(y_val, rf_val_predictions)
rf_validation_rmse = np.sqrt(
    mean_squared_error(y_val, rf_val_predictions)
)

print(f"Random Forest OOB R-squared: {rf_oob_r2:.4f}")
print(f"Random Forest validation R-squared: {rf_validation_r2:.4f}")
print(f"Random Forest validation RMSE: {rf_validation_rmse:.4f} minutes")


# --------------------------------------------------
# 5. Random Forest impurity-based importance
# --------------------------------------------------

impurity_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": random_forest.feature_importances_
})

impurity_importance = impurity_importance.sort_values(
    "importance",
    ascending=False
)

print("\nTOP 5 RANDOM FOREST IMPURITY IMPORTANCE")
print(impurity_importance.head(5).to_string(index=False))


# --------------------------------------------------
# 6. Random Forest permutation importance
# --------------------------------------------------

print("\nCalculating permutation importance...")

permutation_result = permutation_importance(
    random_forest,
    X_val_processed,
    y_val,
    scoring="neg_root_mean_squared_error",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

permutation_table = pd.DataFrame({
    "feature": feature_names,
    "importance_mean": permutation_result.importances_mean,
    "importance_std": permutation_result.importances_std
})

permutation_table = permutation_table.sort_values(
    "importance_mean",
    ascending=False
)

print("\nTOP 5 RANDOM FOREST PERMUTATION IMPORTANCE")
print(permutation_table.head(5).to_string(index=False))


# --------------------------------------------------
# 7. XGBoost with early stopping
# --------------------------------------------------

print("\n" + "=" * 60)
print("XGBOOST REGRESSOR")
print("=" * 60)

xgboost_model = XGBRegressor(
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=-1
)

xgboost_model.fit(
    X_fit_processed,
    y_fit,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

xgb_val_predictions = xgboost_model.predict(X_val_processed)

xgb_validation_r2 = r2_score(y_val, xgb_val_predictions)
xgb_validation_rmse = np.sqrt(
    mean_squared_error(y_val, xgb_val_predictions)
)

print("XGBoost best iteration:", xgboost_model.best_iteration)
print(f"XGBoost validation R-squared: {xgb_validation_r2:.4f}")
print(f"XGBoost validation RMSE: {xgb_validation_rmse:.4f} minutes")


# --------------------------------------------------
# 8. Save Task 5 results
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "model": "Random Forest",
        "validation_rmse": rf_validation_rmse,
        "validation_r2": rf_validation_r2,
        "oob_r2": rf_oob_r2,
        "best_iteration": np.nan
    },
    {
        "model": "XGBoost",
        "validation_rmse": xgb_validation_rmse,
        "validation_r2": xgb_validation_r2,
        "oob_r2": np.nan,
        "best_iteration": xgboost_model.best_iteration
    }
])

comparison.to_csv(
    "reports/partB_tree_model_comparison.csv",
    index=False
)

impurity_importance.to_csv(
    "reports/partB_rf_impurity_importance.csv",
    index=False
)

permutation_table.to_csv(
    "reports/partB_rf_permutation_importance.csv",
    index=False
)

print("\nTREE MODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nSaved result files:")
print("reports/partB_tree_model_comparison.csv")
print("reports/partB_rf_impurity_importance.csv")
print("reports/partB_rf_permutation_importance.csv")

print("\nTASK 5 TREE ENSEMBLES COMPLETED.")
