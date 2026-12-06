
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

from src.features import make_eta_validation_split
from src.eta_preprocessing import make_eta_preprocessor


# --------------------------------------------------
# 1. Load training data and create the fixed split
# --------------------------------------------------

train_path = Path("data/train.csv")
train = pd.read_csv(train_path)

eta_train, eta_validation = make_eta_validation_split(train)

X_fit = eta_train.drop(columns=["delivery_time_min"])
y_fit = eta_train["delivery_time_min"]

X_val = eta_validation.drop(columns=["delivery_time_min"])
y_val = eta_validation["delivery_time_min"]

# Calculate restaurant counts from the fitting portion only.
freq_counts = eta_train["restaurant_id"].value_counts().to_dict()

print("Original training rows:", len(train))
print("ETA fitting rows:", len(eta_train))
print("ETA validation rows:", len(eta_validation))


# --------------------------------------------------
# 2. Calculate the SHA-256 data version
# --------------------------------------------------

data_version = hashlib.sha256(
    train_path.read_bytes()
).hexdigest()

print("\nTraining data SHA-256:")
print(data_version)
print("Hash length:", len(data_version))


# --------------------------------------------------
# 3. Define cross-validation
# --------------------------------------------------

cv = KFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 4. Helper function to create model pipelines
# --------------------------------------------------

def make_model_pipeline(model):

    preprocessing = make_eta_preprocessor(freq_counts)

    return Pipeline(
        preprocessing.steps + [
            ("model", model)
        ]
    )


# --------------------------------------------------
# 5. Helper function to record candidate results
# --------------------------------------------------

experiment_rows = []


def record_search_results(
    search,
    model_name,
    run_prefix
):
    params_list = search.cv_results_["params"]
    mean_scores = search.cv_results_["mean_test_score"]
    std_scores = search.cv_results_["std_test_score"]

    for index, params in enumerate(params_list):

        # Fit this candidate on the ETA fitting portion.
        candidate = clone(search.estimator)
        candidate.set_params(**params)
        candidate.fit(X_fit, y_fit)

        # Evaluate only on the fixed ETA validation portion.
        validation_predictions = candidate.predict(X_val)

        validation_rmse = np.sqrt(
            mean_squared_error(
                y_val,
                validation_predictions
            )
        )

        experiment_rows.append({
            "run_id": f"{run_prefix}_{index + 1:02d}",
            "model": model_name,
            "data_version": data_version,
            "params_json": json.dumps(
                params,
                sort_keys=True,
                default=str
            ),
            "cv_rmse_mean": -mean_scores[index],
            "cv_rmse_std": std_scores[index],
            "val_rmse": validation_rmse,
            "test_rmse": None,
            "test_mae": None,
            "test_r2": None,
            "notes": "3-fold CV on ETA fitting portion; validation on fixed ETA validation split"
        })

        print(
            f"{run_prefix}_{index + 1:02d} | "
            f"CV RMSE: {-mean_scores[index]:.4f} | "
            f"Validation RMSE: {validation_rmse:.4f}"
        )


# --------------------------------------------------
# 6. Exhaustive GridSearchCV for Ridge
# --------------------------------------------------

print("\n" + "=" * 65)
print("EXHAUSTIVE GRID SEARCH: RIDGE")
print("=" * 65)

ridge_pipeline = make_model_pipeline(Ridge())

ridge_alpha_values = np.logspace(-4, 3, 8)

ridge_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid={
        "model__alpha": ridge_alpha_values
    },
    scoring="neg_root_mean_squared_error",
    cv=cv,
    n_jobs=-1,
    refit=False,
    return_train_score=False
)

ridge_search.fit(X_fit, y_fit)

print("\nRidge configurations tested:", len(ridge_search.cv_results_["params"]))

record_search_results(
    ridge_search,
    "Ridge",
    "RIDGE_GRID"
)


# --------------------------------------------------
# 7. RandomizedSearchCV for Random Forest
# --------------------------------------------------

print("\n" + "=" * 65)
print("RANDOMIZED SEARCH: RANDOM FOREST")
print("=" * 65)

rf_pipeline = make_model_pipeline(
    RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    )
)

rf_parameter_distributions = {
    "model__n_estimators": [100, 150, 200, 250],
    "model__max_depth": [8, 12, 16, 20, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [2, 5, 10],
    "model__max_features": [0.7, 1.0]
}

rf_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_parameter_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=1,
    refit=False,
    return_train_score=False
)

rf_search.fit(X_fit, y_fit)

print("\nRandom Forest configurations tested:", len(rf_search.cv_results_["params"]))

record_search_results(
    rf_search,
    "Random Forest",
    "RF_RANDOM"
)


# --------------------------------------------------
# 8. Create the experiment log
# --------------------------------------------------

log_columns = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]

experiment_log = pd.DataFrame(
    experiment_rows,
    columns=log_columns
)

Path("experiments").mkdir(exist_ok=True)

experiment_log.to_csv(
    "experiments/experiment_log.csv",
    index=False
)


# --------------------------------------------------
# 9. Show the best validation candidates
# --------------------------------------------------

candidate_results = experiment_log.sort_values(
    "val_rmse"
).reset_index(drop=True)

candidate_results.to_csv(
    "reports/partB_task6_candidate_results.csv",
    index=False
)

print("\n" + "=" * 65)
print("TOP 5 CANDIDATES BY VALIDATION RMSE")
print("=" * 65)

print(
    candidate_results[
        ["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]
    ].head(5).to_string(index=False)
)

print("\nTOTAL EXPERIMENT RUNS:", len(experiment_log))
print("UNIQUE DATA HASHES:", experiment_log["data_version"].nunique())
print("DATA HASH LENGTH:", experiment_log["data_version"].str.len().unique())

print("\nTEST METRIC COUNTS:")
print(experiment_log[["test_rmse", "test_mae", "test_r2"]].notna().sum())

print("\nSaved:")
print("experiments/experiment_log.csv")
print("reports/partB_task6_candidate_results.csv")

print("\nTASK 6 EXPERIMENT TRACKING COMPLETED.")
