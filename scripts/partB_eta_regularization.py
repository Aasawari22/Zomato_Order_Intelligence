
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from src.eta_preprocessing import make_eta_preprocessor


# --------------------------------------------------
# 1. Load the Part A training data only
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

# Frequency counts are calculated from training data only.
freq_counts = train["restaurant_id"].value_counts().to_dict()


# --------------------------------------------------
# 2. Define cross-validation and alpha values
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

alpha_values = np.logspace(-4, 3, 12)

print("Alpha values tested:")
print(alpha_values)


# --------------------------------------------------
# 3. Helper function to build the complete pipeline
# --------------------------------------------------

def make_model_pipeline(model):
    preprocessing = make_eta_preprocessor(freq_counts)

    return Pipeline(
        preprocessing.steps + [
            ("model", model)
        ]
    )


# --------------------------------------------------
# 4. Define the three regularised models
# --------------------------------------------------

models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=50000),
    "ElasticNet": ElasticNet(
        l1_ratio=0.5,
        max_iter=50000
    )
}


# --------------------------------------------------
# 5. Tune each model using training data only
# --------------------------------------------------

results = []
fitted_models = {}

for model_name, model in models.items():

    print("\n" + "=" * 55)
    print(f"TUNING {model_name}")
    print("=" * 55)

    pipeline = make_model_pipeline(model)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "model__alpha": alpha_values
        },
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True
    )

    search.fit(X_train, y_train)

    best_rmse = -search.best_score_
    best_alpha = search.best_params_["model__alpha"]

    fitted_models[model_name] = search.best_estimator_

    results.append({
        "model": model_name,
        "best_alpha": best_alpha,
        "best_cv_rmse": best_rmse
    })

    print(f"Best alpha: {best_alpha:.6f}")
    print(f"Best 5-fold CV RMSE: {best_rmse:.4f} minutes")


# --------------------------------------------------
# 6. Inspect Lasso coefficients
# --------------------------------------------------

lasso_pipeline = fitted_models["Lasso"]

feature_names = (
    lasso_pipeline
    .named_steps["preprocessing"]
    .get_feature_names_out()
)

lasso_coefficients = (
    lasso_pipeline
    .named_steps["model"]
    .coef_
)

lasso_table = pd.DataFrame({
    "feature": feature_names,
    "coefficient": lasso_coefficients
})

zero_coefficients = lasso_table[
    np.isclose(lasso_table["coefficient"], 0.0)
]

nonzero_coefficients = lasso_table[
    ~np.isclose(lasso_table["coefficient"], 0.0)
]

print("\n" + "=" * 55)
print("LASSO COEFFICIENT ANALYSIS")
print("=" * 55)

print("Total features:", len(lasso_table))
print("Zero coefficients:", len(zero_coefficients))
print("Non-zero coefficients:", len(nonzero_coefficients))

print("\nFeatures with zero coefficients:")
print(zero_coefficients.to_string(index=False))


# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/partB_regularization_results.csv",
    index=False
)

lasso_table.to_csv(
    "reports/partB_lasso_coefficients.csv",
    index=False
)

print("\nREGULARISATION RESULTS")
print(results_df.to_string(index=False))

print("\nSaved:")
print("reports/partB_regularization_results.csv")
print("reports/partB_lasso_coefficients.csv")

print("\nTASK 4 REGULARISATION COMPLETED.")
