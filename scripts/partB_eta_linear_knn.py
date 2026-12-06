
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline


from src.eta_preprocessing import make_eta_preprocessor


# --------------------------------------------------
# 1. Load training data only
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

target = "delivery_time_min"

X_train = train.drop(columns=[target])
y_train = train[target]

# Restaurant frequencies calculated once from training data.
freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)


# --------------------------------------------------
# 2. Define 5-fold cross-validation
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 3. Helper to create complete modelling pipeline
# --------------------------------------------------

def make_model_pipeline(model):
    preprocessing_steps = make_eta_preprocessor(
        freq_counts
    ).steps

    return Pipeline(
        steps=preprocessing_steps + [
            ("model", model)
        ]
    )


# --------------------------------------------------
# 4. Linear Regression
# --------------------------------------------------

linear_pipeline = make_model_pipeline(
    LinearRegression()
)

linear_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

linear_cv_rmse = -linear_scores.mean()

print("\nLINEAR REGRESSION")
print("-" * 50)

print("Five-fold CV RMSE values:", -linear_scores)
print(f"Mean CV RMSE: {linear_cv_rmse:.4f} minutes")


# Fit Linear Regression on the full training dataset.
linear_pipeline.fit(X_train, y_train)


# --------------------------------------------------
# 5. Extract top 3 coefficients
# --------------------------------------------------

preprocessor = (
    linear_pipeline
    .named_steps["preprocessing"]
)

feature_names = preprocessor.get_feature_names_out()

coefficients = (
    linear_pipeline
    .named_steps["model"]
    .coef_
)

coefficient_table = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
    "absolute_coefficient": np.abs(coefficients)
})

top_three = (
    coefficient_table
    .sort_values(
        "absolute_coefficient",
        ascending=False
    )
    .head(3)
)

print("\nTOP 3 LINEAR REGRESSION COEFFICIENTS")
print("-" * 50)

print(
    top_three[
        ["feature", "coefficient"]
    ].to_string(index=False)
)


# --------------------------------------------------
# 6. KNN: evaluate odd K values from 3 to 31
# --------------------------------------------------

k_values = list(range(3, 32, 2))

knn_results = []

print("\nKNN FIVE-FOLD CROSS-VALIDATION")
print("-" * 50)

for k in k_values:

    knn_pipeline = make_model_pipeline(
        KNeighborsRegressor(
            n_neighbors=k,
            weights="uniform",
            n_jobs=-1
        )
    )

    scores = cross_val_score(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1
    )

    mean_rmse = -scores.mean()
    std_rmse = scores.std()

    knn_results.append({
        "k": k,
        "mean_cv_rmse": mean_rmse,
        "std_cv_rmse": std_rmse
    })

    print(
        f"K={k:2d} | "
        f"Mean RMSE={mean_rmse:.4f} | "
        f"Std={std_rmse:.4f}"
    )


# --------------------------------------------------
# 7. Select K using training CV only
# --------------------------------------------------

knn_table = pd.DataFrame(knn_results)

best_row = knn_table.loc[
    knn_table["mean_cv_rmse"].idxmin()
]

best_k = int(best_row["k"])

print("\nBEST KNN RESULT")
print("-" * 50)

print("Best K:", best_k)
print(
    "Best mean CV RMSE:",
    f"{best_row['mean_cv_rmse']:.4f} minutes"
)


# --------------------------------------------------
# 8. Save cross-validation results
# --------------------------------------------------

knn_table.to_csv(
    "reports/partB_knn_cv_results.csv",
    index=False
)

top_three.to_csv(
    "reports/partB_linear_top_coefficients.csv",
    index=False
)

print("\nSaved:")
print("- reports/partB_knn_cv_results.csv")
print("- reports/partB_linear_top_coefficients.csv")

print("\nTASK 3 MODELLING COMPLETED.")
