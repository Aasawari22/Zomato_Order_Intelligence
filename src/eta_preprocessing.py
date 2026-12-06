
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from src.features import build_features


# Numerical features available at ETA display time.
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "order_hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction",
    "rating",
    "avg_prep_min",
    "price_tier",
]

# Categorical features available at ETA display time.
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]


def make_eta_preprocessor(freq_counts):
    """
    Create the ETA preprocessing pipeline.

    The first step must always be FunctionTransformer(build_features).
    All imputation, scaling and encoding are fitted on training data.
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    pipeline = Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocessing", column_preprocessor),
        ]
    )

    return pipeline


def check_linear_design_matrix(preprocessor, train):
    """
    Verify that the linear design matrix has full column rank,
    including the intercept column.
    """

    X = preprocessor.fit_transform(train)

    if hasattr(X, "toarray"):
        X = X.toarray()

    X = np.asarray(X)

    design_matrix = np.column_stack(
        [np.ones(len(X)), X]
    )

    rank = np.linalg.matrix_rank(design_matrix)
    expected_rank = X.shape[1] + 1

    print("LINEAR DESIGN MATRIX CHECK")
    print("-" * 40)
    print("Transformed X shape:", X.shape)
    print("Rank including intercept:", rank)
    print("Expected full rank:", expected_rank)

    assert rank == expected_rank, (
        "Design matrix is rank-deficient. "
        "Review features and categorical encoding."
    )

    print("Full column rank check passed.")

    return X
