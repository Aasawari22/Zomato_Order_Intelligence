
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier

from src.cancel_preprocessing import make_cancel_preprocessor

from sklearn.base import BaseEstimator, TransformerMixin
from src.features import build_features


# --------------------------------------------------
# 1. Load training data only
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

target = "cancelled"

X_train = train.drop(columns=[target])
y_train = train[target]

print("\nTASK 12 - FIVE-MODEL COMPARISON")
print("=" * 70)

print("Training rows:", len(train))
print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

# Restaurant frequencies are calculated from training data only.
# freq_counts = (
#     train["restaurant_id"]
#     .value_counts()
#     .to_dict()
# )


# --------------------------------------------------
# 2. Create the shared stratified folds
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Materialize the folds once so all approaches use
# exactly the same train/validation indices.
shared_splits = list(
    cv.split(X_train, y_train)
)

print("\nShared stratified folds:", len(shared_splits))

for fold_number, (fit_idx, val_idx) in enumerate(
    shared_splits, start=1
):
    fold_train_rate = y_train.iloc[fit_idx].mean()
    fold_val_rate = y_train.iloc[val_idx].mean()

    print(
        f"Fold {fold_number}: "
        f"train={len(fit_idx)}, "
        f"validation={len(val_idx)}, "
        f"train cancellation rate={fold_train_rate:.4f}, "
        f"validation cancellation rate={fold_val_rate:.4f}"
    )


class RestaurantFrequencyFeatureBuilder(
    BaseEstimator,
    TransformerMixin
):
    """
    Calculate restaurant frequencies from the data
    passed to fit(), then reuse those counts in transform().
    """

    def fit(self, X, y=None):
        self.freq_counts_ = (
            X["restaurant_id"]
            .value_counts()
            .to_dict()
        )
        return self

    def transform(self, X):
        return build_features(
            X,
            freq_counts=self.freq_counts_
        )


# --------------------------------------------------
# 3. Define a helper for complete model pipelines
# --------------------------------------------------



def make_model_pipeline(
    model,
    use_smote=False,
    drop_first=True
):
    column_preprocessor = (
        make_cancel_preprocessor(
            {},
            drop_first=drop_first
        )
        .named_steps["preprocessing"]
    )

    steps = [
        (
            "feature_engineering",
            RestaurantFrequencyFeatureBuilder()
        ),
        ("preprocessing", column_preprocessor),
    ]

    if use_smote:
        steps.append(
            (
                "smote",
                SMOTE(
                    random_state=42,
                    k_neighbors=5
                )
            )
        )

    steps.append(("model", model))

    return ImbPipeline(steps=steps)


# --------------------------------------------------
# 4. Calculate XGBoost positive-class weight
# --------------------------------------------------

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = (
    negative_count / positive_count
)

print("\nXGBoost scale_pos_weight:", round(scale_pos_weight, 4))


# --------------------------------------------------
# 5. Define the five approaches
# --------------------------------------------------

models = {
    "Logistic Regression": make_model_pipeline(
        LogisticRegression()
    ),

    "Balanced Logistic Regression": make_model_pipeline(
        LogisticRegression(class_weight="balanced")
    ),

    "Logistic Regression + SMOTE": make_model_pipeline(
        LogisticRegression(),
        use_smote=True
    ),

    "Balanced Random Forest": make_model_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        drop_first=False
    ),

    "XGBoost": make_model_pipeline(
        XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        ),
        drop_first=False
    )
}


# --------------------------------------------------
# 6. Define required scoring metrics
# --------------------------------------------------

scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}


# --------------------------------------------------
# 7. Run cross-validation for each approach
# --------------------------------------------------

results = []

for model_name, pipeline in models.items():

    print("\n" + "-" * 70)
    print("Evaluating:", model_name)
    print("-" * 70)

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=shared_splits,
        scoring=scoring,
        return_train_score=False,
        n_jobs=1,
        error_score="raise"
    )

    row = {
        "model": model_name,
        "mean_precision": scores["test_precision"].mean(),
        "mean_recall": scores["test_recall"].mean(),
        "mean_f1": scores["test_f1"].mean(),
        "mean_pr_auc": scores["test_pr_auc"].mean(),
        "std_pr_auc": scores["test_pr_auc"].std(ddof=1),
        "mean_roc_auc": scores["test_roc_auc"].mean(),
    }

    results.append(row)

    print(
        "Fold PR-AUC:",
        np.round(scores["test_pr_auc"], 4)
    )

    print(
        f"Mean PR-AUC: {row['mean_pr_auc']:.4f}"
    )

    print(
        f"PR-AUC standard deviation: {row['std_pr_auc']:.4f}"
    )


# --------------------------------------------------
# 8. Create and display comparison table
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "mean_pr_auc",
    ascending=False
).reset_index(drop=True)

print("\nFINAL FIVE-MODEL COMPARISON")
print("=" * 90)

print(
    results_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    )
)


# --------------------------------------------------
# 9. Select the best approach using mean CV PR-AUC
# --------------------------------------------------

best_row = results_df.iloc[0]

best_model_name = best_row["model"]
best_pr_auc = best_row["mean_pr_auc"]
best_std = best_row["std_pr_auc"]

print("\nBEST APPROACH BY MEAN CV PR-AUC")
print("-" * 70)

print("Selected model:", best_model_name)
print(f"Mean CV PR-AUC: {best_pr_auc:.4f}")
print(f"PR-AUC standard deviation: {best_std:.4f}")

# Check whether the top two are within one fold
# standard deviation of the selected model.
if len(results_df) >= 2:

    second_pr_auc = results_df.iloc[1]["mean_pr_auc"]

    difference = best_pr_auc - second_pr_auc

    print(f"Difference from second place: {difference:.4f}")

    if difference < best_std:
        print(
            "NOTE: The top two approaches are a near-tie "
            "under the one-fold-standard-deviation rule."
        )
    else:
        print(
            "The leading approach exceeds the second-place "
            "mean by at least one selected-model fold standard deviation."
        )


# --------------------------------------------------
# 10. Save comparison results
# --------------------------------------------------

output_path = "reports/partB_cancel_model_comparison.csv"

results_df.to_csv(
    output_path,
    index=False
)

print("\nSaved:", output_path)

print("\nTASK 12 CROSS-VALIDATION COMPLETED.")
