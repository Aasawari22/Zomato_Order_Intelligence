
import json
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

from src.cancel_mlp import CancellationMLP


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 42
FN_COST = 120
FP_COST = 15

# Stage 2 threshold selected using training OOF predictions.
STAGE2_THRESHOLD = 0.10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)


# --------------------------------------------------
# 2. Cost calculation
# --------------------------------------------------

def calculate_cost(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    cost = (
        FN_COST * fn + FP_COST * fp
    ) / len(y_true) * 1000

    return cost, tn, fp, fn, tp


# --------------------------------------------------
# 3. Threshold selection using validation data
# --------------------------------------------------

def find_best_threshold(y_true, probabilities):

    thresholds = np.round(
        np.arange(0.05, 0.951, 0.01),
        2
    )

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        cost, _, _, _, _ = calculate_cost(
            y_true,
            predictions
        )

        results.append((threshold, cost))

    return min(results, key=lambda item: item[1])


# --------------------------------------------------
# 4. Load training data and fitted preprocessing
# --------------------------------------------------

train_df = pd.read_csv("data/train.csv")

X = train_df.drop(columns=["cancelled"])
y = train_df["cancelled"].to_numpy(dtype=int)

stage2_pipeline = joblib.load(
    "models/cancel_pipeline.joblib"
)

# Reuse fitted Stage 2 preprocessing.
preprocessor = stage2_pipeline[:-1]

X_processed = np.asarray(
    preprocessor.transform(X),
    dtype=np.float32
)


# --------------------------------------------------
# 5. Recreate the original validation split
# --------------------------------------------------

X_train, X_val, y_train, y_val = train_test_split(
    X_processed,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)


# --------------------------------------------------
# 6. Load the saved neural-network checkpoint
# --------------------------------------------------

mlp = CancellationMLP(
    input_dim=X_processed.shape[1]
).to(DEVICE)

try:
    checkpoint = torch.load(
        "models/cancel_mlp.pt",
        map_location=DEVICE,
        weights_only=True
    )
except TypeError:
    checkpoint = torch.load(
        "models/cancel_mlp.pt",
        map_location=DEVICE
    )

mlp.load_state_dict(checkpoint)
mlp.eval()


# --------------------------------------------------
# 7. Neural-network probability prediction
# --------------------------------------------------

def get_mlp_probabilities(X_array):

    tensor = torch.tensor(
        X_array,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        logits = mlp(tensor)

        probabilities = torch.sigmoid(logits)

    return probabilities.cpu().numpy().ravel()


# --------------------------------------------------
# 8. Select MLP threshold using validation only
# --------------------------------------------------

val_mlp_probabilities = get_mlp_probabilities(X_val)

mlp_threshold, mlp_validation_cost = find_best_threshold(
    y_val,
    val_mlp_probabilities
)

print("Stage 2 OOF threshold:", STAGE2_THRESHOLD)
print("MLP validation-selected threshold:", mlp_threshold)
print("MLP validation cost per 1000:", mlp_validation_cost)


# --------------------------------------------------
# 9. Load untouched test data
# --------------------------------------------------

test_df = pd.read_csv("data/test.csv")

X_test = test_df.drop(columns=["cancelled"])
y_test = test_df["cancelled"].to_numpy(dtype=int)

X_test_processed = np.asarray(
    preprocessor.transform(X_test),
    dtype=np.float32
)

assert len(y_test) == 2392, "Unexpected test-set size."


# --------------------------------------------------
# 10. Generate test probabilities
# --------------------------------------------------

stage2_probabilities = stage2_pipeline.predict_proba(
    X_test
)[:, 1]

mlp_probabilities = get_mlp_probabilities(
    X_test_processed
)


# --------------------------------------------------
# 11. Comparison function
# --------------------------------------------------

def create_comparison(model_thresholds):

    rows = []

    models = [
        (
            "Stage 2 Logistic Regression",
            stage2_probabilities
        ),
        (
            "PyTorch Neural Network",
            mlp_probabilities
        ),
    ]

    for model_name, probabilities in models:

        threshold = model_thresholds[model_name]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        pr_auc = average_precision_score(
            y_test,
            probabilities
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        cost, tn, fp, fn, tp = calculate_cost(
            y_test,
            predictions
        )

        rows.append({
            "model": model_name,
            "threshold": threshold,
            "pr_auc": pr_auc,
            "recall": recall,
            "precision": precision,
            "cost_per_1000_inr": cost,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 12. Primary comparison: independently selected thresholds
# --------------------------------------------------

primary_thresholds = {
    "Stage 2 Logistic Regression": STAGE2_THRESHOLD,
    "PyTorch Neural Network": float(mlp_threshold),
}

primary_comparison = create_comparison(
    primary_thresholds
)

print("\nPRIMARY TEST-SET COMPARISON")
print("Independently selected thresholds")

print(
    primary_comparison.to_string(index=False)
)


# --------------------------------------------------
# 13. Supplementary comparison: common threshold
# --------------------------------------------------

common_thresholds = {
    "Stage 2 Logistic Regression": STAGE2_THRESHOLD,
    "PyTorch Neural Network": STAGE2_THRESHOLD,
}

common_comparison = create_comparison(
    common_thresholds
)

print("\nSUPPLEMENTARY TEST-SET COMPARISON")
print("Common threshold:", STAGE2_THRESHOLD)

print(
    common_comparison.to_string(index=False)
)


# --------------------------------------------------
# 14. Save both comparison tables
# --------------------------------------------------

Path("reports").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

primary_comparison.to_csv(
    "reports/partB_neural_comparison.csv",
    index=False
)

common_comparison.to_csv(
    "reports/partB_neural_common_threshold_comparison.csv",
    index=False
)


# --------------------------------------------------
# 15. Save threshold-selection documentation
# --------------------------------------------------

threshold_info = {
    "stage2_logistic_regression_threshold": STAGE2_THRESHOLD,
    "stage2_selection_method": (
        "Training out-of-fold cost minimization"
    ),
    "mlp_threshold": float(mlp_threshold),
    "mlp_selection_method": (
        "Validation-set cost minimization"
    ),
    "mlp_validation_cost_per_1000_inr": float(
        mlp_validation_cost
    ),
    "supplementary_common_threshold": STAGE2_THRESHOLD,
    "false_negative_cost_inr": FN_COST,
    "false_positive_cost_inr": FP_COST,
}

with open(
    "models/cancel_mlp_threshold.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        threshold_info,
        file,
        indent=4
    )


# --------------------------------------------------
# 16. Completion
# --------------------------------------------------

print("\nSaved successfully:")

print("reports/partB_neural_comparison.csv")

print(
    "reports/partB_neural_common_threshold_comparison.csv"
)

print("models/cancel_mlp_threshold.json")

print("\nTask 21 comparison completed successfully.")
