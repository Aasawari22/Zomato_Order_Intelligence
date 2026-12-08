
import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

# Load the original training data
train_df = pd.read_csv("data/train.csv")

X = train_df.drop(columns=["cancelled"])
y = train_df["cancelled"].to_numpy(dtype=np.float32)

# Load the already-fitted Stage 2 pipeline
stage2_pipeline = joblib.load("models/cancel_pipeline.joblib")

# Reuse its fitted feature engineering and preprocessing steps
preprocessor = stage2_pipeline[:-1]

X_processed = preprocessor.transform(X)

# Convert to dense float32 arrays
X_processed = np.asarray(X_processed, dtype=np.float32)
y = y.reshape(-1, 1)

# Stratified 80/20 validation split
X_train, X_val, y_train, y_val = train_test_split(
    X_processed,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Convert arrays to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

# Training dataset and DataLoader
train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

print("Full training data:", X_processed.shape)
print("Training split:", X_train.shape)
print("Validation split:", X_val.shape)

print("Training cancellations:", int(y_train.sum()))
print("Validation cancellations:", int(y_val.sum()))

print("Training batches:", len(train_loader))

# Inspect one batch
X_batch, y_batch = next(iter(train_loader))

print("One batch input shape:", X_batch.shape)
print("One batch target shape:", y_batch.shape)

assert X_processed.shape == (9568, 29)
assert X_train.shape[1] == 29
assert X_val.shape[1] == 29
assert X_train.shape[0] + X_val.shape[0] == 9568
assert X_batch.shape[0] <= 256

print("Task 19 data preparation checks passed!")
