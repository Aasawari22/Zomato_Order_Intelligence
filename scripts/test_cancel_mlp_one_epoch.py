
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

from src.cancel_mlp import CancellationMLP

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Load training data
df = pd.read_csv("data/train.csv")

X = df.drop(columns=["cancelled"])
y = df["cancelled"].to_numpy(dtype=np.float32).reshape(-1, 1)

# Reuse Stage 2 fitted preprocessing
pipeline = joblib.load("models/cancel_pipeline.joblib")
preprocessor = pipeline[:-1]

X_processed = np.asarray(
    preprocessor.transform(X),
    dtype=np.float32
)

# Stratified training-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X_processed,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)

# DataLoader
train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=256,
    shuffle=True
)

# Calculate positive-class weight from training partition only
positive_count = int(y_train.sum().item())
negative_count = len(y_train) - positive_count

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32
)

# Model, loss and optimizer
model = CancellationMLP(input_dim=X_train.shape[1])

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# One training epoch
model.train()
total_loss = 0.0

for X_batch, y_batch in train_loader:

    # 1. Clear previous gradients
    optimizer.zero_grad()

    # 2. Forward pass
    logits = model(X_batch)

    # 3. Calculate loss
    loss = criterion(logits, y_batch)

    # 4. Backward pass
    loss.backward()

    # 5. Update model weights
    optimizer.step()

    total_loss += loss.item() * X_batch.size(0)

average_loss = total_loss / len(X_train)

# Validation without gradient tracking
model.eval()

with torch.no_grad():
    validation_logits = model(X_val)
    validation_loss = criterion(
        validation_logits,
        y_val
    ).item()

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Training positive weight:", pos_weight.item())
print("Average training loss:", average_loss)
print("Validation loss:", validation_loss)

assert np.isfinite(average_loss)
assert np.isfinite(validation_loss)

print("One-epoch training and evaluation checks passed!")
