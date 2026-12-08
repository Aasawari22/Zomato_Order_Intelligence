
import copy
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from torch.utils.data import TensorDataset, DataLoader

from src.cancel_mlp import CancellationMLP


# --------------------------------------------------
# 1. Configuration and reproducibility
# --------------------------------------------------

SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8
INITIAL_LR = 0.001

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)


# --------------------------------------------------
# 2. Load training data and fitted preprocessing
# --------------------------------------------------

df = pd.read_csv("data/train.csv")

X = df.drop(columns=["cancelled"])
y = df["cancelled"].to_numpy(dtype=np.float32).reshape(-1, 1)

stage2_pipeline = joblib.load("models/cancel_pipeline.joblib")
preprocessor = stage2_pipeline[:-1]

X_processed = np.asarray(
    preprocessor.transform(X),
    dtype=np.float32
)


# --------------------------------------------------
# 3. Stratified training-validation split
# --------------------------------------------------

X_train, X_val, y_train, y_val = train_test_split(
    X_processed,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Positive weight uses only the neural-network training partition
positive_count = int(y_train.sum().item())
negative_count = len(y_train) - positive_count

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32,
    device=DEVICE
)


# --------------------------------------------------
# 4. Model, loss, optimizer and scheduler
# --------------------------------------------------

input_dim = X_train.shape[1]

model = CancellationMLP(input_dim).to(DEVICE)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=INITIAL_LR
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

X_train = X_train.to(DEVICE)
y_train = y_train.to(DEVICE)
X_val = X_val.to(DEVICE)
y_val = y_val.to(DEVICE)


# --------------------------------------------------
# 5. Parameter count verification
# --------------------------------------------------

manual_count = (
    input_dim * 64 + 64
    + 64 * 32 + 32
    + 32 + 1
    + 64 * 2
    + 32 * 2
)

pytorch_count = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

assert manual_count == pytorch_count

print("Device:", DEVICE)
print("Input features:", input_dim)
print("Manual parameters:", manual_count)
print("PyTorch parameters:", pytorch_count)
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Positive-class weight:", pos_weight.item())


# --------------------------------------------------
# 6. Full training loop
# --------------------------------------------------

best_val_pr_auc = -np.inf
best_epoch = 0
epochs_without_improvement = 0
best_state = None

epoch_history = []

for epoch in range(1, MAX_EPOCHS + 1):

    # Training mode
    model.train()
    total_train_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        # Five required steps
        optimizer.zero_grad()

        logits = model(X_batch)

        loss = criterion(logits, y_batch)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item() * X_batch.size(0)

    average_train_loss = total_train_loss / len(X_train)

    # Validation without gradient tracking
    model.eval()

    with torch.no_grad():
        val_logits = model(X_val)
        val_loss = criterion(val_logits, y_val).item()
        val_probabilities = torch.sigmoid(val_logits).cpu().numpy().ravel()

    val_pr_auc = average_precision_score(
        y_val.cpu().numpy().ravel(),
        val_probabilities
    )

    # Scheduler monitors validation PR-AUC
    scheduler.step(val_pr_auc)

    current_lr = optimizer.param_groups[0]["lr"]

    improved = val_pr_auc > best_val_pr_auc

    if improved:
        best_val_pr_auc = val_pr_auc
        best_epoch = epoch
        epochs_without_improvement = 0

        best_state = copy.deepcopy(model.state_dict())

        torch.save(
            best_state,
            "models/cancel_mlp.pt"
        )
    else:
        epochs_without_improvement += 1

    epoch_history.append({
        "epoch": epoch,
        "train_loss": average_train_loss,
        "val_loss": val_loss,
        "val_pr_auc": val_pr_auc,
        "learning_rate": current_lr,
        "best_epoch_so_far": best_epoch,
        "early_stopping_wait": epochs_without_improvement
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Train Loss: {average_train_loss:.5f} | "
        f"Val Loss: {val_loss:.5f} | "
        f"Val PR-AUC: {val_pr_auc:.5f} | "
        f"LR: {current_lr:.6f}"
    )

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
        print(
            f"Early stopping triggered at epoch {epoch}."
        )
        break


# --------------------------------------------------
# 7. Reload best weights into a fresh model
# --------------------------------------------------

best_model = CancellationMLP(input_dim).to(DEVICE)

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

best_model.load_state_dict(checkpoint)
best_model.eval()

# Compare validation logits
model.eval()

with torch.no_grad():
    best_model_logits = best_model(X_val)
    # original_best_logits = torch.tensor(
    #     best_state["output.weight"],
    #     device=DEVICE
    # )  # State dictionary is independently preserved.

    # Restore a separate reference model for exact comparison
    reference_model = CancellationMLP(input_dim).to(DEVICE)
    reference_model.load_state_dict(best_state)
    reference_model.eval()

    reference_logits = reference_model(X_val)

    max_logit_difference = torch.max(
        torch.abs(best_model_logits - reference_logits)
    ).item()

assert max_logit_difference <= 1e-6


# --------------------------------------------------
# 8. Write training report
# --------------------------------------------------

history_df = pd.DataFrame(epoch_history)

history_df.to_csv(
    "reports/partB_neural_epoch_history.csv",
    index=False
)

report_lines = [
    "# Part B – Stage 3: Neural Network Challenger",
    "",
    "## Training configuration",
    "",
    f"- Input features: {input_dim}",
    f"- Hidden layers: 64 and 32 neurons",
    f"- Manual parameter count: {manual_count}",
    f"- PyTorch parameter count: {pytorch_count}",
    f"- Batch size: {BATCH_SIZE}",
    f"- Initial learning rate: {INITIAL_LR}",
    f"- Positive-class weight: {pos_weight.item():.6f}",
    f"- Optimizer: Adam",
    f"- Loss: BCEWithLogitsLoss",
    f"- Scheduler: ReduceLROnPlateau (mode=max, factor=0.5, patience=3)",
    f"- Early-stopping patience: {EARLY_STOPPING_PATIENCE}",
    f"- Maximum epochs: {MAX_EPOCHS}",
    "",
    "## Epoch history",
    "",
    "| Epoch | Train loss | Validation loss | Validation PR-AUC | Learning rate |",
    "|---:|---:|---:|---:|---:|",
]

for row in epoch_history:
    report_lines.append(
        f"| {row['epoch']} "
        f"| {row['train_loss']:.6f} "
        f"| {row['val_loss']:.6f} "
        f"| {row['val_pr_auc']:.6f} "
        f"| {row['learning_rate']:.6f} |"
    )

report_lines.extend([
    "",
    "## Best checkpoint",
    "",
    f"- Best epoch: {best_epoch}",
    f"- Best validation PR-AUC: {best_val_pr_auc:.6f}",
    f"- Stopped after epoch: {epoch_history[-1]['epoch']}",
    f"- Checkpoint: `models/cancel_mlp.pt`",
    f"- Reload maximum logit difference: {max_logit_difference:.10f}",
    "- Checkpoint reload assertion: passed",
])

Path("reports/partB_neural_challenger.md").write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8"
)

print("\nBest epoch:", best_epoch)
print("Best validation PR-AUC:", best_val_pr_auc)
print("Epochs completed:", len(epoch_history))
print("Maximum reload logit difference:", max_logit_difference)
print("Checkpoint saved: models/cancel_mlp.pt")
print("Report saved: reports/partB_neural_challenger.md")
print("Task 20 training and checkpoint checks passed!")
