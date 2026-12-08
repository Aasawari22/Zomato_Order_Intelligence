
import torch
import torch.nn as nn

from src.cancel_mlp import CancellationMLP

# Training-set class counts only
negative_count = 8942
positive_count = 626

# Calculate positive-class weight
pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32
)

# Create the neural network
model = CancellationMLP(input_dim=29)

# Weighted binary cross-entropy with logits
criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

# Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Test one small batch
sample_input = torch.randn(8, 29)
sample_target = torch.tensor(
    [[0.0], [1.0], [0.0], [0.0],
     [1.0], [0.0], [0.0], [1.0]]
)

logits = model(sample_input)
loss = criterion(logits, sample_target)

print("Positive-class weight:", pos_weight.item())
print("Optimizer:", type(optimizer).__name__)
print("Learning rate:", optimizer.param_groups[0]["lr"])
print("Loss:", loss.item())

assert pos_weight.item() > 1
assert torch.isfinite(loss)
assert loss.item() > 0

print("Task 18 loss and optimizer checks passed!")
