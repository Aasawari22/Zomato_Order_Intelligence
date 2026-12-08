
import torch

from src.cancel_mlp import (
    CancellationMLP,
    calculate_parameter_count,
)

INPUT_DIM = 29

model = CancellationMLP(INPUT_DIM)

# Count parameters using PyTorch
pytorch_count = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

# Count parameters using our formula
manual_count = calculate_parameter_count(INPUT_DIM)

print("Input features:", INPUT_DIM)
print("Manual parameter count:", manual_count)
print("PyTorch parameter count:", pytorch_count)

assert manual_count == pytorch_count
assert pytorch_count == 4225

# Test a batch of five orders
sample_input = torch.randn(5, INPUT_DIM)
output = model(sample_input)

print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)

assert output.shape == (5, 1)

print("Task 17 architecture checks passed!")
