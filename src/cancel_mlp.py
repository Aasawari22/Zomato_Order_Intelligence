
import torch
import torch.nn as nn


class CancellationMLP(nn.Module):
    """
    Neural network for cancellation-risk classification.

    Architecture:
    Input -> Linear(64) -> BatchNorm -> ReLU
          -> Linear(32) -> BatchNorm -> ReLU
          -> Linear(1)
    """

    def __init__(self, input_dim):
        super().__init__()

        # First hidden layer
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)

        # Second hidden layer
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)

        # Output layer: one raw logit
        self.output = nn.Linear(32, 1)

        # He (Kaiming) initialization
        for layer in [self.fc1, self.fc2, self.output]:
            nn.init.kaiming_normal_(
                layer.weight,
                mode="fan_in",
                nonlinearity="relu"
            )
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        x = self.output(x)

        return x


def calculate_parameter_count(input_dim):
    """
    Calculate trainable parameters manually using
    linear-layer and BatchNorm parameter formulas.
    """

    linear_parameters = (
        (input_dim * 64 + 64)
        + (64 * 32 + 32)
        + (32 * 1 + 1)
    )

    batch_norm_parameters = (64 * 2) + (32 * 2)

    return linear_parameters + batch_norm_parameters
