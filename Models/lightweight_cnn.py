
"""Lightweight dilated CNN for chromatin accessibility prediction."""

import torch
import torch.nn as nn


class LightweightCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            # Extract local DNA sequence features.
            nn.Conv1d(4, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64),
            nn.GELU(),

            # Reduce sequence length from 2048 to 512.
            nn.MaxPool1d(4),

            # Capture wider sequence context.
            nn.Conv1d(64, 64, kernel_size=7,
                      dilation=2, padding=6),
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.Conv1d(64, 64, kernel_size=7,
                      dilation=4, padding=12),
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.Conv1d(64, 64, kernel_size=7,
                      dilation=8, padding=24),
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.Dropout(0.2),

            # Predict one accessibility value per bin.
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Softplus()
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


if __name__ == "__main__":
    model = LightweightCNN()

    x = torch.randn(2, 4, 2048)
    y = model(x)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
    print("Trainable parameters:", f"{parameters:,}")

    assert y.shape == (2, 512)
    assert torch.isfinite(y).all()
    assert (y > 0).all()

    print("All model checks passed.")
