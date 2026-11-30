"""Two-layer CNN baseline: 2,801 parameters, same input and output as ConvNeXtCNN."""
import torch
import torch.nn as nn


class TinyCNN(nn.Module):
    """One-hot DNA (4, 2048) -> 512 non-negative bin scores.

    A 15 bp convolution reads local sequence, a pool of 4 matches the 4 bp bins,
    and a 7 bp convolution mixes neighboring bins. Softplus keeps the scores positive
    so Poisson NLL can be used with log_input=False, as for ConvNeXtCNN.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, 16, kernel_size=15, padding="same"),
            nn.GELU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 16, kernel_size=7, padding="same"),
            nn.GELU(),
            nn.Conv1d(16, 1, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)
