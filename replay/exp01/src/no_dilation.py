import torch
from torch import nn
from src.baselines import TCNBlock


class NoDilationTCNQuantileNet(nn.Module):
    """消融基线：空洞膨胀率 (1, 2, 4) 退化为 (1, 1, 1)。"""

    def __init__(self, in_channels: int = 3, channels: int = 48, dropout: float = 0.1):
        super().__init__()
        self.tcn = nn.Sequential(
            TCNBlock(in_channels, channels, kernel_size=3, dilation=1, dropout=dropout),
            TCNBlock(channels, channels, kernel_size=3, dilation=1, dropout=dropout),
            TCNBlock(channels, channels, kernel_size=3, dilation=1, dropout=dropout),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.gap(self.tcn(x)))
