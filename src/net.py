from typing import Tuple
import torch
import torch.nn as nn


class TCNBlock(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1
    ):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(out_ch),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.downsample(x))


class TCNQuantileNet(nn.Module):
    """Lightweight dilated temporal convolutional quantile network (LightTCN, 38,547 params)."""

    def __init__(self, in_channels: int = 3, channels: int = 48, dropout: float = 0.1):
        super().__init__()
        self.tcn = nn.Sequential(
            TCNBlock(in_channels, channels, kernel_size=3, dilation=1, dropout=dropout),
            TCNBlock(channels, channels, kernel_size=3, dilation=2, dropout=dropout),
            TCNBlock(channels, channels, kernel_size=3, dilation=4, dropout=dropout),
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


class PinballLoss(nn.Module):
    """Summed pinball loss jointly optimizing lower, median, and upper conditional quantiles."""

    def __init__(self, quantiles: Tuple[float, float, float] = (0.025, 0.5, 0.975)):
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        y = target.view(-1, 1)
        errors = y - preds
        loss = torch.maximum(self.quantiles * errors, (self.quantiles - 1.0) * errors)
        return loss.sum(dim=1).mean()
