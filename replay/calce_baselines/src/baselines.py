"""
对比基线与消融模型集合：
- 深度学习时序基线：LSTM, TCN, MC Dropout-CNN
- 消融模型：Single-Scale 1D-CNN (w/o Multi-Scale)
- 统计/机器学习辅助：表格特征提取（供 XGBoost / GPR 使用）
"""

import numpy as np
import torch
import torch.nn as nn

from src.models import ECALayer1D


class SingleScaleCNNQuantileNet(nn.Module):
    """消融基线：将多尺度卷积块 (k=3,5,7) 替换为单一核 (k=5) 1D-CNN。"""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_ch: int = 48,
        hidden_dim: int = 48,
        dropout: float = 0.1,
        use_eca: bool = True,
    ):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, hidden_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(hidden_ch),
            nn.SiLU(inplace=True),
            ECALayer1D(hidden_ch) if use_eca else nn.Identity(),
            nn.MaxPool1d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(hidden_ch),
            nn.SiLU(inplace=True),
            ECALayer1D(hidden_ch) if use_eca else nn.Identity(),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_ch, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.gap(self.conv2(self.conv1(x))))


class LSTMQuantileNet(nn.Module):
    """对比基线：2 层 LSTM + 分位数输出头。"""

    def __init__(self, in_channels: int = 3, hidden_size: int = 64, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, L] -> [B, L, C]
        out, _ = self.lstm(x.transpose(1, 2))
        return self.head(out[:, -1, :])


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
    """对比基线：空洞卷积 TCN + 分位数输出头。"""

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


class MCDropoutCNN(nn.Module):
    """经典深度学习不确定性基线：MC Dropout 1D-CNN（推理时采样 T=50 次）。"""

    def __init__(self, in_channels: int = 3, hidden_ch: int = 48, dropout: float = 0.15):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, hidden_ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.MaxPool1d(2),
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_ch, 48),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


def extract_tabular_features(X: np.ndarray) -> np.ndarray:
    """
    从 [N, 3, L] 局部充电曲线提取紧凑物理统计特征，供 XGBoost 与 GPR 使用。
    涵盖 Delta_Q 与 IC(dQ/dV) 的统计量、峰值、峰位置及分段均值。
    """
    feats = []
    for ch in range(min(2, X.shape[1])):  # 仅使用 Delta_Q 与 IC（V 网格为常数）
        arr = X[:, ch, :]
        feats.extend(
            [
                arr.mean(axis=1, keepdims=True),
                arr.std(axis=1, keepdims=True),
                arr.min(axis=1, keepdims=True),
                arr.max(axis=1, keepdims=True),
                arr.argmax(axis=1, keepdims=True) / float(arr.shape[1]),
                arr[:, ::20],  # 5 点均匀降采样保留曲线形态
            ]
        )
    return np.concatenate(feats, axis=1).astype(np.float32)
