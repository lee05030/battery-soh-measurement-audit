"""
极轻量级多尺度 1D-CNN + ECA 通道注意力网络（参数量 < 100K）
输出 3 个分位数预测值: [q_low, q_med, q_high]
"""

import math
import torch
import torch.nn as nn


class ECALayer1D(nn.Module):
    """Efficient Channel Attention (ECA-Net) for 1D tensors [B, C, L]."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 == 1 else t + 1
        k = max(3, k)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x).transpose(1, 2)
        y = self.conv(y).transpose(1, 2)
        return x * self.sigmoid(y)


class MultiScaleBlock1D(nn.Module):
    """并行 kernel_size=3, 5, 7 的多尺度 1D 卷积块 + ECA 注意力。"""

    def __init__(self, in_ch: int, branch_ch: int = 16, use_eca: bool = True):
        super().__init__()
        self.b3 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, padding=1, bias=False)
        self.b5 = nn.Conv1d(in_ch, branch_ch, kernel_size=5, padding=2, bias=False)
        self.b7 = nn.Conv1d(in_ch, branch_ch, kernel_size=7, padding=3, bias=False)
        out_ch = branch_ch * 3
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.eca = ECALayer1D(out_ch) if use_eca else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b3(x), self.b5(x), self.b7(x)], dim=1)
        out = self.act(self.bn(out))
        return self.eca(out)


class MSCNNQuantileNet(nn.Module):
    """
    轻量级多尺度分位数回归网络 (MS-CNN-ECA)。
    输入: [B, 3, L] -> 输出: [B, 3] 对应 (q_alpha/2, q_0.5, q_1-alpha/2)
    """

    def __init__(
        self,
        in_channels: int = 3,
        branch_ch: int = 16,
        hidden_dim: int = 48,
        dropout: float = 0.1,
        use_eca: bool = True,
    ):
        super().__init__()
        self.block1 = MultiScaleBlock1D(in_channels, branch_ch=branch_ch, use_eca=use_eca)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.block2 = MultiScaleBlock1D(branch_ch * 3, branch_ch=branch_ch, use_eca=use_eca)
        self.gap = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(branch_ch * 3, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.block1(x))
        x = self.block2(x)
        x = self.gap(x)
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = MSCNNQuantileNet(in_channels=3, branch_ch=16, hidden_dim=48)
    dummy = torch.randn(8, 3, 100)
    out = model(dummy)
    print(f"Output shape: {out.shape}, Trainable Params: {count_parameters(model):,}")
