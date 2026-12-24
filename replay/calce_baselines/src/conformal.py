"""
Pinball Loss（分位数损失）、CQR（共形化分位数回归）校准模块及核心评价指标。
"""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


class PinballLoss(nn.Module):
    """多头分位数损失，同时优化下分位数、中位数与上分位数。"""

    def __init__(self, quantiles: Tuple[float, float, float] = (0.025, 0.5, 0.975)):
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        y = target.view(-1, 1)
        errors = y - preds
        loss = torch.maximum(self.quantiles * errors, (self.quantiles - 1.0) * errors)
        return loss.sum(dim=1).mean()


class CQRCalibrator:
    """
    共形化分位数回归（Conformalized Quantile Regression, Romano et al. 2019）。
    支持标准加性 CQR 与宽度归一化 CQR-r，并防止负 Q_hat 导致区间反转。
    """

    def __init__(self, alpha: float = 0.05, normalized: bool = False):
        self.alpha = alpha
        self.normalized = normalized
        self.q_hat: float = 0.0

    def fit(self, q_low_cal: np.ndarray, q_high_cal: np.ndarray, y_cal: np.ndarray) -> float:
        """在校准集（或 Cross-Conformal 折外残差集）上计算校准裕量 Q_{1-alpha}。"""
        n_cal = len(y_cal)
        raw_scores = np.maximum(q_low_cal - y_cal, y_cal - q_high_cal)
        if self.normalized:
            width = np.maximum(q_high_cal - q_low_cal, 1e-4)
            scores = raw_scores / width
        else:
            scores = raw_scores
        k = int(np.ceil((n_cal + 1) * (1 - self.alpha)))
        if not 1 <= k <= n_cal:
            raise ValueError(f"Insufficient calibration examples: n={n_cal}, rank={k}")
        self.q_hat = float(np.partition(scores, k - 1)[k - 1])
        return self.q_hat

    def predict(
        self, q_low_test: np.ndarray, q_high_test: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.normalized:
            width = np.maximum(q_high_test - q_low_test, 1e-4)
            margin = self.q_hat * width
        else:
            margin = self.q_hat
        lower = q_low_test - margin
        upper = q_high_test + margin
        # 防止极端负裕量导致上下界交叉
        mid = 0.5 * (lower + upper)
        inverted = lower > upper
        lower = np.where(inverted, mid, lower)
        upper = np.where(inverted, mid, upper)
        return lower, upper


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """计算点预测指标（MAE, RMSE, MAPE, R2）与区间指标（PICP, PINAW, Winkler Score）。"""
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / np.clip(y_true, 1e-8, None))) * 100.0)
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    covered = (y_true >= lower) & (y_true <= upper)
    picp = float(np.mean(covered))

    width = upper - lower
    y_range = max(float(np.max(y_true) - np.min(y_true)), 1e-8)
    pinaw = float(np.mean(width) / y_range)

    penalty_low = np.where(y_true < lower, (2.0 / alpha) * (lower - y_true), 0.0)
    penalty_high = np.where(y_true > upper, (2.0 / alpha) * (y_true - upper), 0.0)
    winkler = float(np.mean(width + penalty_low + penalty_high))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE(%)": mape,
        "R2": r2,
        "PICP": picp,
        "PINAW": pinaw,
        "Winkler": winkler,
    }
