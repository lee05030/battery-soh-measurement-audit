import io
import os
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import savgol_filter


def extract_partial_cc_features(
    voltage: np.ndarray,
    charge_q: np.ndarray,
    v_min: float = 3.7,
    v_max: float = 4.0,
    num_points: int = 100,
    sg_window: int = 11,
    sg_poly: int = 3,
) -> Optional[np.ndarray]:
    """
    截取单个循环恒流充电(CC)曲线的 [v_min, v_max] 片段，重采样至 num_points 个等间距电压点。
    返回 [3, L]:
      - Channel 0: Delta_Q(V) = Q(V) - Q(v_min)
      - Channel 1: 平滑增量容量 IC(V) = dQ/dV (Savitzky-Golay 一阶微分)
      - Channel 2: 电压网格 V (提供电位位置先验，避免与 Delta_Q 共线)
    """
    if len(voltage) < sg_window:
        return None
    if np.nanmin(voltage) > v_min or np.nanmax(voltage) < v_max:
        return None

    mask = (voltage >= v_min - 0.05) & (voltage <= v_max + 0.05)
    v_seg = voltage[mask]
    q_seg = charge_q[mask]
    if len(v_seg) < sg_window:
        return None

    order = np.argsort(v_seg)
    v_seg, q_seg = v_seg[order], q_seg[order]
    v_unique, unique_idx = np.unique(v_seg, return_index=True)
    q_unique = q_seg[unique_idx]
    if len(v_unique) < sg_window or v_unique[0] > v_min or v_unique[-1] < v_max:
        return None

    v_grid = np.linspace(v_min, v_max, num_points, dtype=np.float32)
    q_interp = np.interp(v_grid, v_unique, q_unique).astype(np.float32)
    delta_q = q_interp - q_interp[0]

    dv = (v_max - v_min) / (num_points - 1)
    ic_curve = savgol_filter(
        delta_q, window_length=sg_window, polyorder=sg_poly, deriv=1, delta=dv
    ).astype(np.float32)

    return np.stack([delta_q, ic_curve, v_grid], axis=0)


def _parse_calce_date_key(name: str) -> Tuple[int, int, int, str]:
    """从 CALCE Excel 文件名（如 CS2_35_1_10_11.xlsx）解析 (年, 月, 日) 进行时间排序。"""
    stem = Path(name).stem
    m = re.search(r"(\d{1,2})_(\d{1,2})_(\d{2})$", stem)
    if m:
        month, day, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return (2000 + year, month, day, stem)
    return (9999, 99, 99, stem)


def _read_excel_channel_sheet(excel_source) -> Optional[pd.DataFrame]:
    """读取 CALCE Arbin Excel 中的 Channel_* 数据表。"""
    xls = pd.ExcelFile(excel_source)
    target_sheet = None
    for s in xls.sheet_names:
        if s.lower().startswith("channel"):
            target_sheet = s
            break
    if target_sheet is None and len(xls.sheet_names) > 1:
        target_sheet = xls.sheet_names[1]
    if target_sheet is None:
        return None
    return pd.read_excel(xls, sheet_name=target_sheet)
