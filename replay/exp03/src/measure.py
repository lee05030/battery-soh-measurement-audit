"""Raw voltage perturbations and cycle-level audit. No training here."""

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from sklearn.isotonic import isotonic_regression
from src.data import MAT, CELLS, VOLTAGE, raw_oxford, features

METHODS = ("sort", "median", "sg", "iso", "sg_iso")
MIX = list(VOLTAGE)[:5]
WINDOWS = {"main": (3.70, 4.00), "high": (3.80, 4.10)}



def quality(v):
    # Restrict the second differences to consecutive measured samples in a buffered band.
    mask = (v >= 3.65) & (v <= 4.05)
    d = np.diff(v, n=2)[mask[:-2] & mask[1:-1] & mask[2:]]
    if len(d) < 10:
        return np.nan
    return 1000 * np.median(abs(d - np.median(d))) / (0.67448975 * np.sqrt(6))


def transform(v, q, method):
    if method == "median":
        v = median_filter(v, 5, mode="nearest")
    if method in ("sg", "sg_iso"):
        if len(v) < 21:
            return None
        v = savgol_filter(v, 21, 3)
    if method in ("iso", "sg_iso"):
        v = isotonic_regression(v, increasing=True)
        v, idx, cnt = np.unique(v, return_index=True, return_counts=True)
        q = np.add.reduceat(q, idx) / cnt
    return features(v, q, 3.7, 4.0)


def keep(records, window, include_jump=False):
    good = []
    for r, v, q in records:
        x = features(v, q, *window)
        if x is not None and np.isfinite(x).all():
            good.append((r, x))
        else:
            r["status_" + str(window[0])] = "window_failed"
    last = np.median([np.float32(r["soh"]) for r, x in good[:5]]) if good else 0
    kept = {}
    for r, x in good:
        y = float(np.float32(r["soh"]))
        ok = abs(y - last) <= 0.08
        r["status_" + str(window[0])] = "kept" if ok else "jump"
        if ok:
            last = y
        if ok or include_jump:
            kept[r["record"]] = x
    return kept


