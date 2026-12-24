"""Raw data -> audited cells. No previous experiment files are read."""

from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from src.features import (
    extract_partial_cc_features as features,
    _parse_calce_date_key,
    _read_excel_channel_sheet,
)

MAT = "Oxford_Battery_Degradation_Dataset_1.mat"
WINDOWS = {
    "main": (3.7, 4.0),
    "360_390": (3.6, 3.9),
    "380_410": (3.8, 4.1),
    "375_395": (3.75, 3.95),
}
CELLS = {"calce": [f"CS2_{i}" for i in range(35, 39)], "oxford": [f"Cell{i}" for i in range(1, 9)]}
VOLTAGE = {
    "clean": (0, 0),
    **{f"noise_{n}mV": (n, 0) for n in (1, 2, 5, 10)},
    **{f"bias_{b:+d}mV": (0, b) for b in (-5, -2, 2, 5)},
}


def raw_oxford(cell):
    for cycle, d in sorted(cell.items()):
        if not cycle.startswith("cyc"):
            continue
        if not isinstance(d, dict) or not {"C1ch", "C1dc"} <= d.keys():
            yield MAT, cycle, np.nan, np.array([]), np.array([]), "missing_C1"
            continue
        soh = np.nanmax(np.abs(d["C1dc"]["q"])) / 740.0
        yield MAT, cycle, soh, np.asarray(d["C1ch"]["v"], float), np.asarray(
            d["C1ch"]["q"], float
        ) / 1000.0, ""
