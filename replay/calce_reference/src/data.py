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


def raw_calce(path, smoke):
    with zipfile.ZipFile(path) as z:
        members = sorted(
            [
                n
                for n in z.namelist()
                if n.lower().endswith(".xlsx")
                and not Path(n).name.startswith("~$")
                and "__MACOSX" not in n
            ],
            key=_parse_calce_date_key,
        )
        if not members:
            raise ValueError(f"No Excel sheets in {path}")
        for member in members:
            df = _read_excel_channel_sheet(io.BytesIO(z.read(member)))
            if df is None or "Cycle_Index" not in df:
                raise ValueError(f"Invalid channel in {member}")
            for cycle, d in df.groupby("Cycle_Index", sort=True):
                dc = d.loc[d["Current(A)"] < -0.1, "Discharge_Capacity(Ah)"]
                cc = d[d["Current(A)"] > 0.40]
                v = cc["Voltage(V)"].to_numpy(float)
                q = cc["Charge_Capacity(Ah)"].to_numpy(float)
                reason = (
                    "short_discharge" if len(dc) < 10 else "short_charge" if len(v) < 15 else ""
                )
                if not reason and np.ptp(v) < 0.30:
                    reason = "incomplete_charge"
                # Use the last logged pre-discharge counter in this workbook cycle.
                # Verify against the full cycle span, while retaining the original QC rules.
                capacity = np.nan
                if not reason:
                    start = np.flatnonzero(d["Current(A)"].to_numpy() < -0.1)[0]
                    counter = d["Discharge_Capacity(Ah)"].to_numpy(float)
                    if start == 0 or not np.isfinite(counter[start-1]):
                        reason = "no_pre_discharge_reference"
                    elif np.min(np.diff(counter)) < -1e-5:
                        reason = "counter_reset_within_cycle"
                    else:
                        capacity = dc.max() - counter[start-1]
                yield member, str(cycle), capacity / 1.1, v, q, reason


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
