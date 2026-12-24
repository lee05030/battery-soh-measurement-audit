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
                yield member, str(cycle), (dc.max() - dc.min()) / 1.1, v, q, reason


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


def prepare(data, out, smoke):
    audit, examples = [], {}
    counts = []
    for ds, names in CELLS.items():
        mat = loadmat(data / MAT, simplify_cells=True) if ds == "oxford" else None
        for cell in names[:3] if smoke else names:
            print("Extract", ds, cell, flush=True)
            iterator = raw_oxford(mat[cell]) if mat else raw_calce(data / (cell + ".zip"), smoke)
            records = []
            for i, (source, cycle, soh, v, q, reason) in enumerate(iterator):
                if not reason and (
                    not np.isfinite(v).all() or not np.isfinite(q).all() or not np.isfinite(soh)
                ):
                    reason = "nonfinite"
                if not reason and not 0.40 < np.float32(soh) <= np.float32(1.08):
                    reason = "soh_range"
                row = dict(
                    dataset=ds,
                    cell=cell,
                    record=i,
                    source=source,
                    cycle=cycle,
                    soh=soh,
                    cc_samples=len(v),
                    vmin=v.min() if len(v) else None,
                    vmax=v.max() if len(v) else None,
                    status=reason or "candidate",
                )
                audit.append(row)
                if not reason:
                    records.append((row, v, q))
                if smoke and len(records) >= 22:
                    break
            # Use the original jump rule on the main window. Keep the exact cohort for voltage stress tests.
            for key, window in WINDOWS.items():
                candidates = []
                for row, v, q in records:
                    x = features(v, q, *window)
                    if x is None or not np.isfinite(x).all():
                        row[key] = "window_failed"
                    else:
                        candidates.append((row, v, q, x))
                if not candidates:
                    raise ValueError(f"No candidates for {cell}/{key}")
                last = float(np.median(np.array([t[0]["soh"] for t in candidates[:5]], np.float32)))
                valid = []
                for row, v, q, x in candidates:
                    y = float(np.float32(row["soh"]))
                    if abs(y - last) > 0.08:
                        row[key] = "jump"
                        continue
                    last = y
                    row[key] = "kept"
                    valid.append((row, v, q, x))
                if len(valid) < 10:
                    raise ValueError(f"Too few valid records for {cell}/{key}: {len(valid)}")
                prefix = f"{ds}__{key}__{cell}__"
                examples[prefix + "X"] = np.stack([a[3] for a in valid])
                examples[prefix + "y"] = np.array([a[0]["soh"] for a in valid], np.float32)
                examples[prefix + "id"] = np.array([a[0]["record"] for a in valid])
                counts.append(
                    dict(
                        dataset=ds,
                        cell=cell,
                        window=key,
                        candidates=len(records),
                        extracted=len(candidates),
                        kept=len(valid),
                        min_soh=examples[prefix + "y"].min(),
                        max_soh=examples[prefix + "y"].max(),
                    )
                )
                if key == "main" and ds == "oxford":
                    for label, (noise, bias) in VOLTAGE.items():
                        if label == "clean":
                            continue
                        pert = []
                        for r, v, q, _ in valid:
                            # Same random draw across noise levels for a paired dose response.
                            rng = np.random.default_rng([42, int(cell[4:]), r["record"]])
                            vp = (
                                v
                                + bias / 1000.0
                                + (rng.normal(size=v.shape) * noise / 1000.0 if noise else 0.0)
                            )
                            xp = features(vp, q, *window)
                            ok = xp is not None and np.isfinite(xp).all()
                            r[label] = int(ok)
                            pert.append(xp if ok else np.full((3, 100), np.nan, np.float32))
                        examples[prefix + label] = np.stack(pert)
    df = pd.DataFrame(audit)
    df.loc[df.status == "candidate", "status"] = df["main"]
    df.to_csv(out / "records.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "counts.csv", index=False)
    with (out / "features.part").open("wb") as f:
        np.savez_compressed(f, **examples)
    (out / "features.part").replace(out / "features.npz")


def read_cells(cache, ds, key):
    prefix = f"{ds}__{key}__"
    cells = {}
    for k in cache.files:
        if k.startswith(prefix):
            _, _, cell, field = k.split("__")
            cells.setdefault(cell, {})[field] = cache[k]
    for d in cells.values():
        assert d["X"].shape == (len(d["y"]), 3, 100) and np.isfinite(d["X"]).all()
        assert len(set(d["id"])) == len(d["y"]) and np.isfinite(d["y"]).all()
    return cells
