"""Raw voltage perturbations and cycle-level audit. No training here."""

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from sklearn.isotonic import isotonic_regression
from src.data import MAT, CELLS, VOLTAGE, raw_oxford, raw_calce, features

METHODS = ("sort", "median", "sg", "iso", "sg_iso")
MIX = list(VOLTAGE)[:5]
WINDOWS = {"main": (3.70, 4.00), "high": (3.80, 4.10)}
EXTRA = ["CS2_33", "CS2_34"]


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


def iter_records(iterator, cell, limit):
    audit = []
    records = []
    for i, (source, cycle, y, v, q, reason) in enumerate(iterator):
        if not reason and not (np.isfinite(v).all() and np.isfinite(q).all() and np.isfinite(y)):
            reason = "nonfinite"
        if not reason and not 0.40 < np.float32(y) <= np.float32(1.08):
            reason = "soh_range"
        r = dict(
            cell=cell,
            record=i,
            source=source,
            cycle=cycle,
            soh=y,
            vmin=v.min() if len(v) else np.nan,
            vmax=v.max() if len(v) else np.nan,
            status=reason or "candidate",
            samples=len(v),
        )
        audit.append(r)
        if not reason:
            records.append((r, v, q))
        if limit and len(records) >= limit:
            break
    if len(records) < 10:
        raise ValueError(cell + " has too few eligible cycles")
    return audit, records


def ox_rows(records, cell, draws, diagnostic):
    ref = keep(records, WINDOWS["main"])
    cid = int(cell[4:])
    rng = np.random.default_rng([805, cid])
    mix = dict(zip(ref, rng.permutation(np.resize(MIX, len(ref)))))
    for r, v, q in records:
        i = r["record"]
        if i not in ref:
            continue
        for role in ["test"] if diagnostic else ["test", "cal", "train"]:
            if role == "test":
                specs = VOLTAGE
            elif role == "cal":
                specs = [mix[i]]
            else:
                specs = MIX[1:]
            for condition in specs:
                sigma, bias = VOLTAGE[condition]
                for draw in range(draws if sigma and role == "test" else 1):
                    stream = {"test": 42 + draw, "cal": 804, "train": 803}[role]
                    rng = np.random.default_rng([stream, cid, i])
                    z = v + bias / 1000 if not sigma else v + rng.normal(0, sigma / 1000, len(v))
                    noise = quality(z)
                    for method in METHODS if role == "test" else ("iso",):
                        x = transform(z, q, method)
                        if x is not None and not np.isfinite(x).all():
                            x = None
                        yield dict(
                            cell=cell,
                            record=i,
                            soh=np.float32(r["soh"]),
                            role=role,
                            method=method,
                            condition=condition,
                            draw=draw,
                            proxy_mV=noise,
                            band=int(np.digitize(noise, [1.5, 3.5])) if np.isfinite(noise) else -1,
                            reversal_pct=(
                                100 * np.mean(np.diff(x[0]) < 0) if x is not None else np.nan
                            ),
                            ic_mae=np.mean(abs(x[1] - ref[i][1])) if x is not None else np.nan,
                            q_mae=np.mean(abs(x[0] - ref[i][0])) if x is not None else np.nan,
                        ), x


def cal_rows(records):
    kept = {m: keep(records, w, True) for m, w in WINDOWS.items()}
    for r, v, q in records:
        i = r["record"]
        for method in WINDOWS:
            yield dict(
                cell=r["cell"],
                record=i,
                soh=np.float32(r["soh"]),
                vmin=r["vmin"],
                method=method,
                condition="clean",
                role="test",
                draw=0,
                band=-1,
                qc=int(r["status_" + str(WINDOWS[method][0])] == "kept"),
            ), kept[method].get(i)


def build(data, out, cells, smoke, external=None, diagnostic=False):
    mat = None
    for cell in cells:
        path = out / cell
        path.mkdir(exist_ok=True, parents=True)
        if (path / "ready").exists():
            continue
        print("Extract", cell, flush=True)
        ox = cell.startswith("Cell")
        if ox:
            if mat is None:
                mat = loadmat(data / MAT, simplify_cells=True)
            iterator = raw_oxford(mat[cell])
        else:
            root = external if cell in EXTRA else data
            iterator = raw_calce(root / (cell + ".zip"), smoke)
        audit, records = iter_records(iterator, cell, 22 if smoke else None)
        rows = []
        xs = []
        for r, x in (
            ox_rows(records, cell, 1 if diagnostic else 2 if smoke else 5, diagnostic)
            if ox
            else cal_rows(records)
        ):
            r["valid"] = int(x is not None)
            r["idx"] = len(xs) if x is not None else -1
            if x is not None:
                xs.append(x)
            rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(path / "features.csv", index=False)
        pd.DataFrame(audit).to_csv(path / "audit.csv", index=False)
        if not diagnostic:
            np.save(path / "X.npy", np.stack(xs))
        (path / "ready").write_text("ok")


def diagnostics(out, cells):
    df = pd.concat(pd.read_csv(out / c / "features.csv") for c in cells)
    df = df[df.role == "test"]
    g = df.groupby(["condition", "method", "cell", "draw"]).agg(
        attempts=("valid", "size"),
        valid=("valid", "sum"),
        reversal_pct=("reversal_pct", "mean"),
        ic_mae=("ic_mae", "mean"),
        q_mae=("q_mae", "mean"),
        proxy_mV=("proxy_mV", "median"),
    )
    g.to_csv(out / "diagnostic_cells.csv")
    result = g.groupby(level=[0, 1, 2]).mean().groupby(level=[0, 1]).mean()
    result.to_csv(out / "diagnostic_macro.csv")
    print(result.loc[["clean", "noise_5mV"]].round(5).to_string())
