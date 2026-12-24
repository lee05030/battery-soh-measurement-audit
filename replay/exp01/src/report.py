"""Independent scoring from saved out-of-cell predictions."""

import numpy as np
import pandas as pd
from src.engine import MAIN
from src.data import VOLTAGE
from src.conformal import compute_all_metrics

GROUP = ["dataset", "task", "window", "method", "condition"]
SCORES = ["MAE", "RMSE", "MAPE(%)", "R2", "PICP", "PINAW", "MPIW", "Winkler", "Extract_Rate"]


def score(frame):
    x = frame[frame.extracted]
    values = dict(N_total=len(frame), N=len(x), Extract_Rate=len(x) / len(frame))
    if not len(x):
        return values
    y, p = x.y.to_numpy(), x.pred.to_numpy()
    interval = x.low.notna().any()
    l, h = (x.low.to_numpy(), x.high.to_numpy()) if interval else (p, p)
    if not np.isfinite([y, p, l, h]).all() or (l > h).any():
        raise ValueError("Invalid intervals")
    values.update(compute_all_metrics(y, p, l, h))
    values["MPIW"] = np.mean(h - l)
    if not interval:
        for k in ["PICP", "PINAW", "MPIW", "Winkler"]:
            values[k] = np.nan
    if np.ptp(y) < 1e-8:
        values["PINAW"] = values["R2"] = np.nan
    return values


def aggregate(df, extra=None):
    groups = GROUP + (extra or [])
    fold_keys = groups + ["seed", "cell"]
    folds = pd.DataFrame(
        [
            {**dict(zip(fold_keys, keys)), **score(d)}
            for keys, d in df.groupby(fold_keys, sort=False)
        ]
    )
    by_seed = folds.groupby(groups + ["seed"], as_index=False)[SCORES].mean()
    g = by_seed.groupby(groups)
    summary = g[SCORES].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary["seeds"] = g.size()
    counts = (
        folds.groupby(groups + ["seed"])
        .agg(cells=("cell", "size"), records=("N_total", "sum"), extracted=("N", "sum"))
        .reset_index()
    )
    return (
        folds,
        by_seed,
        summary.join(counts.groupby(groups)[["cells", "records", "extracted"]].min()).reset_index(),
    )


def summarize(out, protocol):
    folders = [out / "folds" / key for key in protocol["jobs"]]

    def merge(file):
        return pd.concat([pd.read_csv(p / file) for p in folders], ignore_index=True)

    splits = merge("splits.csv")
    for row in splits.itertuples():
        train = set(row.train.split("|"))
        if row.cell in train or row.calibration in train or row.calibration == row.cell:
            raise ValueError(f"Invalid split {row}")
    splits.to_csv(out / "splits.csv", index=False)
    df = merge("predictions.csv.gz")
    if df.duplicated(GROUP + ["cell", "record", "seed"]).any():
        raise ValueError("Duplicate held-out predictions")
    if not df.extracted.equals(df.pred.notna()):
        raise ValueError("Missing predictions")
    df.to_csv(out / "predictions.csv.gz", index=False)
    folds, by_seed, summary = aggregate(df)
    folds.to_csv(out / "metrics_per_fold.csv", index=False)
    by_seed.to_csv(out / "metrics_per_seed.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    main = summary.query("task=='main' and condition=='clean'")
    main.to_csv(out / "main.csv", index=False)
    summary.query("task=='voltage'").to_csv(out / "voltage.csv", index=False)
    summary.query("task=='main' and method==@MAIN").to_csv(out / "feature_noise.csv", index=False)
    percell = (
        folds.query("task=='main' and condition=='clean'")
        .groupby(["dataset", "method", "cell"], as_index=False)[["N"] + SCORES]
        .mean()
    )
    percell.to_csv(out / "per_cell.csv", index=False)
    p = df.query("method==@MAIN and condition=='clean' and task=='main'").copy()
    p["stage"] = np.select([p.y >= 0.90, p.y >= 0.80], ["early", "middle"], default="late")
    stages = p.groupby(["dataset", "seed", "cell", "stage"]).y.transform("size")
    stage_folds, _, stage_summary = aggregate(p[stages >= 3], ["stage"])
    stage_folds.to_csv(out / "stages_by_cell.csv", index=False)
    stage_summary.to_csv(out / "stages.csv", index=False)
    w = df.query("method==@MAIN and condition=='clean' and task!='voltage'").copy()
    matched = w.groupby(["dataset", "seed", "cell", "record"]).window.transform("nunique") == len(
        protocol["windows"]
    )
    wf, _, ws = aggregate(w[matched])
    wf.to_csv(out / "window_paired_folds.csv", index=False)
    ws.to_csv(out / "window_paired.csv", index=False)
    summary.query(
        "task=='window' or (task=='main' and condition=='clean' and method==@MAIN)"
    ).to_csv(out / "window_all.csv", index=False)
    if set(summary.query("task=='voltage'").condition) != set(VOLTAGE):
        raise RuntimeError("Missing voltage condition")
    for ds, n in [("calce", 4), ("oxford", 8)]:
        n = 3 if protocol["mode"] == "smoke" else n
        m = main[main.dataset == ds]
        if (m.cells != n).any() or len(m) != 15:
            raise RuntimeError(f"Check model/cell counts in {ds}: {len(m)} methods")
    from src.figures import render

    render(out, protocol, df, summary)
