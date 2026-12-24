"""Metrics in percentage points. Failed windows remain in the denominator."""

import pandas as pd
import numpy as np

KEY = ["dataset", "variant", "method", "calibration", "condition", "cohort", "stage"]
METRICS = [
    "attempts",
    "usable",
    "yield_pct",
    "rmse_pp",
    "mae_pp",
    "picp_pct",
    "mpiw_pp",
    "winkler_pp",
]


def metrics(df):
    a = df[df.valid == 1]
    if len(a) == 0:
        return [len(df), 0, 0] + [np.nan] * 5
    y = a.soh.to_numpy()
    pred = a.mid.to_numpy()
    lower = a.lower.to_numpy()
    upper = a.upper.to_numpy()
    if not np.isfinite([pred, lower, upper, y]).all() or (lower > upper).any():
        raise ValueError("invalid prediction interval")
    width = upper - lower
    miss = np.maximum(0, np.maximum(lower - y, y - upper))
    return [
        len(df),
        len(a),
        100 * len(a) / len(df),
        100 * np.sqrt(np.mean((y - pred) ** 2)),
        100 * np.mean(abs(y - pred)),
        100 * np.mean(miss == 0),
        100 * np.mean(width),
        100 * np.mean(width + 40 * miss),
    ]


def report_fold(df):
    if df.duplicated(["method", "calibration", "condition", "draw", "record"]).any():
        raise ValueError("duplicate predictions")
    ox = df.dataset.iloc[0] == "oxford"
    if ox and df.variant.iloc[0] == "frozen":
        df["paired"] = df.groupby(["record", "condition", "draw"]).valid.transform("min")
    rows = []
    for key, g in df.groupby(
        ["dataset", "variant", "method", "calibration", "condition", "seed", "cell", "draw"]
    ):
        if ox:
            cohorts = {"eligible": g}
        else:
            scored = g.copy()
            scored["valid"] = scored.valid * scored.qc
            cohorts = {"eligible": g, "label_qc": scored, "common": g[g.common == 1]}
            if key[2] == "route":
                cohorts["fallback"] = g[g.branch == "high"]
        if "paired" in g:
            cohorts["common"] = g[g.paired == 1]
        for cohort, a in cohorts.items():
            stages = {"all": a}
            if not ox:
                stages.update(
                    ge90=a[a.soh >= 0.90],
                    mid80=a[(a.soh >= 0.80) & (a.soh < 0.90)],
                    lt80=a[a.soh < 0.80],
                )
            for stage, d in stages.items():
                if len(d):
                    rows.append([*key, cohort, stage, *metrics(d)])
    return pd.DataFrame(
        rows, columns=KEY[:5] + ["seed", "cell", "draw", "cohort", "stage"] + METRICS
    )


def summarize(out, folders):
    df = pd.concat([pd.read_csv(f / "metrics.csv") for f in folders], ignore_index=True)
    df.to_csv(out / "draws.csv", index=False)
    cells = df.groupby(KEY + ["seed", "cell"])[METRICS].mean().reset_index()
    cells.to_csv(out / "cells.csv", index=False)
    g = cells.groupby(KEY + ["seed"])
    seeds = g[METRICS].mean()
    seeds["cells_total"] = g.size()
    seeds["cells_scored"] = g.rmse_pp.count()
    seeds["worst_picp_pct"] = g.picp_pct.min()
    seeds["n_attempted_total"] = g.attempts.sum()
    seeds["n_usable_total"] = g.usable.sum()
    seeds.to_csv(out / "seeds.csv")
    summary = seeds.groupby(level=KEY).agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(out / "summary.csv")
    keys = ["dataset", "seed", "cell", "condition", "draw", "cohort", "stage"]
    pairs = []
    comparisons = [
        (
            "preprocessing",
            ("frozen", "iso", "normalized"),
            ("frozen", "sort", "normalized"),
            "common",
        ),
        (
            "augmentation",
            ("augmented", "iso", "normalized"),
            ("retrained", "iso", "normalized"),
            "eligible",
        ),
        ("quality", ("augmented", "iso", "quality"), ("augmented", "iso", "mixed"), "eligible"),
        (
            "route",
            ("windows", "route", "normalized"),
            ("windows", "main", "normalized"),
            "eligible",
        ),
    ]
    for name, trial, control, cohort in comparisons:

        def pick(v):
            a, b, c = v
            return df[
                (df.variant == a) & (df.method == b) & (df.calibration == c) & (df.cohort == cohort)
            ].set_index(keys)

        a, b = pick(trial), pick(control)
        if a.empty:
            continue
        delta = a[METRICS] - b[METRICS]
        delta["absolute_coverage_gap_change_pp"] = abs(a.picp_pct - 95) - abs(b.picp_pct - 95)
        delta["comparison"] = name
        pairs.append(delta.reset_index())
    pd.concat(pairs, ignore_index=True).to_csv(out / "paired_deltas.csv", index=False)
