"""Parallel 3-seed frozen LightTCN verification for E3a (physical-span-matched SG),
E3b (multi-stride & anti-aliased block-averaged 15x downsampling), and E7 (AR(1) correlated noise)
on Oxford (8 cells, 200 epochs, outer-LOCO).

Uses 8 parallel workers (1 PyTorch thread each) to finish 24 outer-LOCO models in ~3.5 minutes.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import savgol_filter
from sklearn.isotonic import isotonic_regression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import extract_partial_cc_features
from src.sensor import cohort as load_cohort, white

DATA_DIR = ROOT / "datasets"
OUT = ROOT / "outputs" / "control_audits"
OUT.mkdir(parents=True, exist_ok=True)


def recon(v: np.ndarray, q: np.ndarray, method: str) -> np.ndarray | None:
    if method == "sort":
        return extract_partial_cc_features(v, q, 3.7, 4.0)
    if method == "iso":
        v_iso = isotonic_regression(v, increasing=True)
        vu, idx, cnt = np.unique(v_iso, return_index=True, return_counts=True)
        qu = np.add.reduceat(q, idx) / cnt
        return extract_partial_cc_features(vu, qu, 3.7, 4.0)
    if method.startswith("sg_"):
        win = int(method.split("_")[1])
        if len(v) < win:
            return None
        v_sg = savgol_filter(v, win, 3)
        return extract_partial_cc_features(v_sg, q, 3.7, 4.0)
    raise ValueError(method)


def block_avg(arr: np.ndarray, k: int) -> np.ndarray:
    n = (len(arr) // k) * k
    return arr[:n].reshape(-1, k).mean(axis=1)


def ar1_noise(z: np.ndarray, rho: float) -> np.ndarray:
    if rho == 0.0:
        return z
    e = np.empty_like(z)
    e[0] = z[0]
    s = np.sqrt(1.0 - rho**2)
    for i in range(1, len(z)):
        e[i] = rho * e[i - 1] + s * z[i]
    return e


def _worker_train_and_eval(args):
    cell, seed, X_tr, y_tr, test_bundles, eval_tasks = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT))
    from src.engine import fit, infer

    dev = torch.device("cpu")
    net, mu, sd, _ = fit(X_tr[None, ...], y_tr, dev, epochs=200, seed=seed)

    rows = []
    for task_name, cond, method, X_te, y_te in eval_tasks:
        pred = infer(net, X_te, mu, sd, dev)
        # Split back into 5 draws (or 1 draw for clean)
        n_c = len(test_bundles)
        n_draws = len(y_te) // n_c
        rmses = []
        for d in range(n_draws):
            sl = slice(d * n_c, (d + 1) * n_c)
            err = pred[sl, 1] - y_te[sl]
            rmses.append(100.0 * float(np.sqrt(np.mean(err**2))))
        rows.append(dict(
            task=task_name, condition=cond, method=method, cell=cell, seed=seed,
            rmse_pp=float(np.mean(rmses)),
        ))
    return rows


def main() -> None:
    t0 = time.perf_counter()
    mat = loadmat(DATA_DIR / "Oxford_Battery_Degradation_Dataset_1.mat", simplify_cells=True)
    cells = [f"Cell{i}" for i in range(1, 9)]
    ox = {}
    for c in cells:
        sel = load_cohort(DATA_DIR, c, mat, smoke=False)
        ox[c] = [(r, v, q, x_clean) for r, v, q, t, x_clean in sel]

    print("Precomputing paired feature tensors for E3a, E3b, and E7...", flush=True)
    # Build eval feature arrays per cell once (shared across 3 seeds!)
    eval_by_cell = {c: [] for c in cells}

    # 0) Clean control (reproducibility sanity check)
    for c in cells:
        X_c = np.stack([x_cl for _, _, _, x_cl in ox[c]]).astype(np.float32)
        y_c = np.asarray([r["soh"] for r, *_ in ox[c]], dtype=np.float32)
        eval_by_cell[c].append(("clean_check", "clean", "sort", X_c, y_c))

    # 1) E3a: Oxford native physical-span SG sweep M in {21, 51, 101, 151, 201, 301} + PAVA + sort at 5 & 10 mV
    e3a_methods = ["sort", "sg_21", "sg_51", "sg_101", "sg_151", "sg_201", "sg_301", "iso"]
    for cond, sd_v in [("noise_5mV", 0.005), ("noise_10mV", 0.010)]:
        for c in cells:
            recs = ox[c]
            y_all = np.tile(np.asarray([r["soh"] for r, *_ in recs], dtype=np.float32), 5)
            X_dict = {m: [] for m in e3a_methods}
            for draw in range(5):
                for r, v, q, _ in recs:
                    z = v + white(c, r["record"], 42 + draw, len(v)) * sd_v
                    for m in e3a_methods:
                        X_dict[m].append(recon(z, q, m))
            for m in e3a_methods:
                eval_by_cell[c].append(("e3a_span", cond, m, np.stack(X_dict[m]).astype(np.float32), y_all))

    # 2) E3b + E7: Multi-stride (1, 3, 5, 10, 15, 20), anti-aliased 15x, and AR(1) rho=0.5, 0.9 at 5 mV
    cfgs = [
        ("stride_3", 3, "sub", 0.0),
        ("stride_5", 5, "sub", 0.0),
        ("stride_10", 10, "sub", 0.0),
        ("stride_15", 15, "sub", 0.0),
        ("stride_20", 20, "sub", 0.0),
        ("avg_15_antialias", 15, "avg", 0.0),
        ("ar1_rho0.5_s1", 1, "sub", 0.5),
        ("ar1_rho0.9_s1", 1, "sub", 0.9),
        ("ar1_rho0.5_s15", 15, "sub", 0.5),
        ("ar1_rho0.9_s15", 15, "sub", 0.9),
    ]
    for cfg_name, stride, mode, rho in cfgs:
        m_match = max(21, int(round(300.0 / stride)) + 1)
        if m_match % 2 == 0:
            m_match += 1
        meths = ["sort", "sg_21", f"sg_{m_match}", "iso"] if m_match != 21 else ["sort", "sg_21", "iso"]
        for c in cells:
            recs = ox[c]
            y_all = np.tile(np.asarray([r["soh"] for r, *_ in recs], dtype=np.float32), 5)
            X_dict = {m: [] for m in meths}
            for draw in range(5):
                for r, v, q, _ in recs:
                    eps = ar1_noise(white(c, r["record"], 42 + draw, len(v)), rho) * 0.005
                    z = v + eps
                    if mode == "avg":
                        z_s, q_s = block_avg(z, stride), block_avg(q, stride)
                    else:
                        z_s, q_s = z[::stride], q[::stride]
                    for m in meths:
                        X_dict[m].append(recon(z_s, q_s, m))
            for m in meths:
                role_m = "sg_matched" if (m == f"sg_{m_match}" and m_match != 21) else m
                eval_by_cell[c].append((cfg_name, "noise_5mV", role_m, np.stack(X_dict[m]).astype(np.float32), y_all))

    print(f"Feature precompute done in {time.perf_counter()-t0:.1f} s. Launching 24 parallel LightTCN fits (3 seeds x 8 cells)...", flush=True)

    jobs = []
    for seed in [42, 43, 44]:
        for c in cells:
            X_tr = np.stack([x_cl for oc in cells if oc != c for _, _, _, x_cl in ox[oc]]).astype(np.float32)
            y_tr = np.asarray([r["soh"] for oc in cells if oc != c for r, *_ in ox[oc]], dtype=np.float32)
            jobs.append((c, seed, X_tr, y_tr, ox[c], eval_by_cell[c]))

    all_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker_train_and_eval, jobs):
            all_rows.extend(res)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "lighttcn_e3_e7_raw.csv", index=False)

    # Aggregate: cell-equal mean per seed, then mean +/- SD across 3 seeds
    seed_means = df.groupby(["task", "condition", "method", "seed"])["rmse_pp"].mean().reset_index()
    summary = seed_means.groupby(["task", "condition", "method"]).agg(
        rmse_pp=("rmse_pp", "mean"),
        rmse_pp_sd=("rmse_pp", lambda s: float(s.std(ddof=1))),
    ).reset_index()
    summary.to_csv(OUT / "lighttcn_e3_e7_summary.csv", index=False)
    print(f"\nFinished all 24 LightTCN fits & evaluations in {time.perf_counter()-t0:.1f} s.")
    print("=== LightTCN E3a (Oxford Native Physical-Span SG vs PAVA) ===")
    print(summary[summary["task"].isin(["clean_check", "e3a_span"])].to_string(index=False))
    print("\n=== LightTCN E3b & E7 (Multi-stride, Anti-aliased 15x, AR(1) at 5 mV) ===")
    print(summary[~summary["task"].isin(["clean_check", "e3a_span"])].to_string(index=False))


if __name__ == "__main__":
    main()
