"""Parallel 3-seed LightTCN P1/P2 control experiments (8 parallel CPU workers):

Part A — Oxford outer-LOCO frozen LightTCN (8 cells x 3 seeds, 200 epochs):
  1. Equal physical time-window SG at 1 Hz: M=21 (20 s), M=301 (300 s), M=601 (600 s) at 5 & 10 mV.
  2. 2x2 Noise-variance-matched vs anti-aliased 15x downsampling decomposition (PAVA & SG-21) at 5 & 10 mV:
       - inst_full:        15x instantaneous decimation (sigma_eff = sigma_V)
       - block15_nat:      15x block-average of noisy 1 Hz trace (sigma_eff = sigma_V / sqrt(15))
       - block15_varmatch: 15x block-average of clean 1 Hz trace + post-avg sigma_V (sigma_eff = sigma_V)
       - inst_varmatch:    15x instantaneous decimation at matched sigma_V / sqrt(15)
  3. Downstream tie-handling ablation: sort_first vs sort_mean vs pava_mean at clean, 5 mV, 10 mV, ADC 5 mV (1x & 15x).

Part B — CALCE nested outer/inner-LOCO frozen LightTCN + CQR-r (4 cells x 3 inner x 3 seeds, 250 epochs):
  1. Three-cohort sensitivity (Eligible N=2,474; Protocol-QC I_end<=0.10 A N=2,403; Jump-QC N=2,401)
     for BOTH all cycles AND late-life SOH < 80% subgroup (153 / 121 / 120 cycles),
     across clean, 5 mV, 10 mV, ADC 5 mV, and methods: sort_first, sort_mean, pava_mean, sg_11 (300 s), sg_21 (600 s).
     Reports full nested-LOCO CQR-r metrics: RMSE, PICP, Min PICP, MPIW, Winkler, and yield.

Part C — Exact shared-sensor vs feature-only vs reference-only current error propagation directly from
  formal nested-LOCO predictions in exp03_COMPLETE.zip (zero retraining, exact match to formal CQR-r intervals).
"""
from __future__ import annotations

import io
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import savgol_filter
from sklearn.isotonic import isotonic_regression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import _parse_calce_date_key
from src.sensor import cohort as load_cohort, white

OUT = ROOT / "outputs" / "replay_controls"
OUT.mkdir(parents=True, exist_ok=True)


def extract_tie(v: np.ndarray, q: np.ndarray, tie_mode: str = "first", v_min: float = 3.7, v_max: float = 4.0) -> np.ndarray | None:
    if len(v) < 11 or np.nanmin(v) > v_min or np.nanmax(v) < v_max:
        return None
    m = (v >= v_min - 0.05) & (v <= v_max + 0.05)
    vs, qs = v[m], q[m]
    if len(vs) < 11:
        return None
    order = np.argsort(vs, kind="mergesort")
    vs, qs = vs[order], qs[order]
    if tie_mode == "first":
        vu, idx = np.unique(vs, return_index=True)
        qu = qs[idx]
    else:
        vu, idx, cnt = np.unique(vs, return_index=True, return_counts=True)
        qu = np.add.reduceat(qs, idx) / cnt
    if len(vu) < 11 or vu[0] > v_min or vu[-1] < v_max:
        return None
    vg = np.linspace(v_min, v_max, 100, dtype=np.float32)
    qi = np.interp(vg, vu, qu).astype(np.float32)
    dq = qi - qi[0]
    ic = savgol_filter(dq, window_length=11, polyorder=3, deriv=1, delta=(v_max - v_min) / 99.0).astype(np.float32)
    return np.stack([dq, ic, vg], axis=0)


def recon(v: np.ndarray, q: np.ndarray, mode: str) -> np.ndarray | None:
    if mode == "sort_first":
        return extract_tie(v, q, "first")
    if mode == "sort_mean":
        return extract_tie(v, q, "mean")
    if mode == "pava_mean":
        vi = isotonic_regression(v, increasing=True)
        vu, idx, cnt = np.unique(vi, return_index=True, return_counts=True)
        qu = np.add.reduceat(q, idx) / cnt
        return extract_tie(vu, qu, "first")
    if mode.startswith("sg_"):
        w = int(mode.split("_")[1])
        if len(v) < w:
            return None
        return extract_tie(savgol_filter(v, w, 3), q, "first")
    raise ValueError(mode)


def block_avg(arr: np.ndarray, k: int) -> np.ndarray:
    n = (len(arr) // k) * k
    return arr[:n].reshape(-1, k).mean(axis=1)


def _train_one(x_tr: np.ndarray, y_tr: np.ndarray, epochs: int, seed: int):
    import random
    import torch
    from src.net import PinballLoss, TCNQuantileNet

    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    mu = x_tr.mean((0, 2), keepdims=True).astype(np.float32)
    sd = (x_tr.std((0, 2), keepdims=True) + 1e-8).astype(np.float32)
    xt = torch.as_tensor((x_tr - mu) / sd, dtype=torch.float32)
    yt = torch.as_tensor(y_tr, dtype=torch.float32)

    net = TCNQuantileNet()
    crit = PinballLoss()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        perm = torch.randperm(len(yt))
        for idx in perm.split(64):
            opt.zero_grad(set_to_none=True)
            loss = crit(net(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    return net, mu, sd


def _infer_one(net, x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    import torch
    with torch.no_grad():
        xt = torch.as_tensor((x - mu) / sd, dtype=torch.float32)
        out = net(xt).numpy()
    return np.sort(out, axis=1)


# ==============================================================================
# PART A: OXFORD OUTER-LOCO CONTROLS (24 parallel jobs)
# ==============================================================================
def _oxford_worker(args):
    cell, seed, x_tr, y_tr, eval_specs = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    net, mu, sd = _train_one(x_tr, y_tr, epochs=200, seed=seed + int(cell[4:]) * 100)
    rows = []
    for task, cond, mode, draw, x_te, y_te, n_att in eval_specs:
        if len(x_te) == 0:
            rows.append(dict(cell=cell, seed=seed, task=task, condition=cond, method=mode, draw=draw,
                             n_att=n_att, n_ok=0, yield_pct=0.0, rmse_pp=np.nan, bias_pp=np.nan))
            continue
        p = _infer_one(net, x_te, mu, sd)
        diff = 100.0 * (p[:, 1] - y_te)
        rows.append(dict(
            cell=cell, seed=seed, task=task, condition=cond, method=mode, draw=draw,
            n_att=n_att, n_ok=len(y_te), yield_pct=100.0 * len(y_te) / n_att,
            rmse_pp=float(np.sqrt(np.mean(diff ** 2))), bias_pp=float(np.mean(diff)),
        ))
    return rows


def run_oxford_controls() -> None:
    t0 = time.time()
    print("\n=== PART A: Oxford outer-LOCO P1/P2 LightTCN controls ===")
    mat = loadmat(ROOT / "datasets" / "Oxford_Battery_Degradation_Dataset_1.mat", simplify_cells=True)
    cells = [f"Cell{i}" for i in range(1, 9)]
    cohorts = {c: load_cohort(ROOT / "datasets", c, mat, False) for c in cells}

    # Pre-extract all test feature arrays per cell once (shared across 3 seeds)
    cell_evals = {}
    for c in cells:
        recs = cohorts[c]
        n_att = len(recs)
        specs = []
        # 1. Equal-time SG (M=21, 301, 601) + PAVA at 1 Hz, 5 & 10 mV
        for sd_mV in (5, 10):
            cond = f"noise_{sd_mV}mV"
            for draw in range(5):
                for mode in ("pava_mean", "sg_21", "sg_301", "sg_601"):
                    xs, ys = [], []
                    for r, v, q, t, _ in recs:
                        vn = v + white(c, r["record"], 42 + draw, len(v)) * (sd_mV / 1000.0)
                        x = recon(vn, q, mode)
                        if x is not None and np.isfinite(x).all():
                            xs.append(x)
                            ys.append(r["soh"])
                    specs.append(("equal_time_sg_1hz", cond, mode, draw, np.asarray(xs, np.float32), np.asarray(ys, np.float32), n_att))

        # 2. 2x2 Noise-variance-matched vs anti-aliased 15x downsampling at 5 & 10 mV
        inv_sqrt15 = 1.0 / np.sqrt(15.0)
        for sd_mV in (5, 10):
            cond = f"noise_{sd_mV}mV"
            sd_v = sd_mV / 1000.0
            for draw in range(5):
                for ds_mode in ("inst_full", "block15_nat", "block15_varmatch", "inst_varmatch"):
                    for mode in ("pava_mean", "sg_21"):
                        xs, ys = [], []
                        for r, v, q, t, _ in recs:
                            z1 = white(c, r["record"], 42 + draw, len(v))
                            if ds_mode == "inst_full":
                                vs, qs = (v + z1 * sd_v)[::15], q[::15]
                            elif ds_mode == "block15_nat":
                                vs, qs = block_avg(v + z1 * sd_v, 15), block_avg(q, 15)
                            elif ds_mode == "block15_varmatch":
                                # Block-average clean signal, then inject matched sd_v noise on the 15x sequence
                                vs_c, qs = block_avg(v, 15), block_avg(q, 15)
                                z_sub = white(c, r["record"], 142 + draw, len(vs_c))
                                vs = vs_c + z_sub * sd_v
                            elif ds_mode == "inst_varmatch":
                                # Instantaneous 15x decimation with variance matched to block15_nat (sd_v / sqrt(15))
                                vs, qs = (v + z1 * (sd_v * inv_sqrt15))[::15], q[::15]
                            x = recon(vs, qs, mode)
                            if x is not None and np.isfinite(x).all():
                                xs.append(x)
                                ys.append(r["soh"])
                        specs.append((f"ds15_{ds_mode}", cond, mode, draw, np.asarray(xs, np.float32), np.asarray(ys, np.float32), n_att))

        # 3. Tie-handling downstream SOH ablation (sort_first, sort_mean, pava_mean) at clean, 5 mV, 10 mV, ADC 5 mV (1x & 15x)
        for stride in (1, 15):
            for cond in ("clean", "adc_5mV", "noise_5mV", "noise_10mV"):
                draws = range(5) if cond.startswith("noise_") else [0]
                for draw in draws:
                    for mode in ("sort_first", "sort_mean", "pava_mean"):
                        xs, ys = [], []
                        for r, v, q, t, _ in recs:
                            if cond == "clean":
                                vn = v
                            elif cond == "adc_5mV":
                                vn = np.rint(v / 0.005) * 0.005
                            else:
                                sd_v = 0.005 if cond == "noise_5mV" else 0.010
                                vn = v + white(c, r["record"], 42 + draw, len(v)) * sd_v
                            x = recon(vn[::stride], q[::stride], mode)
                            if x is not None and np.isfinite(x).all():
                                xs.append(x)
                                ys.append(r["soh"])
                        specs.append((f"tie_s{stride}", cond, mode, draw, np.asarray(xs, np.float32), np.asarray(ys, np.float32), n_att))
        cell_evals[c] = specs

    # Assemble 24 jobs (8 cells x 3 seeds)
    jobs = []
    for c in cells:
        x_tr = np.asarray([tgt for oc in cells if oc != c for _, _, _, _, tgt in cohorts[oc]], np.float32)
        y_tr = np.asarray([r["soh"] for oc in cells if oc != c for r, _, _, _, _ in cohorts[oc]], np.float32)
        for seed in (42, 43, 44):
            jobs.append((c, seed, x_tr, y_tr, cell_evals[c]))

    all_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_oxford_worker, jobs):
            all_rows.extend(res)

    raw = pd.DataFrame(all_rows)
    raw.to_csv(OUT / "oxford_p1_p2_lighttcn_raw.csv", index=False)
    # Hierarchy: draw mean -> cell mean -> seed mean & SD
    d1 = raw.groupby(["task", "condition", "method", "cell", "seed"])[["yield_pct", "rmse_pp", "bias_pp"]].mean().reset_index()
    d2 = d1.groupby(["task", "condition", "method", "seed"])[["yield_pct", "rmse_pp", "bias_pp"]].mean().reset_index()
    summ = d2.groupby(["task", "condition", "method"]).agg(
        yield_pct=("yield_pct", "mean"),
        rmse_pp=("rmse_pp", "mean"),
        rmse_sd=("rmse_pp", "std"),
        bias_pp=("bias_pp", "mean"),
    ).reset_index()
    summ.to_csv(OUT / "oxford_p1_p2_lighttcn_summary.csv", index=False)
    print(f"Oxford controls finished in {time.time() - t0:.1f}s:")
    print(summ.to_string(index=False))


# ==============================================================================
# PART B: CALCE NESTED-LOCO LIGHTTCN + CQR-r (3 COHORTS + SOH<80% + SG-11 + TIE)
# ==============================================================================
def load_calce_all_cohorts():
    """Load CALCE development cells (CS2_35..38) retaining ALL eligible cycles + I_term + jump_qc."""
    pat = re.compile(b"".join(rb'<c r="' + bytes([k]) + rb'\d+"[^>]*><v>([^<]+)</v></c>' for k in range(66, 76)))
    out = {}
    for cell in ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]:
        recs = []
        with zipfile.ZipFile(ROOT / "datasets" / f"{cell}.zip") as z:
            names = sorted(
                [n for n in z.namelist() if n.endswith(".xlsx") and not Path(n).name.startswith("~$")],
                key=_parse_calce_date_key,
            )
            idx_rec = 0
            for n in names:
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as f:
                    x = f.read("xl/worksheets/sheet2.xml").split(b"<sheetData>")[1].split(b"</row>", 1)
                    raw_rows = pat.findall(x[1])
                    if len(raw_rows) != x[1].count(b"</row>"):
                        continue
                    a = np.asarray(raw_rows, float)
                for cyc in np.unique(a[:, 4]):
                    d = a[a[:, 4] == cyc]
                    cc = d[d[:, 5] > 0.40]
                    inds = np.flatnonzero(d[:, 5] < -0.1)
                    v, q = cc[:, 6], cc[:, 7]
                    if len(inds) < 10 or len(v) < 15 or np.ptp(v) < 0.30 or inds[0] == 0 or np.diff(d[:, 8]).min() < -1e-5:
                        idx_rec += 1
                        continue
                    y = (d[inds, 8].max() - d[inds[0] - 1, 8]) / 1.1
                    if not (0.40 < np.float32(y) <= np.float32(1.08)):
                        idx_rec += 1
                        continue
                    chg_pre = d[: inds[0], 5]
                    pos_chg = chg_pre[chg_pre > 0.01]
                    i_term = float(pos_chg[-1]) if len(pos_chg) else np.nan
                    x_clean = extract_tie(v, q, "first")
                    if x_clean is not None and np.isfinite(x_clean).all():
                        recs.append((dict(cell=cell, record=idx_rec, soh=float(np.float32(y)), i_term=i_term), v, q, x_clean))
                    idx_rec += 1
        last = float(np.median([np.float32(r[0]["soh"]) for r in recs[:5]]))
        for r, _, _, _ in recs:
            ok = abs(float(np.float32(r["soh"])) - last) <= 0.08
            r["jump_qc"] = int(ok)
            r["proto_qc"] = int(np.isfinite(r["i_term"]) and r["i_term"] <= 0.10)
            if ok:
                last = float(np.float32(r["soh"]))
        out[cell] = recs
    return out


def _calce_fold_worker(args):
    """Train 3 inner-LOCO LightTCNs on jump-filtered training cells, compute CQR-r margin, evaluate all cohorts/stages."""
    cell, seed, inner_jobs, eval_bundle = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    models = []
    cal_lo, cal_hi, cal_y = [], [], []
    for k, (x_tr, y_tr, x_cal, y_cal, s_in) in enumerate(inner_jobs):
        net, mu, sd = _train_one(x_tr, y_tr, epochs=250, seed=s_in)
        models.append((net, mu, sd))
        pc = _infer_one(net, x_cal, mu, sd)
        cal_lo.append(pc[:, 0])
        cal_hi.append(pc[:, 2])
        cal_y.append(y_cal)
    lo_c = np.concatenate(cal_lo)
    hi_c = np.concatenate(cal_hi)
    y_c = np.concatenate(cal_y)
    # Exact normalized CQR-r margin (src/engine.py)
    e = np.maximum(lo_c - y_c, y_c - hi_c) / np.maximum(hi_c - lo_c, 1e-4)
    k_ord = int(np.ceil(0.95 * (len(e) + 1)))
    qhat = float(np.partition(e, k_ord - 1)[k_ord - 1])

    rows = []
    for cond, mode, draw, x_te, meta_df in eval_bundle:
        # meta_df columns: soh, jump_qc, proto_qc, valid (len = all eligible cycles for cell)
        ok_mask = meta_df["valid"].to_numpy() == 1
        pred_lo = np.full(len(meta_df), np.nan)
        pred_mid = np.full(len(meta_df), np.nan)
        pred_hi = np.full(len(meta_df), np.nan)
        if len(x_te):
            ens = np.mean([_infer_one(net, x_te, mu, sd) for net, mu, sd in models], axis=0)
            pred_lo[ok_mask] = ens[:, 0]
            pred_mid[ok_mask] = ens[:, 1]
            pred_hi[ok_mask] = ens[:, 2]
        width_raw = np.maximum(pred_hi - pred_lo, 1e-4)
        centre = 0.5 * (pred_lo + pred_hi)
        L = np.minimum(centre, pred_lo - qhat * width_raw)
        U = np.maximum(centre, pred_hi + qhat * width_raw)
        y = meta_df["soh"].to_numpy()

        for coh_name, coh_mask in [
            ("Eligible", np.ones(len(meta_df), dtype=bool)),
            ("Protocol-QC", meta_df["proto_qc"].to_numpy() == 1),
            ("Jump-QC", meta_df["jump_qc"].to_numpy() == 1),
        ]:
            for stg_name, stg_mask in [
                ("all", np.ones(len(meta_df), dtype=bool)),
                ("lt80", y < 0.80),
            ]:
                sel = coh_mask & stg_mask
                n_att = int(sel.sum())
                sel_ok = sel & ok_mask
                n_ok = int(sel_ok.sum())
                if n_ok == 0:
                    rows.append(dict(cell=cell, seed=seed, cohort=coh_name, stage=stg_name, condition=cond,
                                     method=mode, draw=draw, n_att=n_att, n_ok=0, yield_pct=0.0,
                                     rmse_pp=np.nan, bias_pp=np.nan, picp_pct=np.nan, mpiw_pp=np.nan,
                                     winkler_pp=np.nan, c_op_pct=0.0))
                    continue
                diff = 100.0 * (pred_mid[sel_ok] - y[sel_ok])
                w_pp = 100.0 * (U[sel_ok] - L[sel_ok])
                miss = 100.0 * np.maximum(0.0, np.maximum(y[sel_ok] - U[sel_ok], L[sel_ok] - y[sel_ok]))
                yld = 100.0 * n_ok / n_att
                picp = float(100.0 * np.mean(miss == 0.0))
                rows.append(dict(
                    cell=cell, seed=seed, cohort=coh_name, stage=stg_name, condition=cond,
                    method=mode, draw=draw, n_att=n_att, n_ok=n_ok, yield_pct=yld,
                    rmse_pp=float(np.sqrt(np.mean(diff ** 2))),
                    bias_pp=float(np.mean(diff)),
                    picp_pct=picp,
                    mpiw_pp=float(np.mean(w_pp)),
                    winkler_pp=float(np.mean(w_pp + 40.0 * miss)),
                    c_op_pct=yld * picp / 100.0,
                ))
    return rows


def run_calce_controls() -> None:
    t0 = time.time()
    print("\n=== PART B: CALCE nested-LOCO LightTCN+CQR-r (3 cohorts + SOH<80% + SG-11 + tie) ===")
    cdata = load_calce_all_cohorts()
    cells = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]

    # Verify cohort counts
    for coh_k, lbl in [(None, "Eligible"), ("proto_qc", "Protocol-QC"), ("jump_qc", "Jump-QC")]:
        tot = sum(1 for c in cells for r, *_ in cdata[c] if coh_k is None or r[coh_k] == 1)
        lt80 = sum(1 for c in cells for r, *_ in cdata[c] if (coh_k is None or r[coh_k] == 1) and r["soh"] < 0.80)
        print(f"  CALCE {lbl:12s}: all={tot}, SOH<80%={lt80}")

    # Pre-extract evaluation tensors for all 4 cells
    eval_bundles = {}
    for c in cells:
        recs = cdata[c]
        bundle = []
        cond_methods = [
            ("clean", ["sort_first", "sort_mean", "pava_mean", "sg_11", "sg_21"]),
            ("adc_5mV", ["sort_first", "sort_mean", "pava_mean"]),
            ("noise_5mV", ["sort_first", "sort_mean", "pava_mean", "sg_11", "sg_21"]),
            ("noise_10mV", ["sort_first", "sort_mean", "pava_mean", "sg_11", "sg_21"]),
        ]
        for cond, modes in cond_methods:
            draws = range(5) if cond.startswith("noise_") else [0]
            for draw in draws:
                for mode in modes:
                    xs, valids = [], []
                    for r, v, q, _ in recs:
                        if cond == "clean":
                            vn = v
                        elif cond == "adc_5mV":
                            vn = np.rint(v / 0.005) * 0.005
                        else:
                            sd_v = 0.005 if cond == "noise_5mV" else 0.010
                            vn = v + white(c, r["record"], 42 + draw, len(v)) * sd_v
                        x = recon(vn, q, mode)
                        ok = x is not None and np.isfinite(x).all()
                        valids.append(int(ok))
                        if ok:
                            xs.append(x)
                    meta_df = pd.DataFrame([
                        dict(soh=r["soh"], jump_qc=r["jump_qc"], proto_qc=r["proto_qc"], valid=vok)
                        for (r, *_), vok in zip(recs, valids)
                    ])
                    bundle.append((cond, mode, draw, np.asarray(xs, np.float32), meta_df))
        eval_bundles[c] = bundle

    # Assemble 12 outer-fold jobs (4 cells x 3 seeds, each trains 3 inner models)
    jobs = []
    for c_idx, c in enumerate(cells):
        pool = [oc for oc in cells if oc != c]
        for seed in (42, 43, 44):
            inner_jobs = []
            for k, held in enumerate(pool):
                tr_cells = [oc for oc in pool if oc != held]
                x_tr = np.asarray([xc for oc in tr_cells for r, _, _, xc in cdata[oc] if r["jump_qc"] == 1], np.float32)
                y_tr = np.asarray([r["soh"] for oc in tr_cells for r, _, _, _ in cdata[oc] if r["jump_qc"] == 1], np.float32)
                x_cal = np.asarray([xc for r, _, _, xc in cdata[held] if r["jump_qc"] == 1], np.float32)
                y_cal = np.asarray([r["soh"] for r, _, _, _ in cdata[held] if r["jump_qc"] == 1], np.float32)
                inner_jobs.append((x_tr, y_tr, x_cal, y_cal, seed + c_idx * 1000 + k))
            jobs.append((c, seed, inner_jobs, eval_bundles[c]))

    all_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_calce_fold_worker, jobs):
            all_rows.extend(res)

    raw = pd.DataFrame(all_rows)
    raw.to_csv(OUT / "calce_p1_p2_lighttcn_raw.csv", index=False)
    # Hierarchy: draw mean -> cell mean -> seed mean & SD + worst cell PICP
    d1 = raw.groupby(["cohort", "stage", "condition", "method", "cell", "seed"])[
        ["n_att", "n_ok", "yield_pct", "rmse_pp", "bias_pp", "picp_pct", "mpiw_pp", "winkler_pp", "c_op_pct"]
    ].mean().reset_index()
    d2 = d1.groupby(["cohort", "stage", "condition", "method", "seed"]).agg(
        n_att=("n_att", "sum"),
        n_ok=("n_ok", "sum"),
        yield_pct=("yield_pct", "mean"),
        rmse_pp=("rmse_pp", "mean"),
        bias_pp=("bias_pp", "mean"),
        picp_pct=("picp_pct", "mean"),
        mpiw_pp=("mpiw_pp", "mean"),
        winkler_pp=("winkler_pp", "mean"),
        c_op_pct=("c_op_pct", "mean"),
    ).reset_index()
    summ = d2.groupby(["cohort", "stage", "condition", "method"]).agg(
        n_att=("n_att", "mean"),
        yield_pct=("yield_pct", "mean"),
        rmse_pp=("rmse_pp", "mean"),
        rmse_sd=("rmse_pp", "std"),
        bias_pp=("bias_pp", "mean"),
        picp_pct=("picp_pct", "mean"),
        mpiw_pp=("mpiw_pp", "mean"),
        winkler_pp=("winkler_pp", "mean"),
        c_op_pct=("c_op_pct", "mean"),
    ).reset_index()
    keys = ["cohort", "stage", "condition", "method"]
    worst = (d1.groupby(keys + ["cell"]).picp_pct.mean()
             .groupby(level=keys).min().rename("min_cell_picp_pct"))
    summ.insert(summ.columns.get_loc("picp_pct")+1, "min_cell_picp_pct",
                worst.reindex(pd.MultiIndex.from_frame(summ[keys])).values)
    summ.to_csv(OUT / "calce_p1_p2_lighttcn_summary.csv", index=False)
    print(f"CALCE nested-LOCO controls finished in {time.time() - t0:.1f}s:")
    print(summ[summ["condition"].isin(["clean", "noise_5mV", "noise_10mV"])].to_string(index=False))


# ==============================================================================
# PART C: SHARED-SENSOR VS FEATURE-ONLY VS REFERENCE-ONLY CURRENT ERROR (EXACT!)
# ==============================================================================
def run_shared_sensor_audit() -> None:
    """Use exact formal nested-LOCO predictions from exp03_COMPLETE.zip to contrast:
      1. feature_only:      corrupted charging features vs true reference SOH
      2. reference_only:    clean charging features vs corrupted apparent discharge SOH
      3. shared_vs_true:    corrupted charging features vs true reference SOH (same as feature_only)
      4. shared_vs_apparent: corrupted charging features vs corrupted apparent discharge SOH
         (illustrates partial cancellation when a single biased current sensor generates both
          input features and self-reported reference capacity, masking real SOH bias!).
    """
    print("\n=== PART C: Exact shared-sensor current-error audit from exp03_COMPLETE.zip ===")
    rows = []
    # Exact nominal discharge current for each cohort (1C: Oxford 740 mA, CALCE dev 1100 mA)
    # Under constant-current discharge at I_dis:
    #   gain error delta_g:  y_apparent = (1 + delta_g) * y_true
    #   offset error delta_I (mA, same sign convention on |I|): y_apparent = y_true * (1 + delta_I / I_dis)
    #   (or opposing sign when charge current is positive and discharge current is negative:
    #    a constant +delta_I zero offset adds +delta_I to charge I > 0 and SUBTRACTS delta_I from |I_dis|!)
    #   We report BOTH same-magnitude scaling and physical signed zero-offset (I_meas = I_true + delta_I =>
    #   I_chg_meas = I_chg + delta_I, |I_dis_meas| = |I_dis| - delta_I)!
    with zipfile.ZipFile(ROOT / "exp03_COMPLETE.zip") as z:
        pred_files = sorted(n for n in z.namelist() if n.endswith("predictions.csv.gz") and "_frozen_" in n)
        recs = []
        for fn in pred_files:
            df = pd.read_csv(io.BytesIO(z.read(fn)), compression="gzip")
            sub = df[(df["method"] == "iso") & (df["stride"] == 1) & (df["valid"] == 1) & (df["condition"].isin(["clean", "gain_-2pct", "gain_+2pct", "offset_-10mA", "offset_+10mA"]))].copy()
            recs.append(sub)
        all_p = pd.concat(recs, ignore_index=True)

    for ds, i_dis_mA in [("oxford", 740.0), ("calce", 1100.0)]:
        d_ds = all_p[all_p["dataset"] == ds]
        d_clean = d_ds[d_ds["condition"] == "clean"]
        for cond, kind, val in [
            ("gain_-2pct", "gain", -0.02),
            ("gain_+2pct", "gain", +0.02),
            ("offset_-10mA", "offset", -10.0),
            ("offset_+10mA", "offset", +10.0),
        ]:
            d_c = d_ds[d_ds["condition"] == cond]
            # Evaluate 3 scenarios:
            # (a) feature_only (vs true SOH)
            # (b) reference_only (clean pred vs corrupted apparent SOH)
            # (c) shared_vs_apparent (corrupted pred vs corrupted apparent SOH under physical sensor model)
            for scen_name, df_use, corrupt_ref in [
                ("feature_only_vs_true", d_c, False),
                ("reference_only_vs_apparent", d_clean, True),
                ("shared_sensor_vs_apparent", d_c, True),
            ]:
                # Compute per-cell-seed metrics then average cells -> seeds
                per_cs = []
                for (cell, seed), g in df_use.groupby(["cell", "seed"]):
                    y_true = g["soh"].to_numpy()
                    if corrupt_ref:
                        if kind == "gain":
                            y_eval = y_true * (1.0 + val)
                        else:
                            # Physical signed ADC/shunt zero-point offset: I_meas = I_true + delta_I
                            # During charge (I > 0): Q_chg scales by (1 + delta_I / I_chg)
                            # During discharge (I < 0): |I_dis_meas| = |I_dis| - delta_I => Q_dis scales by (1 - delta_I / I_dis)
                            y_eval = y_true * (1.0 - val / i_dis_mA)
                    else:
                        y_eval = y_true
                    diff = 100.0 * (g["mid"].to_numpy() - y_eval)
                    L, U = g["lower"].to_numpy(), g["upper"].to_numpy()
                    w_pp = 100.0 * (U - L)
                    miss = 100.0 * np.maximum(0.0, np.maximum(y_eval - U, L - y_eval))
                    per_cs.append(dict(
                        cell=cell, seed=seed,
                        rmse_pp=float(np.sqrt(np.mean(diff ** 2))),
                        bias_pp=float(np.mean(diff)),
                        picp_pct=float(100.0 * np.mean(miss == 0.0)),
                        winkler_pp=float(np.mean(w_pp + 40.0 * miss)),
                    ))
                pcs = pd.DataFrame(per_cs)
                ps = pcs.groupby("seed")[["rmse_pp", "bias_pp", "picp_pct", "winkler_pp"]].mean()
                rows.append(dict(
                    dataset=ds, condition=cond, scenario=scen_name,
                    rmse_pp=float(ps["rmse_pp"].mean()),
                    bias_pp=float(ps["bias_pp"].mean()),
                    picp_pct=float(ps["picp_pct"].mean()),
                    min_cell_picp_pct=float(pcs.groupby(["seed", "cell"])["picp_pct"].mean().groupby("cell").mean().min()),
                    winkler_pp=float(ps["winkler_pp"].mean()),
                ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shared_sensor_current_audit.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    if (ROOT / "exp03_COMPLETE.zip").exists():
        run_shared_sensor_audit()
    else:
        print("Skipping shared sensor replay. Requires exp03_COMPLETE.zip.")
    run_oxford_controls()
    run_calce_controls()
    print("\nLightTCN controls completed.")
