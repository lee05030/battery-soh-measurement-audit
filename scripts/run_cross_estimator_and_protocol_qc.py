"""Fast cross-estimator (Ridge & GPR), physical-span-matched SG, anti-aliased downsampling,
multi-stride response, AR(1) correlated noise, and CALCE three-cohort (Eligible / Protocol-QC / Jump-QC) audit.

Runs strictly without mutating evidence/ or raw archives; saves verified CSVs to
outputs/control_audits/.
"""

from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import savgol_filter
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import _parse_calce_date_key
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


def load_calce_all_cohorts():
    """Load CALCE development cells (CS2_35..38) retaining ALL eligible cycles + terminal current I_term + jump flag."""
    pat = re.compile(b"".join(rb'<c r="' + bytes([k]) + rb'\d+"[^>]*><v>([^<]+)</v></c>' for k in range(66, 76)))
    out = {}
    for cell in ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]:
        recs = []
        with zipfile.ZipFile(DATA_DIR / f"{cell}.zip") as z:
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
                    v, q, t = cc[:, 6], cc[:, 7], cc[:, 0]
                    if len(inds) < 10 or len(v) < 15 or np.ptp(v) < 0.30 or inds[0] == 0 or np.diff(d[:, 8]).min() < -1e-5:
                        idx_rec += 1
                        continue
                    y = (d[inds, 8].max() - d[inds[0] - 1, 8]) / 1.1
                    if not (0.40 < np.float32(y) <= np.float32(1.08)):
                        idx_rec += 1
                        continue
                    # Terminal charge current: last positive current sample before discharge starts
                    chg_pre = d[: inds[0], 5]
                    pos_chg = chg_pre[chg_pre > 0.01]
                    i_term = float(pos_chg[-1]) if len(pos_chg) else np.nan
                    x_clean = extract_partial_cc_features(v, q, 3.7, 4.0)
                    if x_clean is not None and np.isfinite(x_clean).all():
                        recs.append((dict(cell=cell, record=idx_rec, soh=float(np.float32(y)), i_term=i_term), v, q, x_clean))
                    idx_rec += 1
        # Compute offline 8 pp jump flag matching src/measure.py
        last = float(np.median([np.float32(r[0]["soh"]) for r in recs[:5]]))
        for r, _, _, _ in recs:
            ok = abs(float(np.float32(r["soh"])) - last) <= 0.08
            r["jump_qc"] = int(ok)
            r["proto_qc"] = int(np.isfinite(r["i_term"]) and r["i_term"] <= 0.10)
            if ok:
                last = float(np.float32(r["soh"]))
        out[cell] = recs
    return out


def flat_feat(x: np.ndarray) -> np.ndarray:
    # Use channels 0 (Delta Q) and 1 (IC) flattened: 200 features (V grid is constant)
    return np.concatenate([x[0], x[1]], axis=0)


def fit_ridge_gpr_loco(cell_data: dict, target_cell: str, filter_key: str | None = "jump_qc"):
    X_tr, y_tr = [], []
    for c, recs in cell_data.items():
        if c == target_cell:
            continue
        for r, _, _, x_clean in recs:
            if filter_key is not None and r.get(filter_key, 1) != 1:
                continue
            X_tr.append(flat_feat(x_clean))
            y_tr.append(r["soh"])
    X_tr = np.asarray(X_tr, float)
    y_tr = np.asarray(y_tr, float)

    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
    ridge.fit(X_tr, y_tr)

    # Lightweight GPR matching fast reproducible kernel on subsampled/full features (every 2nd grid pt = 100 dims)
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=5.0, nu=2.5) + WhiteKernel(noise_level=1e-4),
            random_state=42,
            normalize_y=True,
            n_restarts_optimizer=0,
        ),
    )
    # Fit GPR on every 2nd grid point for speed on CALCE (1,800 samples) or full on Oxford (~450 samples)
    step = 2 if len(X_tr) > 700 else 1
    gpr.fit(X_tr[::step, ::2], y_tr[::step])
    return ridge, gpr


def main() -> None:
    mat = loadmat(DATA_DIR / "Oxford_Battery_Degradation_Dataset_1.mat", simplify_cells=True)
    ox_data = {}
    for c in [f"Cell{i}" for i in range(1, 9)]:
        sel = load_cohort(DATA_DIR, c, mat, smoke=False)
        ox_data[c] = [(r, v, q, x_clean) for r, v, q, t, x_clean in sel]

    print("Fitting outer-LOCO Ridge & GPR on Oxford...")
    ox_models = {c: fit_ridge_gpr_loco(ox_data, c, filter_key=None) for c in ox_data}

    # 1) E3a + E6 on Oxford native: Physical-span-matched SG sweep M in {21, 51, 101, 151, 201, 301} + PAVA + sort
    e3a_methods = ["sort", "sg_21", "sg_51", "sg_101", "sg_151", "sg_201", "sg_301", "iso"]
    e3a_rows = []
    for cond, sd_v in [("noise_5mV", 0.005), ("noise_10mV", 0.010)]:
        for c, recs in ox_data.items():
            ridge, gpr = ox_models[c]
            for draw in range(5):
                X_by_m = {m: [] for m in e3a_methods}
                y_true = []
                ic_maes = {m: [] for m in e3a_methods}
                for r, v, q, x_clean in recs:
                    z = v + white(c, r["record"], 42 + draw, len(v)) * sd_v
                    feats_m = {m: recon(z, q, m) for m in e3a_methods}
                    if all(x is not None and np.isfinite(x).all() for x in feats_m.values()):
                        y_true.append(r["soh"])
                        for m in e3a_methods:
                            X_by_m[m].append(flat_feat(feats_m[m]))
                            ic_maes[m].append(float(np.mean(np.abs(feats_m[m][1] - x_clean[1]))))
                yt = np.asarray(y_true)
                for m in e3a_methods:
                    Xm = np.asarray(X_by_m[m])
                    pr = ridge.predict(Xm)
                    pg, sg_std = gpr.predict(Xm[:, ::2], return_std=True)
                    e3a_rows.append(dict(
                        condition=cond, cell=c, draw=draw, method=m, n=len(yt),
                        ic_mae=float(np.mean(ic_maes[m])),
                        ridge_rmse_pp=100 * float(np.sqrt(np.mean((pr - yt) ** 2))),
                        gpr_rmse_pp=100 * float(np.sqrt(np.mean((pg - yt) ** 2))),
                        gpr_picp_pct=100 * float(np.mean(np.abs(pg - yt) <= 1.96 * sg_std)),
                    ))
    e3a_df = pd.DataFrame(e3a_rows)
    e3a_sum = e3a_df.groupby(["condition", "method", "cell"]).mean(numeric_only=True).groupby(["condition", "method"]).mean(numeric_only=True).reset_index()
    e3a_sum.to_csv(OUT / "e3a_ridge_gpr_sg_span_oxford.csv", index=False)
    print("\n=== E3a (Ridge & GPR): OXFORD NATIVE PHYSICAL-SPAN SG SWEEP vs PAVA ===")
    print(e3a_sum[["condition", "method", "ic_mae", "ridge_rmse_pp", "gpr_rmse_pp", "gpr_picp_pct"]].to_string(index=False))

    # 2) E3b (Ridge & GPR): Multi-stride s in {1, 3, 5, 10, 15, 20} + Anti-aliased 15x + Phase shifts + AR(1)
    e3b_rows = []
    # Stride sweep at 5 mV & 10 mV
    stride_cfgs = [
        ("stride_1", 1, "sub", 0, 0.0),
        ("stride_3", 3, "sub", 0, 0.0),
        ("stride_5", 5, "sub", 0, 0.0),
        ("stride_10", 10, "sub", 0, 0.0),
        ("stride_15_p0", 15, "sub", 0, 0.0),
        ("stride_15_p5", 15, "sub", 5, 0.0),
        ("stride_15_p10", 15, "sub", 10, 0.0),
        ("stride_20", 20, "sub", 0, 0.0),
        ("avg_15_antialias", 15, "avg", 0, 0.0),
        ("ar1_rho0.5_s1", 1, "sub", 0, 0.5),
        ("ar1_rho0.9_s1", 1, "sub", 0, 0.9),
        ("ar1_rho0.5_s15", 15, "sub", 0, 0.5),
        ("ar1_rho0.9_s15", 15, "sub", 0, 0.9),
    ]
    for cond, sd_v in [("noise_5mV", 0.005), ("noise_10mV", 0.010)]:
        for cfg_name, stride, mode, phase, rho in stride_cfgs:
            if rho > 0 and cond == "noise_10mV":
                continue
            # Physical-span-matched SG window matching 21 pts at stride 15 (~300 s): M_s = odd(round(300/stride)+1)
            m_match = max(21, int(round(300.0 / stride)) + 1)
            if m_match % 2 == 0:
                m_match += 1
            meths = ["sort", "sg_21", f"sg_{m_match}", "iso"] if m_match != 21 else ["sort", "sg_21", "iso"]
            for c, recs in ox_data.items():
                ridge, gpr = ox_models[c]
                for draw in range(5):
                    X_m = {m: [] for m in meths}
                    ic_m = {m: [] for m in meths}
                    yt = []
                    for r, v, q, x_clean in recs:
                        eps = ar1_noise(white(c, r["record"], 42 + draw, len(v)), rho) * sd_v
                        z = v + eps
                        if mode == "avg":
                            z_s, q_s = block_avg(z, stride), block_avg(q, stride)
                        else:
                            z_s, q_s = z[phase::stride], q[phase::stride]
                        fm = {m: recon(z_s, q_s, m) for m in meths}
                        if all(x is not None and np.isfinite(x).all() for x in fm.values()):
                            yt.append(r["soh"])
                            for m in meths:
                                X_m[m].append(flat_feat(fm[m]))
                                ic_m[m].append(float(np.mean(np.abs(fm[m][1] - x_clean[1]))))
                    yta = np.asarray(yt)
                    for m in meths:
                        Xm = np.asarray(X_m[m])
                        pr = ridge.predict(Xm)
                        pg = gpr.predict(Xm[:, ::2])
                        role_m = "sg_matched" if (m == f"sg_{m_match}" and m_match != 21) else m
                        e3b_rows.append(dict(
                            condition=cond, config=cfg_name, stride=stride, mode=mode, rho=rho,
                            method=role_m, sg_win=m_match if role_m == "sg_matched" else (21 if m == "sg_21" else 0),
                            cell=c, draw=draw, ic_mae=float(np.mean(ic_m[m])),
                            ridge_rmse_pp=100 * float(np.sqrt(np.mean((pr - yta) ** 2))),
                            gpr_rmse_pp=100 * float(np.sqrt(np.mean((pg - yta) ** 2))),
                        ))
    e3b_df = pd.DataFrame(e3b_rows)
    e3b_sum = e3b_df.groupby(["condition", "config", "method", "cell"]).mean(numeric_only=True).groupby(["condition", "config", "method"]).mean(numeric_only=True).reset_index()
    e3b_sum.to_csv(OUT / "e3b_ridge_gpr_multistride_antialias_ar1.csv", index=False)
    print("\n=== E3b & E7 (Ridge & GPR): MULTI-STRIDE, ANTI-ALIASED 15x, PHASE, AR(1) (5 mV) ===")
    print(e3b_sum[e3b_sum["condition"] == "noise_5mV"][["config", "method", "ic_mae", "ridge_rmse_pp", "gpr_rmse_pp"]].to_string(index=False))

    # 3) E2 & E6 on CALCE: Three-cohort sensitivity (Eligible 2,474 vs Protocol-QC I_term<=0.10A vs Jump-QC 2,401)
    print("\nLoading CALCE all cohorts (Eligible / Protocol-QC / Jump-QC)...")
    cal_data = load_calce_all_cohorts()
    for c, recs in cal_data.items():
        n_el = len(recs)
        n_pr = sum(r["proto_qc"] for r, *_ in recs)
        n_jp = sum(r["jump_qc"] for r, *_ in recs)
        print(f"  {c}: eligible={n_el}, proto_qc(I_term<=0.10A)={n_pr}, jump_qc={n_jp}")

    e2_rows = []
    for train_coh, fkey in [("jump_qc", "jump_qc"), ("proto_qc", "proto_qc"), ("eligible", None)]:
        cal_models = {c: fit_ridge_gpr_loco(cal_data, c, filter_key=fkey) for c in cal_data}
        for cond, sd_v in [("clean", 0.0), ("noise_5mV", 0.005), ("noise_10mV", 0.010)]:
            n_draws = 1 if sd_v == 0 else 5
            for c, recs in cal_data.items():
                ridge, gpr = cal_models[c]
                test_recs = [rec for rec in recs if (fkey is None or rec[0][fkey] == 1)]
                for draw in range(n_draws):
                    X_m = {m: [] for m in ["sort", "sg_21", "iso"]}
                    yt = []
                    for r, v, q, _ in test_recs:
                        z = v if sd_v == 0 else (v + white(c, r["record"], 42 + draw, len(v)) * sd_v)
                        fm = {m: recon(z, q, m) for m in ["sort", "sg_21", "iso"]}
                        if all(x is not None and np.isfinite(x).all() for x in fm.values()):
                            yt.append(r["soh"])
                            for m in ["sort", "sg_21", "iso"]:
                                X_m[m].append(flat_feat(fm[m]))
                    yta = np.asarray(yt)
                    for m in ["sort", "sg_21", "iso"]:
                        Xm = np.asarray(X_m[m])
                        pr = ridge.predict(Xm)
                        pg = gpr.predict(Xm[:, ::2])
                        e2_rows.append(dict(
                            cohort=train_coh, condition=cond, method=m, cell=c, draw=draw, n=len(yta),
                            ridge_rmse_pp=100 * float(np.sqrt(np.mean((pr - yta) ** 2))),
                            gpr_rmse_pp=100 * float(np.sqrt(np.mean((pg - yta) ** 2))),
                        ))
    e2_df = pd.DataFrame(e2_rows)
    e2_sum = e2_df.groupby(["cohort", "condition", "method", "cell"]).mean(numeric_only=True).groupby(["cohort", "condition", "method"]).mean(numeric_only=True).reset_index()
    e2_sum.to_csv(OUT / "e2_e6_calce_three_cohorts_ridge_gpr.csv", index=False)
    print("\n=== E2 & E6 (Ridge & GPR): CALCE THREE-COHORT SENSITIVITY ===")
    print(e2_sum[["cohort", "condition", "method", "ridge_rmse_pp", "gpr_rmse_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
