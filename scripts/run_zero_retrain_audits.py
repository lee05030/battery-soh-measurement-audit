"""Zero-retraining forensic audits addressing pre-submission review findings.

Computes strictly from frozen server archives (exp02, exp03, calce_reference),
evidence CSVs, and raw public datasets (datasets/):
  1. E1: Independent CALCE discharge current-time integration (trapezoidal & rectangular)
         vs. first-discharge-sample subtraction and pre-discharge counter Eq. (1).
  2. External 0.5C (CS2_33, CS2_34) signed bias & aging-stage breakdown.
  3. E5: Finite-difference local sensitivities S_g (pp/% gain) and S_V (pp/mV bias),
         CC-normalized current offsets (delta_I / I_CC), and ADC sort-vs-iso.
  4. CQR-r margins.csv audit (outer-fold qhat distribution, band occupancies, fallbacks)
     AND one-sided non-negative CQR (qhat_+ = max(qhat, 0)) impact on Oxford & CALCE.
  5. Timestamp uniformity (dt_s), dv_mV, theoretical adjacent inversion probability P_inv,
     second-difference noise proxy (Eq. 3) validation across clean/noise/bias/ADC,
     clean CALCE 21-pt SG rejection decomposition, cell-level interaction J_c & dispersion,
     operational coverage C_op = Y * PICP, and debounced local-PAVA closure (m=1,2,3).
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
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import _parse_calce_date_key, raw_oxford
from src.features import extract_partial_cc_features
from src.measure import quality, transform

DATA_DIR = ROOT / "datasets"
EV = ROOT / "evidence"
OUT = ROOT / "outputs" / "replay_controls"
OUT.mkdir(parents=True, exist_ok=True)


def run_e1_calce_integral() -> None:
    """E1: Independent current-time integration vs old & corrected Arbin counter references."""
    pat = re.compile(b"".join(rb'<c r="' + bytes([k]) + rb'\d+"[^>]*><v>([^<]+)</v></c>' for k in range(66, 76)))
    rows = []
    for cell in ["CS2_35", "CS2_36", "CS2_37", "CS2_38", "CS2_33", "CS2_34"]:
        zpath = DATA_DIR / f"{cell}.zip"
        if not zpath.exists():
            continue
        with zipfile.ZipFile(zpath) as z:
            names = sorted(
                [n for n in z.namelist() if n.endswith(".xlsx") and not Path(n).name.startswith("~$")],
                key=_parse_calce_date_key,
            )
            for n in names:
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as f:
                    strings = ["".join(x.itertext()) for x in ElementTree.fromstring(f.read("xl/sharedStrings.xml"))]
                    x = f.read("xl/worksheets/sheet2.xml").split(b"<sheetData>")[1].split(b"</row>", 1)
                    raw_rows = pat.findall(x[1])
                    if len(raw_rows) != x[1].count(b"</row>"):
                        continue
                    a = np.asarray(raw_rows, float)
                for cyc in np.unique(a[:, 4]):
                    d = a[a[:, 4] == cyc]
                    cc = d[d[:, 5] > 0.40]
                    inds = np.flatnonzero(d[:, 5] < -0.1)
                    v_cc = cc[:, 6]
                    if len(inds) < 10 or len(v_cc) < 15 or np.ptp(v_cc) < 0.30 or inds[0] == 0:
                        continue
                    if np.diff(d[:, 8]).min() < -1e-5:
                        continue
                    q_dis_col = d[:, 8]
                    y_pre = (q_dis_col[inds].max() - q_dis_col[inds[0] - 1]) / 1.1
                    y_old = (q_dis_col[inds].max() - q_dis_col[inds[0]]) / 1.1
                    if not (0.40 < np.float32(y_pre) <= np.float32(1.08)):
                        continue
                    # Independent current-time integration across contiguous discharge indices
                    # Include the initial transition step from inds[0]-1 to inds[0] for full discharge energy
                    k0 = inds[0]
                    k1 = inds[-1]
                    t_seg = d[k0 - 1 : k1 + 1, 0]
                    i_seg = np.maximum(-d[k0 - 1 : k1 + 1, 5], 0.0)
                    dt = np.diff(t_seg)
                    # Exclude non-positive dt glitches if any
                    dt = np.maximum(dt, 0.0)
                    q_rect_post = float(np.sum(i_seg[1:] * dt) / 3600.0) / 1.1
                    q_trapz = float(np.sum(0.5 * (i_seg[:-1] + i_seg[1:]) * dt) / 3600.0) / 1.1
                    # Also integrate strictly over inds[0]..inds[-1] without pre-discharge step
                    t_in = d[inds, 0]
                    i_in = np.maximum(-d[inds, 5], 0.0)
                    dt_in = np.maximum(np.diff(t_in), 0.0)
                    q_trapz_in = float(np.sum(0.5 * (i_in[:-1] + i_in[1:]) * dt_in) / 3600.0) / 1.1
                    rows.append(
                        dict(
                            cell=cell,
                            cohort="dev_1C" if cell in ("CS2_35", "CS2_36", "CS2_37", "CS2_38") else "ext_0.5C",
                            y_pre_pp=100 * y_pre,
                            y_old_pp=100 * y_old,
                            y_rect_pp=100 * q_rect_post,
                            y_trapz_pp=100 * q_trapz,
                            y_trapz_in_pp=100 * q_trapz_in,
                            dt_first_s=float(d[k0, 0] - d[k0 - 1, 0]),
                            i_cc_mA=float(np.median(cc[:, 5]) * 1000.0),
                        )
                    )
    df = pd.DataFrame(rows)
    df["pre_minus_rect"] = df["y_pre_pp"] - df["y_rect_pp"]
    df["old_minus_rect"] = df["y_old_pp"] - df["y_rect_pp"]
    df["pre_minus_trapz"] = df["y_pre_pp"] - df["y_trapz_pp"]
    df["old_minus_trapz_in"] = df["y_old_pp"] - df["y_trapz_in_pp"]
    df["pre_minus_old"] = df["y_pre_pp"] - df["y_old_pp"]

    summary = (
        df.groupby(["cohort", "cell"])
        .agg(
            n=("y_pre_pp", "size"),
            med_i_cc_mA=("i_cc_mA", "median"),
            med_dt_first_s=("dt_first_s", "median"),
            med_pre_minus_old=("pre_minus_old", "median"),
            mae_pre_vs_rect=("pre_minus_rect", lambda s: np.mean(np.abs(s))),
            med_pre_minus_rect=("pre_minus_rect", "median"),
            mae_old_vs_rect=("old_minus_rect", lambda s: np.mean(np.abs(s))),
            med_old_minus_rect=("old_minus_rect", "median"),
            mae_pre_vs_trapz=("pre_minus_trapz", lambda s: np.mean(np.abs(s))),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "e1_calce_integral_check.csv", index=False)
    print("=== E1 CALCE CURRENT-TIME INTEGRAL CHECK ===")
    print(summary.to_string(index=False))


def run_external_bias_and_stages() -> None:
    """Compute signed bias_pp and aging-stage breakdown for held-out external 0.5C cells."""
    rows = []
    with zipfile.ZipFile(ROOT / "calce_reference_COMPLETE.zip") as z:
        for seed in [42, 43, 44]:
            for cell in ["CS2_33", "CS2_34"]:
                df = pd.read_csv(z.open(f"calce_reference/folds/windows_{seed}_{cell}/predictions.csv"))
                for method in ["main", "high", "route"]:
                    sub = df[(df["method"] == method) & (df["valid"] == 1)]
                    for coh_name, csub in [("eligible", sub), ("label_qc", sub[sub["qc"] == 1])]:
                        stages = [
                            ("all", csub),
                            ("ge90", csub[csub["soh"] >= 0.90]),
                            ("mid80", csub[(csub["soh"] >= 0.80) & (csub["soh"] < 0.90)]),
                            ("lt80", csub[csub["soh"] < 0.80]),
                        ]
                        for stg, s in stages:
                            if len(s) == 0:
                                continue
                            y = s["soh"].to_numpy(float)
                            p = s["mid"].to_numpy(float)
                            lo = s["lower"].to_numpy(float)
                            hi = s["upper"].to_numpy(float)
                            err = p - y
                            rows.append(
                                dict(
                                    seed=seed,
                                    cell=cell,
                                    window=method,
                                    cohort=coh_name,
                                    stage=stg,
                                    n=len(s),
                                    rmse_pp=100 * np.sqrt(np.mean(err**2)),
                                    bias_pp=100 * np.mean(err),
                                    picp_pct=100 * np.mean((y >= lo) & (y <= hi)),
                                    mpiw_pp=100 * np.mean(hi - lo),
                                    winkler_pp=100 * np.mean((hi - lo) + 40.0 * np.maximum(np.maximum(lo - y, y - hi), 0.0)),
                                )
                            )
    raw = pd.DataFrame(rows)
    by_cell = raw.groupby(["window", "cohort", "stage", "cell"]).agg(
        n=("n", "mean"), rmse_pp=("rmse_pp", "mean"), bias_pp=("bias_pp", "mean"),
        picp_pct=("picp_pct", "mean"), mpiw_pp=("mpiw_pp", "mean"), winkler_pp=("winkler_pp", "mean")
    ).reset_index()
    by_cell.to_csv(OUT / "external_05c_bias_stages.csv", index=False)
    print("\n=== EXTERNAL 0.5C SIGNED BIAS & STAGES (route, eligible) ===")
    print(by_cell[(by_cell["window"] == "route") & (by_cell["cohort"] == "eligible")].to_string(index=False))


def run_e5_sensitivities() -> None:
    """Compute finite-difference S_g and S_V plus CC-normalized current offsets and ADC sort-vs-iso."""
    ar = pd.read_csv(EV / "all_results.csv")
    sub = ar[
        (ar["block"].isin(["sensor", "reconstruction"]))
        & (ar["cohort"] == "eligible")
        & (ar["stride"] == 1)
        & (ar["method"].isin(["iso", "sort"]))
    ]
    rows = []
    for ds, i_cc in [("oxford", 740.0), ("calce", 550.0)]:
        s_iso = sub[(sub["dataset"] == ds) & (sub["method"] == "iso")].set_index("condition")
        b_clean = float(s_iso.loc["clean", "bias_pp"])
        s_g_2 = (float(s_iso.loc["gain_+2pct", "bias_pp"]) - float(s_iso.loc["gain_-2pct", "bias_pp"])) / 4.0
        s_g_1 = (float(s_iso.loc["gain_+1pct", "bias_pp"]) - float(s_iso.loc["gain_-1pct", "bias_pp"])) / 2.0
        s_v_5 = (float(s_iso.loc["bias_+5mV", "bias_pp"]) - float(s_iso.loc["bias_-5mV", "bias_pp"])) / 10.0
        s_v_2 = (float(s_iso.loc["bias_+2mV", "bias_pp"]) - float(s_iso.loc["bias_-2mV", "bias_pp"])) / 4.0
        s_i_10 = (float(s_iso.loc["offset_+10mA", "bias_pp"]) - float(s_iso.loc["offset_-10mA", "bias_pp"])) / 20.0
        rows.append(
            dict(
                dataset=ds,
                i_cc_mA=i_cc,
                offset_10mA_pct_Icc=100.0 * 10.0 / i_cc,
                clean_bias_pp=b_clean,
                S_g_2pct_pp_per_pct=s_g_2,
                S_g_1pct_pp_per_pct=s_g_1,
                S_I_10mA_pp_per_mA=s_i_10,
                S_I_implied_pp_per_pct=s_i_10 * (i_cc / 100.0),
                S_V_5mV_pp_per_mV=s_v_5,
                S_V_2mV_pp_per_mV=s_v_2,
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e5_sensitivities.csv", index=False)
    print("\n=== E5 LOCAL SENSITIVITIES (S_g, S_I, S_V) ===")
    print(df.to_string(index=False))


def run_cqr_margins_and_nonneg() -> None:
    """Audit outer-fold qhat, quality-band fallbacks, and one-sided non-negative CQR (max(qhat, 0))."""
    margin_rows = []
    nonneg_rows = []

    # 1) Oxford augmented (exp02_COMPLETE.zip)
    with zipfile.ZipFile(ROOT / "exp02_COMPLETE.zip") as z:
        for seed in [42, 43, 44]:
            for cell in [f"Cell{i}" for i in range(1, 9)]:
                base = f"exp02/folds/augmented_{seed}_{cell}"
                m = pd.read_csv(z.open(f"{base}/margins.csv"))
                m["dataset"] = "oxford"
                m["seed"] = seed
                m["cell"] = cell
                margin_rows.append(m)

                p = pd.read_csv(z.open(f"{base}/predictions.csv"))
                # Filter to iso noise_5mV, noise_10mV, clean, bias_-5mV across calibrations
                p = p[p["condition"].isin(["clean", "noise_5mV", "noise_10mV", "bias_-5mV"])]
                for cal_kind in ["normalized", "mixed", "quality"]:
                    sub_m = m[m["calibration"] == cal_kind]
                    sub_p = p[p["calibration"] == cal_kind].copy()
                    if sub_p.empty or sub_m.empty:
                        continue
                    # Recompute intervals with one-sided non-negative qhat_+ = max(qhat, 0)
                    qmap = dict(zip(sub_m["band"], sub_m["qhat"]))
                    if cal_kind == "quality":
                        q_raw = sub_p["band"].map(qmap).fillna(0.0).to_numpy(float)
                    else:
                        q_raw = np.full(len(sub_p), float(sub_m["qhat"].iloc[0]))
                    q_pos = np.maximum(q_raw, 0.0)
                    lo_raw = sub_p["lo"].to_numpy(float)
                    hi_raw = sub_p["hi"].to_numpy(float)
                    w_raw = np.maximum(hi_raw - lo_raw, 1e-4)
                    mid_c = 0.5 * (lo_raw + hi_raw)
                    lo_pos = np.minimum(mid_c, lo_raw - q_pos * w_raw)
                    hi_pos = np.maximum(mid_c, hi_raw + q_pos * w_raw)
                    sub_p["lo_pos"] = lo_pos
                    sub_p["hi_pos"] = hi_pos

                    for cond, cg in sub_p.groupby("condition"):
                        # Average over draws first
                        d_orig, d_pos = [], []
                        for _, dg in cg.groupby("draw"):
                            y = dg["soh"].to_numpy(float)
                            l0, u0 = dg["lower"].to_numpy(float), dg["upper"].to_numpy(float)
                            l1, u1 = dg["lo_pos"].to_numpy(float), dg["hi_pos"].to_numpy(float)
                            d_orig.append((
                                100 * np.mean((y >= l0) & (y <= u0)),
                                100 * np.mean(u0 - l0),
                                100 * np.mean((u0 - l0) + 40 * np.maximum(np.maximum(l0 - y, y - u0), 0)),
                            ))
                            d_pos.append((
                                100 * np.mean((y >= l1) & (y <= u1)),
                                100 * np.mean(u1 - l1),
                                100 * np.mean((u1 - l1) + 40 * np.maximum(np.maximum(l1 - y, y - u1), 0)),
                            ))
                        o_m = np.mean(d_orig, axis=0)
                        p_m = np.mean(d_pos, axis=0)
                        nonneg_rows.append(dict(
                            dataset="oxford", seed=seed, cell=cell, condition=cond, calibration=cal_kind,
                            picp_orig=o_m[0], mpiw_orig=o_m[1], wink_orig=o_m[2],
                            picp_nonneg=p_m[0], mpiw_nonneg=p_m[1], wink_nonneg=p_m[2],
                        ))

    # 2) CALCE augmented margins (exp03_COMPLETE.zip)
    with zipfile.ZipFile(ROOT / "exp03_COMPLETE.zip") as z:
        for seed in [42, 43, 44]:
            for cell in ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]:
                base = f"exp03/folds/calce_augmented_{seed}_{cell}"
                m = pd.read_csv(z.open(f"{base}/margins.csv"))
                m["dataset"] = "calce"
                m["seed"] = seed
                m["cell"] = cell
                margin_rows.append(m)

    mdf = pd.concat(margin_rows, ignore_index=True)
    m_sum = (
        mdf[mdf["calibration"].isin(["normalized", "mixed", "quality"])]
        .groupby(["dataset", "calibration", "band"])
        .agg(
            n_folds=("qhat", "size"),
            n_cal_mean=("n", "mean"),
            fallback_count=("fallback", "sum"),
            qhat_mean=("qhat", "mean"),
            qhat_min=("qhat", "min"),
            qhat_max=("qhat", "max"),
            frac_neg=("qhat", lambda s: float(np.mean(s < 0))),
        )
        .reset_index()
    )
    m_sum.to_csv(OUT / "cqr_margins_summary.csv", index=False)
    print("\n=== CQR-r MARGINS & FALLBACK AUDIT ===")
    print(m_sum.to_string(index=False))

    ndf = pd.DataFrame(nonneg_rows)
    # Cell-level mean over seeds for Min PICP, plus fleet mean over cells & seeds
    cell_avg = ndf.groupby(["dataset", "condition", "calibration", "cell"]).mean(numeric_only=True).reset_index()
    fleet_avg = cell_avg.groupby(["dataset", "condition", "calibration"]).agg(
        picp_orig=("picp_orig", "mean"),
        min_picp_orig=("picp_orig", "min"),
        mpiw_orig=("mpiw_orig", "mean"),
        wink_orig=("wink_orig", "mean"),
        picp_nonneg=("picp_nonneg", "mean"),
        min_picp_nonneg=("picp_nonneg", "min"),
        mpiw_nonneg=("mpiw_nonneg", "mean"),
        wink_nonneg=("wink_nonneg", "mean"),
    ).reset_index()
    fleet_avg.to_csv(OUT / "oxford_nonneg_cqr.csv", index=False)
    print("\n=== OXFORD ONE-SIDED NON-NEGATIVE CQR (max(qhat, 0)) ===")
    print(fleet_avg.to_string(index=False))


def run_timestamps_proxy_sg_and_debounce() -> None:
    """Audit dt_s, dv_mV, P_inv, Eq. 3 proxy validation, clean SG attrition, J_c, C_op, and debounced local-PAVA."""
    # 1) Timestamps, dv_mV, and noise proxy confusion from exp03_COMPLETE.zip
    rec_list, feat_list = [], []
    with zipfile.ZipFile(ROOT / "exp03_COMPLETE.zip") as z:
        for cell in [f"Cell{i}" for i in range(1, 9)] + ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]:
            r = pd.read_csv(z.open(f"exp03/input/{cell}/records.csv"))
            r["dataset"] = "oxford" if cell.startswith("Cell") else "calce"
            rec_list.append(r)
            f = pd.read_csv(z.open(f"exp03/input/{cell}/features.csv.gz"), compression="gzip")
            f = f[(f["role"] == "test") & (f["method"] == "iso")]
            f["dataset"] = "oxford" if cell.startswith("Cell") else "calce"
            feat_list.append(f[["dataset", "cell", "stride", "condition", "proxy_mV", "band"]])

    recs = pd.concat(rec_list, ignore_index=True)
    ts_sum = recs.groupby("dataset").agg(
        n_cycles=("dt_s", "size"),
        dt_med_s=("dt_s", "median"),
        dt_q25_s=("dt_s", lambda s: np.quantile(s, 0.25)),
        dt_q75_s=("dt_s", lambda s: np.quantile(s, 0.75)),
        dv_med_mV=("dv_mV", "median"),
        dv_q25_mV=("dv_mV", lambda s: np.quantile(s, 0.25)),
        dv_q75_mV=("dv_mV", lambda s: np.quantile(s, 0.75)),
        pts_med=("points", "median"),
        p_inv_5mV=("dv_mV", lambda s: 100.0 * float(np.mean(norm.cdf(-s / (np.sqrt(2.0) * 5.0))))),
        p_inv_10mV=("dv_mV", lambda s: 100.0 * float(np.mean(norm.cdf(-s / (np.sqrt(2.0) * 10.0))))),
    ).reset_index()
    ts_sum.to_csv(OUT / "timestamp_and_pinv_audit.csv", index=False)
    print("\n=== TIMESTAMPS, dV, AND THEORETICAL ADJACENT INVERSION PROB P_inv ===")
    print(ts_sum.to_string(index=False))

    feats = pd.concat(feat_list, ignore_index=True)
    cond_keep = ["clean", "noise_1mV", "noise_2mV", "noise_5mV", "noise_10mV", "bias_-5mV", "bias_+5mV", "adc_1mV", "adc_2mV", "adc_5mV"]
    psub = feats[feats["condition"].isin(cond_keep)]
    proxy_sum = psub.groupby(["dataset", "stride", "condition"]).agg(
        n=("proxy_mV", "size"),
        proxy_mean=("proxy_mV", "mean"),
        proxy_sd=("proxy_mV", "std"),
        proxy_med=("proxy_mV", "median"),
        frac_zero=("proxy_mV", lambda s: 100.0 * float(np.mean(s == 0.0))),
        band0_pct=("band", lambda s: 100.0 * float(np.mean(s == 0))),
        band1_pct=("band", lambda s: 100.0 * float(np.mean(s == 1))),
        band2_pct=("band", lambda s: 100.0 * float(np.mean(s == 2))),
    ).reset_index()
    proxy_sum.to_csv(OUT / "noise_proxy_validation.csv", index=False)
    print("\n=== EQ. 3 NOISE PROXY VALIDATION (selected) ===")
    print(proxy_sum[proxy_sum["stride"] == 1].to_string(index=False))

    # 2) Clean CALCE 21-pt SG rejection decomposition (why ~90 of 2,401 clean cycles fail SG)
    from src.sensor import cohort as load_cohort
    mat = loadmat(DATA_DIR / "Oxford_Battery_Degradation_Dataset_1.mat", simplify_cells=True)
    sg_diag = dict(total=0, fail_len21=0, fail_vmin=0, fail_vmax=0, fail_uniq=0, ok=0)
    for cell in ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]:
        sel = load_cohort(DATA_DIR, cell, mat, smoke=False)
        for row, v, q, t, _ in sel:
            sg_diag["total"] += 1
            if len(v) < 21:
                sg_diag["fail_len21"] += 1
                continue
            v_sg = savgol_filter(v, 21, 3)
            if np.nanmin(v_sg) > 3.7:
                sg_diag["fail_vmin"] += 1
            elif np.nanmax(v_sg) < 4.0:
                sg_diag["fail_vmax"] += 1
            else:
                x = extract_partial_cc_features(v_sg, q, 3.7, 4.0)
                if x is None or not np.isfinite(x).all():
                    sg_diag["fail_uniq"] += 1
                else:
                    sg_diag["ok"] += 1
    pd.DataFrame([sg_diag]).to_csv(OUT / "calce_clean_sg_attrition.csv", index=False)
    print("\n=== CLEAN CALCE 21-PT SG ATTRITION DECOMPOSITION ===")
    print(sg_diag)

    # 3) Cell-level interaction J_c = D_{c,15x} - D_{c,1x}, inter-cell SD, and Operational Coverage C_op
    pc = pd.read_csv(EV / "paired_cells.csv")
    j_rows = []
    for cond in ["noise_5mV", "noise_10mV"]:
        d1 = pc[(pc["scope"] == "all_methods") & (pc["dataset"] == "oxford") & (pc["stride"] == 1) & (pc["condition"] == cond)].set_index("cell")["rmse_pp_iso_minus_sg"]
        d15 = pc[(pc["scope"] == "all_methods") & (pc["dataset"] == "oxford") & (pc["stride"] == 15) & (pc["condition"] == cond)].set_index("cell")["rmse_pp_iso_minus_sg"]
        jc = d15 - d1
        # Exact bootstrap CI (10,000 cell-level resamples)
        rng = np.random.default_rng(2026)
        boots = rng.choice(jc.to_numpy(), size=(10000, len(jc)), replace=True).mean(axis=1)
        j_rows.append(dict(
            condition=cond,
            d1_mean=float(d1.mean()), d1_sd=float(d1.std(ddof=1)),
            d15_mean=float(d15.mean()), d15_sd=float(d15.std(ddof=1)),
            Jc_mean=float(jc.mean()), Jc_med=float(jc.median()),
            Jc_min=float(jc.min()), Jc_max=float(jc.max()),
            Jc_boot_lo=float(np.quantile(boots, 0.025)), Jc_boot_hi=float(np.quantile(boots, 0.975)),
        ))
    jdf = pd.DataFrame(j_rows)
    jdf.to_csv(OUT / "cell_interaction_Jc.csv", index=False)
    print("\n=== CELL-LEVEL INTERACTION J_c (Oxford 15x - 1x) ===")
    print(jdf.to_string(index=False))

    # Operational coverage C_op = Yield * PICP on CALCE paired 5 & 10 mV
    ar = pd.read_csv(EV / "all_results.csv")
    op_rows = []
    for cond in ["clean", "noise_5mV", "noise_10mV"]:
        for mkey in ["sort", "sg", "iso"]:
            r = ar[(ar["dataset"] == "calce") & (ar["block"] == "reconstruction") & (ar["cohort"] == "eligible") & (ar["condition"] == cond) & (ar["method"] == mkey)].iloc[0]
            op_rows.append(dict(
                condition=cond, method=mkey,
                yield_pct=float(r["yield_pct"]),
                picp_pct=float(r["picp_pct"]),
                c_op_pct=float(r["yield_pct"]) * float(r["picp_pct"]) / 100.0,
            ))
    opdf = pd.DataFrame(op_rows)
    opdf.to_csv(OUT / "calce_operational_coverage.csv", index=False)
    print("\n=== CALCE OPERATIONAL COVERAGE C_op = Y * PICP (eligible) ===")
    print(opdf.to_string(index=False))

    # 4) Debounced local-PAVA closure (m=1, 2, 3 consecutive crossings of 4.05 V) on Oxford 15x 10 mV
    from src.sensor import white
    deb_rows = []
    for m_consec in [1, 2, 3]:
        tot = ok = full_ok = lost = 0
        stop_fracs = []
        for cell in [f"Cell{i}" for i in range(1, 9)]:
            sel = load_cohort(DATA_DIR, cell, mat, smoke=False)
            for row, v, q, t, _ in sel:
                rec_id = row["record"]
                for draw in range(5):
                    tot += 1
                    z = (v + white(cell, rec_id, 42 + draw, len(v)) * 0.010)[::15]
                    q15 = q[::15]
                    xf = transform(z, q15, "iso")
                    f_ok = xf is not None and np.isfinite(xf).all()
                    full_ok += int(f_ok)
                    a = np.flatnonzero(z >= 3.65)
                    above = (z >= 4.05).astype(int)
                    # Find first index with m_consec consecutive crossings >= 4.05 V
                    if m_consec == 1:
                        b = np.flatnonzero(above == 1)
                    else:
                        conv = np.convolve(above, np.ones(m_consec, dtype=int), mode="valid")
                        b = np.flatnonzero(conv == m_consec) + (m_consec - 1)
                    if len(a) and len(b) and b[0] > a[0]:
                        end = int(b[0] + 1)
                        xl = transform(z[a[0]:end], q15[a[0]:end], "iso")
                        l_ok = xl is not None and np.isfinite(xl).all()
                        stop_fracs.append(end / len(z))
                    else:
                        # End-of-CC fallback when 4.05 V is never crossed m_consec times
                        xl = transform(z[a[0]:], q15[a[0]:], "iso") if len(a) else None
                        l_ok = xl is not None and np.isfinite(xl).all()
                        stop_fracs.append(1.0)
                    ok += int(l_ok)
                    if f_ok and not l_ok:
                        lost += 1
        deb_rows.append(dict(
            m_consecutive=m_consec, total_evals=tot, full_ok=full_ok, local_ok=ok,
            extra_failures=lost, mean_stop_frac_pct=100.0 * float(np.mean(stop_fracs)),
        ))
    deb_df = pd.DataFrame(deb_rows)
    deb_df.to_csv(OUT / "local_pava_debounce.csv", index=False)
    print("\n=== DEBOUNCED LOCAL-PAVA CLOSURE (Oxford 15x, 10 mV, 5 draws) ===")
    print(deb_df.to_string(index=False))


if __name__ == "__main__":
    run_e1_calce_integral()
    run_external_bias_and_stages()
    run_e5_sensitivities()
    run_cqr_margins_and_nonneg()
    run_timestamps_proxy_sg_and_debounce()
    print("\nAll zero-retraining forensic audits completed successfully.")
