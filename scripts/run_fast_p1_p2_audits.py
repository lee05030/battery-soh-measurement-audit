"""Fast zero-retrain P1/P2 metrological audits:
1. Exact draw-level operational coverage C_op from exp03/draws.csv (cell-seed-draw -> draw -> cell -> seed).
2. External 0.5C (CS2_33, CS2_34) independent current-time integral verification of Eq. (1).
3. Signal-level tie-handling ablation (sort_first vs sort_mean vs pava_mean) + IC integral conservation.
4. Known-ground-truth synthetic smooth Q(V) / IC(V) curve benchmark (1 Hz, 15x decimated, 15x block-avg natural & variance-matched, 30 s).
5. Per-cell coverage matrix across all 8 Oxford and 4 CALCE cells.
6. Exact training augmentation fallback-to-clean counts (Oxford exp02 & CALCE exp03).

Strictly read-only with respect to frozen archives and evidence/.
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
from sklearn.isotonic import isotonic_regression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import _parse_calce_date_key
from src.features import extract_partial_cc_features
from src.sensor import cohort as load_cohort, white

OUT = ROOT / "outputs" / "replay_controls"
OUT.mkdir(parents=True, exist_ok=True)


def extract_with_tie_mode(
    voltage: np.ndarray,
    charge_q: np.ndarray,
    tie_mode: str = "first",
    v_min: float = 3.7,
    v_max: float = 4.0,
    num_points: int = 100,
    sg_window: int = 11,
    sg_poly: int = 3,
) -> np.ndarray | None:
    if len(voltage) < sg_window:
        return None
    if np.nanmin(voltage) > v_min or np.nanmax(voltage) < v_max:
        return None
    mask = (voltage >= v_min - 0.05) & (voltage <= v_max + 0.05)
    v_seg, q_seg = voltage[mask], charge_q[mask]
    if len(v_seg) < sg_window:
        return None
    order = np.argsort(v_seg, kind="mergesort")
    v_seg, q_seg = v_seg[order], q_seg[order]
    if tie_mode == "first":
        v_u, idx = np.unique(v_seg, return_index=True)
        q_u = q_seg[idx]
    elif tie_mode == "mean":
        v_u, idx, cnt = np.unique(v_seg, return_index=True, return_counts=True)
        q_u = np.add.reduceat(q_seg, idx) / cnt
    else:
        raise ValueError(tie_mode)
    if len(v_u) < sg_window or v_u[0] > v_min or v_u[-1] < v_max:
        return None
    v_grid = np.linspace(v_min, v_max, num_points, dtype=np.float32)
    q_interp = np.interp(v_grid, v_u, q_u).astype(np.float32)
    dq = q_interp - q_interp[0]
    dv = (v_max - v_min) / (num_points - 1)
    ic = savgol_filter(dq, window_length=sg_window, polyorder=sg_poly, deriv=1, delta=dv).astype(np.float32)
    return np.stack([dq, ic, v_grid], axis=0)


def recon_signal(v: np.ndarray, q: np.ndarray, mode: str) -> np.ndarray | None:
    if mode == "sort_first":
        return extract_with_tie_mode(v, q, tie_mode="first")
    if mode == "sort_mean":
        return extract_with_tie_mode(v, q, tie_mode="mean")
    if mode == "pava_mean":
        v_iso = isotonic_regression(v, increasing=True)
        v_u, idx, cnt = np.unique(v_iso, return_index=True, return_counts=True)
        q_u = np.add.reduceat(q, idx) / cnt
        return extract_with_tie_mode(v_u, q_u, tie_mode="first")
    if mode.startswith("sg_"):
        w = int(mode.split("_")[1])
        if len(v) < w:
            return None
        return extract_with_tie_mode(savgol_filter(v, w, 3), q, tie_mode="first")
    raise ValueError(mode)


# 1. Exact draw-level C_op from exp03/draws.csv
def audit_exact_c_op() -> None:
    with zipfile.ZipFile(ROOT / "exp03_COMPLETE.zip") as z:
        dr = pd.read_csv(io.BytesIO(z.read("exp03/draws.csv")))
    csub = dr[
        (dr["dataset"] == "calce")
        & (dr["variant"] == "frozen")
        & (dr["cohort"] == "eligible")
        & (dr["method"].isin(["iso", "sg", "sort"]))
        & (dr["condition"].isin(["clean", "noise_5mV", "noise_10mV"]))
    ].copy()
    csub["c_op_pct"] = csub["yield_pct"] * csub["picp_pct"] / 100.0
    # Strict hierarchy: cell-seed-draw -> mean over draws -> mean over cells -> mean & sample SD over seeds
    per_cs = csub.groupby(["condition", "method", "cell", "seed"])[["yield_pct", "picp_pct", "c_op_pct"]].mean().reset_index()
    per_s = per_cs.groupby(["condition", "method", "seed"])[["yield_pct", "picp_pct", "c_op_pct"]].mean().reset_index()
    rows = []
    for (cond, meth), g in per_s.groupby(["condition", "method"]):
        rows.append(
            dict(
                condition=cond,
                method=meth,
                yield_pct=float(g["yield_pct"].mean()),
                picp_pct=float(g["picp_pct"].mean()),
                c_op_pct=float(g["c_op_pct"].mean()),
                c_op_sd=float(g["c_op_pct"].std(ddof=1)),
            )
        )
    df = pd.DataFrame(rows).sort_values(["condition", "method"])
    df.to_csv(OUT / "calce_operational_coverage.csv", index=False)
    print("\n[1] Exact draw-level C_op (CALCE eligible):")
    print(df.to_string(index=False))


# 2. External 0.5C (CS2_33, CS2_34) independent integral check
def audit_external_05c_integral() -> None:
    pat = re.compile(b"".join(rb'<c r="' + bytes([k]) + rb'\d+"[^>]*><v>([^<]+)</v></c>' for k in range(66, 76)))
    rows = []
    for cell in ["CS2_33", "CS2_34"]:
        zp = ROOT / "datasets" / f"{cell}.zip"
        i_ccs, dt0s, pre_minus_old, pre_vs_rect, old_vs_rect, pre_vs_trap = [], [], [], [], [], []
        n_tot = 0
        with zipfile.ZipFile(zp) as z:
            names = sorted(
                [n for n in z.namelist() if n.endswith(".xlsx") and not Path(n).name.startswith("~$")],
                key=_parse_calce_date_key,
            )
            for n in names:
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as f:
                    x = f.read("xl/worksheets/sheet2.xml").split(b"<sheetData>")[1].split(b"</row>", 1)
                    raw_rows = pat.findall(x[1])
                    if len(raw_rows) != x[1].count(b"</row>"):
                        continue
                    a = np.asarray(raw_rows, float)
                for cyc in np.unique(a[:, 4]):
                    d = a[a[:, 4] == cyc]
                    inds = np.flatnonzero(d[:, 5] < -0.1)
                    if len(inds) < 10 or inds[0] == 0 or np.diff(d[:, 8]).min() < -1e-5:
                        continue
                    t, cur, qdis = d[:, 0], d[:, 5], d[:, 8]
                    k0 = inds[0]
                    q_pre = qdis[inds].max() - qdis[k0 - 1]
                    q_old = qdis[inds].max() - qdis[k0]
                    # Backward rectangular integral over discharge indices (Arbin convention)
                    dt_dis = np.diff(t)[inds - 1]
                    if np.any(dt_dis < 0):
                        continue
                    q_rect = np.sum(np.abs(cur[inds]) * dt_dis) / 3600.0
                    # Trapezoidal integral
                    i_prev = np.abs(cur[inds - 1])
                    i_curr = np.abs(cur[inds])
                    q_trap = np.sum(0.5 * (i_prev + i_curr) * dt_dis) / 3600.0
                    y_pre = 100.0 * q_pre / 1.1
                    y_old = 100.0 * q_old / 1.1
                    y_rect = 100.0 * q_rect / 1.1
                    y_trap = 100.0 * q_trap / 1.1
                    if not (40.0 < y_pre <= 108.0):
                        continue
                    n_tot += 1
                    i_ccs.append(float(np.median(np.abs(cur[inds])) * 1000.0))
                    dt0s.append(float(t[k0] - t[k0 - 1]))
                    pre_minus_old.append(y_pre - y_old)
                    pre_vs_rect.append(y_pre - y_rect)
                    old_vs_rect.append(y_old - y_rect)
                    pre_vs_trap.append(y_pre - y_trap)
        rows.append(
            dict(
                cell=cell,
                n=n_tot,
                med_i_dis_mA=float(np.median(i_ccs)),
                med_dt_first_s=float(np.median(dt0s)),
                med_pre_minus_old=float(np.median(pre_minus_old)),
                mae_pre_vs_rect=float(np.mean(np.abs(pre_vs_rect))),
                med_pre_minus_rect=float(np.median(pre_vs_rect)),
                mae_old_vs_rect=float(np.mean(np.abs(old_vs_rect))),
                med_old_minus_rect=float(np.median(old_vs_rect)),
                mae_pre_vs_trap=float(np.mean(np.abs(pre_vs_trap))),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e1_external_05c_integral_check.csv", index=False)
    print("\n[2] External 0.5C integral check (CS2_33, CS2_34):")
    print(df.to_string(index=False))


# 3. Signal-level tie-handling ablation + IC integral conservation
def audit_tie_handling_and_ic_integral() -> None:
    mat = loadmat(ROOT / "datasets" / "Oxford_Battery_Degradation_Dataset_1.mat", simplify_cells=True)
    # Load Oxford 8 cells and CALCE 4 cells via src.sensor.cohort
    cohorts = {
        "oxford": [load_cohort(ROOT / "datasets", f"Cell{i}", mat, False) for i in range(1, 9)],
        "calce": [load_cohort(ROOT / "datasets", f"CS2_{i}", None, False) for i in (35, 36, 37, 38)],
    }
    rows = []
    for ds_key, regimes in [("oxford", [1, 15]), ("calce", [1])]:
        for stride in regimes:
            for cond in ["clean", "noise_5mV", "noise_10mV", "adc_5mV"]:
                draws = range(5) if cond.startswith("noise_") else [0]
                for mode in ["sort_first", "sort_mean", "pava_mean"]:
                    cell_stats = []
                    for cell_recs in cohorts[ds_key]:
                        draw_stats = []
                        for draw in draws:
                            ic_maes, revs, int_errs, neg_fracs = [], [], [], []
                            att, ok_cnt = 0, 0
                            for r, v, q, t, target in cell_recs:
                                att += 1
                                if cond == "clean":
                                    vn = v.copy()
                                elif cond == "adc_5mV":
                                    vn = np.rint(v / 0.005) * 0.005
                                else:
                                    sd = 0.005 if cond == "noise_5mV" else 0.010
                                    vn = v + white(r["cell"], r["record"], 42 + draw, len(v)) * sd
                                vs, qs = vn[::stride], q[::stride]
                                x = recon_signal(vs, qs, mode)
                                if x is None or not np.isfinite(x).all():
                                    continue
                                ok_cnt += 1
                                dq, ic, vg = x[0], x[1], x[2]
                                ic_maes.append(float(np.mean(np.abs(ic - target[1]))))
                                revs.append(float(100.0 * np.mean(np.diff(dq) < 0)))
                                # IC integral conservation: trapz(IC, V) vs (DeltaQ(4.0) - DeltaQ(3.7))
                                ic_int = float(np.trapezoid(ic, vg)) if hasattr(np, "trapezoid") else float(np.trapz(ic, vg))
                                dq_span = float(dq[-1] - dq[0])
                                int_errs.append(abs(ic_int - dq_span))
                                neg_fracs.append(float(100.0 * np.mean(ic < 0)))
                            draw_stats.append(
                                (
                                    100.0 * ok_cnt / att,
                                    float(np.mean(ic_maes)) if ic_maes else np.nan,
                                    float(np.mean(revs)) if revs else np.nan,
                                    float(np.mean(int_errs)) if int_errs else np.nan,
                                    float(np.mean(neg_fracs)) if neg_fracs else np.nan,
                                )
                            )
                        cell_stats.append(np.nanmean(draw_stats, axis=0))
                    mean_stats = np.nanmean(cell_stats, axis=0)
                    rows.append(
                        dict(
                            dataset=ds_key,
                            stride=stride,
                            condition=cond,
                            method=mode,
                            yield_pct=float(mean_stats[0]),
                            ic_mae_AhV=float(mean_stats[1]),
                            reversal_pct=float(mean_stats[2]),
                            ic_int_abs_err_mAh=float(1000.0 * mean_stats[3]),
                            neg_ic_pct=float(mean_stats[4]),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ic_integral_and_tie_ablation_signal.csv", index=False)
    print("\n[3] Signal-level tie-handling & IC integral conservation:")
    print(df.to_string(index=False))


# 4. Known-ground-truth synthetic smooth Q(V) / IC(V) curve benchmark (P2)
def audit_synthetic_ground_truth() -> None:
    """Analytical two-peak battery charging curve with exact known V_true(t), Q_true(t), IC_true(V)."""
    # Define analytical IC_true(V) = dQ/dV (Ah/V) on [3.55, 4.15] V matching realistic ~0.74 Ah 1C cell
    def ic_true_fn(v: np.ndarray) -> np.ndarray:
        # Smooth two-peak Lorentzian + broad baseline matching Oxford/CALCE two-peak LCO/NCO shape
        return (
            0.35
            + 3.20 / (1.0 + ((v - 3.81) / 0.032) ** 2)
            + 1.65 / (1.0 + ((v - 3.93) / 0.040) ** 2)
        )

    def q_true_fn(v: np.ndarray) -> np.ndarray:
        # Exact antiderivative of ic_true_fn relative to v0=3.55 V
        def F(x):
            return (
                0.35 * x
                + 3.20 * 0.032 * np.arctan((x - 3.81) / 0.032)
                + 1.65 * 0.040 * np.arctan((x - 3.93) / 0.040)
            )
        return F(v) - F(3.55)

    # Invert Q_true(V) -> V_true(t) at constant 1C current I_cc = 0.74 A (dt = 1 s => dQ = 0.74/3600 Ah)
    v_dense = np.linspace(3.55, 4.15, 200001)
    q_dense = q_true_fn(v_dense)
    i_cc = 0.74
    t_max = float(q_dense[-1] * 3600.0 / i_cc)
    t_1hz = np.arange(0.0, t_max, 1.0)
    q_1hz = i_cc * t_1hz / 3600.0
    v_1hz = np.interp(q_1hz, q_dense, v_dense)

    v_grid = np.linspace(3.7, 4.0, 100, dtype=np.float64)
    ic_exact = ic_true_fn(v_grid)
    dq_exact = q_true_fn(v_grid) - q_true_fn(np.array([3.7]))[0]
    dq_span_exact = float(dq_exact[-1] - dq_exact[0])

    # Analytical P_inv verification at 1 Hz (dt=1s) and 30 s (dt=30s) inside [3.7, 4.0]
    from scipy.stats import norm
    rng = np.random.default_rng(2026)

    def block_avg(a: np.ndarray, k: int) -> np.ndarray:
        n = (len(a) // k) * k
        return a[:n].reshape(-1, k).mean(axis=1)

    regimes = [
        ("1Hz_native", 1, "inst"),
        ("15x_inst", 15, "inst"),
        ("15x_block_nat", 15, "block_nat"),
        ("15x_block_varmatch", 15, "block_varmatch"),
        ("30s_native", 30, "inst"),
    ]
    rows = []
    n_draws = 50
    for reg_name, stride, mode_ds in regimes:
        # Select methods appropriate to sampling rate (including 300s and 600s equal-time SG!)
        m_300 = int(round(300 / stride)) + 1
        if m_300 % 2 == 0:
            m_300 += 1
        m_600 = int(round(600 / stride)) + 1
        if m_600 % 2 == 0:
            m_600 += 1
        methods = [
            ("sort_first", "sort_first"),
            ("sort_mean", "sort_mean"),
            ("pava_mean", "pava_mean"),
            ("sg_21", "sg_21"),
            (f"sg_300s(M={m_300})", f"sg_{m_300}"),
            (f"sg_600s(M={m_600})", f"sg_{m_600}"),
        ]
        for cond, sd_v, is_adc in [("noise_5mV", 0.005, False), ("noise_10mV", 0.010, False), ("adc_5mV", 0.005, True)]:
            draws = range(1 if is_adc else n_draws)
            # Compute theoretical & empirical P_inv for Gaussian conditions
            v_base_s = block_avg(v_1hz, stride) if mode_ds.startswith("block") else v_1hz[::stride]
            m_win = (v_base_s >= 3.7) & (v_base_s <= 4.0)
            dv_in = np.diff(v_base_s)[m_win[:-1] & m_win[1:]]
            eff_sd = sd_v / np.sqrt(stride) if mode_ds == "block_nat" else sd_v
            p_inv_theo = float(100.0 * np.mean(norm.cdf(-dv_in / (np.sqrt(2.0) * eff_sd)))) if not is_adc else np.nan

            for mlbl, mcode in methods:
                ic_maes, dq_maes, int_errs, revs, p_inv_emps = [], [], [], [], []
                for _ in draws:
                    if is_adc:
                        vn_1hz = np.rint(v_1hz / sd_v) * sd_v
                        vs = block_avg(vn_1hz, stride) if mode_ds.startswith("block") else vn_1hz[::stride]
                        qs = block_avg(q_1hz, stride) if mode_ds.startswith("block") else q_1hz[::stride]
                    else:
                        if mode_ds == "inst":
                            vn_1hz = v_1hz + rng.normal(0.0, sd_v, size=len(v_1hz))
                            vs, qs = vn_1hz[::stride], q_1hz[::stride]
                        elif mode_ds == "block_nat":
                            vn_1hz = v_1hz + rng.normal(0.0, sd_v, size=len(v_1hz))
                            vs, qs = block_avg(vn_1hz, stride), block_avg(q_1hz, stride)
                        elif mode_ds == "block_varmatch":
                            vs_clean = block_avg(v_1hz, stride)
                            qs = block_avg(q_1hz, stride)
                            vs = vs_clean + rng.normal(0.0, sd_v, size=len(vs_clean))
                    if not is_adc:
                        p_inv_emps.append(float(100.0 * np.mean(np.diff(vs)[m_win[:-1] & m_win[1:]] < 0)))
                    x = recon_signal(vs, qs, mcode)
                    if x is None:
                        continue
                    dq, ic, vg = x[0], x[1], x[2]
                    ic_maes.append(float(np.mean(np.abs(ic - ic_exact))))
                    dq_maes.append(float(1000.0 * np.mean(np.abs(dq - dq_exact))))
                    ic_int = float(np.trapezoid(ic, vg)) if hasattr(np, "trapezoid") else float(np.trapz(ic, vg))
                    int_errs.append(float(1000.0 * abs(ic_int - float(dq[-1] - dq[0]))))
                    revs.append(float(100.0 * np.mean(np.diff(dq) < 0)))
                rows.append(
                    dict(
                        regime=reg_name,
                        stride=stride,
                        condition=cond,
                        eff_sigma_mV=round(1000.0 * eff_sd, 3) if not is_adc else 5.0,
                        method=mlbl,
                        p_inv_theo_pct=p_inv_theo,
                        p_inv_emp_pct=float(np.mean(p_inv_emps)) if p_inv_emps else np.nan,
                        ic_mae_vs_truth=float(np.mean(ic_maes)) if ic_maes else np.nan,
                        dq_mae_mAh=float(np.mean(dq_maes)) if dq_maes else np.nan,
                        reversal_pct=float(np.mean(revs)) if revs else np.nan,
                        ic_int_err_mAh=float(np.mean(int_errs)) if int_errs else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "synthetic_ground_truth_audit.csv", index=False)
    print("\n[4] Synthetic noise-free ground-truth benchmark (5 mV & ADC 5 mV excerpt):")
    sub = df[df["condition"].isin(["noise_5mV", "adc_5mV"])]
    print(sub[["regime", "condition", "eff_sigma_mV", "method", "ic_mae_vs_truth", "reversal_pct", "ic_int_err_mAh"]].to_string(index=False))


# 5. Per-cell coverage matrix across all 8 Oxford + 4 CALCE cells
def audit_per_cell_coverage() -> None:
    cr = pd.read_csv(ROOT / "evidence" / "cell_results.csv")
    # Clean benchmark LightTCN-CQR-r + Augmented 5mV & 10mV across QR/normalized/mixed/quality
    clean_base = cr[(cr["block"] == "baseline") & (cr["method"] == "LightTCN-CQR-r") & (cr["cohort"] == "label_qc")].copy()
    clean_base["regime"] = "clean_baseline"
    aug_ox = cr[(cr["dataset"] == "oxford") & (cr["variant"] == "augmented") & (cr["cohort"] == "eligible") & (cr["condition"].isin(["noise_5mV", "noise_10mV"])) & (cr["calibration"].isin(["QR", "normalized", "mixed", "quality"]))].copy()
    aug_ox["regime"] = "augmented"
    aug_ca = cr[(cr["dataset"] == "calce") & (cr["variant"] == "augmented") & (cr["cohort"] == "paired") & (cr["condition"].isin(["noise_5mV", "noise_10mV"])) & (cr["calibration"].isin(["QR", "normalized", "mixed", "quality"]))].copy()
    aug_ca["regime"] = "augmented"
    comb = pd.concat([clean_base, aug_ox, aug_ca], ignore_index=True)
    keep_cols = ["dataset", "regime", "condition", "calibration", "cell", "rmse_pp", "picp_pct", "mpiw_pp", "winkler_pp", "bias_pp"]
    comb[keep_cols].to_csv(OUT / "per_cell_coverage_matrix.csv", index=False)
    print("\n[5] Per-cell coverage matrix saved:", len(comb), "rows")
    print(comb[(comb["regime"] == "augmented") & (comb["condition"] == "noise_10mV") & (comb["calibration"] == "quality")][["dataset", "cell", "rmse_pp", "picp_pct", "mpiw_pp"]].to_string(index=False))


# 6. Exact training augmentation fallback-to-clean counts
def audit_augmentation_fallbacks() -> None:
    rows = []
    # Oxford (exp02)
    with zipfile.ZipFile(ROOT / "exp02_COMPLETE.zip") as z:
        for fn in sorted(n for n in z.namelist() if n.endswith("features.csv") and "/Cell" in n):
            cell = fn.split("/")[-2]
            df = pd.read_csv(io.BytesIO(z.read(fn)))
            tr = df[df["role"] == "train"]
            for cond, g in tr.groupby("condition"):
                rows.append(dict(dataset="oxford", cell=cell, condition=cond, n_total=len(g), n_fallback=int((g["valid"] == 0).sum())))
    # CALCE (exp03)
    with zipfile.ZipFile(ROOT / "exp03_COMPLETE.zip") as z:
        for fn in sorted(n for n in z.namelist() if n.endswith("features.csv.gz") and "/CS2_" in n):
            cell = fn.split("/")[-2]
            df = pd.read_csv(io.BytesIO(z.read(fn)), compression="gzip")
            tr = df[df["role"] == "train"]
            for cond, g in tr.groupby("condition"):
                rows.append(dict(dataset="calce", cell=cell, condition=cond, n_total=len(g), n_fallback=int((g["valid"] == 0).sum())))
    df = pd.DataFrame(rows)
    agg = df.groupby(["dataset", "condition"])[["n_total", "n_fallback"]].sum().reset_index()
    agg["fallback_pct"] = 100.0 * agg["n_fallback"] / agg["n_total"]
    agg.to_csv(OUT / "augmentation_fallback_counts.csv", index=False)
    print("\n[6] Exact training augmentation fallback counts:")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    audit_exact_c_op()
    audit_external_05c_integral()
    audit_tie_handling_and_ic_integral()
    audit_synthetic_ground_truth()
    audit_per_cell_coverage()
    audit_augmentation_fallbacks()
    print("\nAll fast P1/P2 audits completed cleanly.")
