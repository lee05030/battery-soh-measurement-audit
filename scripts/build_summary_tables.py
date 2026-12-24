"""Generate summary LaTeX tables (Tables 1, 2, and 3) programmatically from evidence/."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
TAB_DIR = ROOT / "outputs" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def fnum(val, dec: int = 3, dash: str = "--") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)) or pd.isna(val):
        return dash
    return f"{float(val):.{dec}f}"


def build_table1() -> None:
    w = pd.read_csv(EV / "windows.csv")
    cw = w[(w["dataset"] == "calce") & (w["stage"] == "all")]
    cw80 = w[(w["dataset"] == "calce") & (w["stage"] == "lt80")]
    ew = w[(w["dataset"] == "external") & (w["stage"] == "all")]
    ew80 = w[(w["dataset"] == "external") & (w["stage"] == "lt80")]

    # Deduplicated CALCE development denominators: 3,527 total (1,135 with SOH < 80%)
    dev_tot = 3527
    dev_lt80 = 1135

    def get_row(df_all, df_80, win, coh):
        ra = df_all[(df_all["window"] == win) & (df_all["cohort"] == coh)].iloc[0]
        r8 = df_80[(df_80["window"] == win) & (df_80["cohort"] == coh)].iloc[0]
        return ra, r8

    specs = [
        ("Development (4 cells)", "Lower (3.70--4.00 V)", "Eligible", cw, cw80, "main", "eligible", dev_tot, dev_lt80),
        ("Development (4 cells)", "Lower (3.70--4.00 V)", "Jump-filtered$^a$", cw, cw80, "main", "label_qc", dev_tot, dev_lt80),
        ("Development (4 cells)", "Upper (3.80--4.10 V)", "Eligible", cw, cw80, "high", "eligible", dev_tot, dev_lt80),
        ("Development (4 cells)", "Upper (3.80--4.10 V)", "Jump-filtered$^a$", cw, cw80, "high", "label_qc", dev_tot, dev_lt80),
        ("Development (4 cells)", "Dual-window route", "Eligible", cw, cw80, "route", "eligible", dev_tot, dev_lt80),
        ("Development (4 cells)", "Dual-window route", "Jump-filtered$^a$", cw, cw80, "route", "label_qc", dev_tot, dev_lt80),
    ]
    ext_specs = [
        ("External 0.5C (2 cells)", "Lower (3.70--4.00 V)", "Jump-filtered$^a$", ew, ew80, "main", "label_qc", 1495, 440),
        ("External 0.5C (2 cells)", "Dual-window route", "Eligible", ew, ew80, "route", "eligible", 1495, 440),
        ("External 0.5C (2 cells)", "Dual-window route", "Jump-filtered$^a$", ew, ew80, "route", "label_qc", 1495, 440),
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{CALCE window measurability, offline jump-filter sensitivity, and held-out external 0.5C transfer under the corrected pre-discharge capacity reference (LightTCN-CQR-r, 250 epochs, three seeds). All retained Oxford cycles ($517/517$ across $8$ cells) are extractable in the lower window. RMSE, MPIW, and Winkler are in SOH percentage points (pp); PICP and worst-cell Min PICP are in percent.}",
        r"\label{tab:windows}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llllrrrrrr}",
        r"\toprule",
        r"Cohort & Window & Filter & Usable / Cand. & SOH $<$80\% & RMSE & PICP & Min PICP & MPIW & Winkler \\",
        r"\midrule",
    ]

    for grp in (specs, ext_specs):
        for cohort_lbl, win_lbl, filt_lbl, dfa, df8, win, coh, tot, lt80 in grp:
            ra, r8 = get_row(dfa, df8, win, coh)
            lines.append(
                f"{cohort_lbl} & {win_lbl} & {filt_lbl} & "
                f"{int(ra['used'])}/{tot} & {int(r8['used'])}/{lt80} & "
                f"{fnum(ra['rmse_pp'],3)} & {fnum(ra['picp_pct'],2)} & "
                f"{fnum(ra['min_cell_picp_pct'],2)} & {fnum(ra['mpiw_pp'],3)} & {fnum(ra['winkler_pp'],3)} \\\\"
            )
        if grp is specs:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"$^a$Jump-filtered rows exclude test records with offline reference SOH jumps $>8\;\mathrm{pp}$ ($73$ lower-window and $94$ dual-window development records; $71/73$ and $92/94$ exhibit incomplete CV termination with terminal current $I_{\mathrm{end}} > 0.10\;\mathrm{A}$). Development denominators exclude four failed candidate cycles identified by duplicate worksheet hashes ($3{,}527$ total and $1{,}135$ with $\mathrm{SOH} < 80\%$; raw workbook counts were $3{,}531$ and $1{,}139$). Development models are trained and calibrated on jump-filtered folds; extended cohort tables (\texttt{build\_extended\_tables.py}) verify nested-LOCO LightTCN+CQR-r, Ridge, and GPR behavior across Eligible, end-of-charge (post-CV, label-free) Protocol-QC ($I_{\mathrm{end}} \le 0.10\;\mathrm{A}$), and Jump-filtered cohorts, including the $\mathrm{SOH} < 80\%$ subgroup. The $0.01$ percentage-point PICP ($95.36\%$ vs.\ $95.37\%$) and $0.05$ percentage-point Min PICP ($87.28\%$ vs.\ $87.33\%$) differences between Table~\ref{tab:windows} and Table~\ref{tab:baselines} reflect independent GPU reruns of the identical pipeline.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (TAB_DIR / "table1_windows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_table2() -> None:
    b = pd.read_csv(EV / "baselines.csv")
    bc = b[b["dataset"] == "calce"].set_index("method")
    bo = b[b["dataset"] == "oxford"].set_index("method")

    groups = [
        [
            ("LightTCN-CQR-r", r"\textbf{LightTCN-CQR-r}", True),
            ("LightTCN-CQR-std", "LightTCN-CQR-std", False),
            ("LightTCN-QR", "LightTCN-QR (uncalibrated)", False),
            ("no_IC-CQR-r", "LightTCN w/o IC", False),
            ("no_dilation-CQR-r", "LightTCN w/o dilation", False),
        ],
        [
            ("Ridge", "Ridge", False),
            ("GPR", "GPR", False),
            ("XGBoost", "XGBoost", False),
            ("LSTM-CQR-r", "LSTM-CQR-r", False),
            ("MS-CNN-ECA-CQR-r", "MS-CNN-ECA-CQR-r", False),
            ("MC-Dropout", "MC-Dropout (50 passes)", False),
        ],
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Clean-data benchmark and ablation results on the $[3.70, 4.00]\;\mathrm{V}$ lower window (CALCE corrected pre-discharge reference: $2{,}401$ jump-filtered records, $4$ cells; Oxford: $517$ records, $8$ cells). Neural models use three seeds ($250$ epochs; mean $\pm$ sample SD across seeds); tabular baselines use a single deterministic fit. RMSE and Winkler are in SOH pp; PICP and worst-cell Min PICP are in percent. Architecture specifications, inter-cell RMSE SDs, full $15$-method breakdowns, and forward latencies ($2.306\;\mathrm{ms}$ CALCE / $5.416\;\mathrm{ms}$ Oxford LightTCN ensembles vs.\ $12.461\;\mathrm{ms}$ MC-Dropout) are exported by \texttt{build\_extended\_tables.py}.}",
        r"\label{tab:baselines}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l crrr crrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{CALCE (4 cells, 2,401 records)} & \multicolumn{4}{c}{Oxford (8 cells, 517 records)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Method & RMSE (pp) & PICP (\%) & Min (\%) & Winkler & RMSE (pp) & PICP (\%) & Min (\%) & Winkler \\",
        r"\midrule",
    ]

    for g_i, grp in enumerate(groups):
        for mkey, mlbl, bold in grp:
            rc, ro = bc.loc[mkey], bo.loc[mkey]
            rc_str = f"{rc['rmse_pp']:.3f} $\\pm$ {rc['rmse_pp_sd']:.3f}" if pd.notna(rc["rmse_pp_sd"]) else f"{rc['rmse_pp']:.3f}"
            ro_str = f"{ro['rmse_pp']:.3f} $\\pm$ {ro['rmse_pp_sd']:.3f}" if pd.notna(ro["rmse_pp_sd"]) else f"{ro['rmse_pp']:.3f}"
            lines.append(
                f"{mlbl} & {rc_str} & {fnum(rc['picp_pct'],2)} & {fnum(rc['min_cell_picp_pct'],2)} & {fnum(rc['winkler_pp'],3)} & "
                f"{ro_str} & {fnum(ro['picp_pct'],2)} & {fnum(ro['min_cell_picp_pct'],2)} & {fnum(ro['winkler_pp'],3)} \\\\"
            )
        if g_i == 0:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    (TAB_DIR / "table2_baselines.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_table3() -> None:
    """Complete 2 x 4 factorial table: Training (Clean-retrained vs Noise-augmented) x Calibration (4 schemes)."""
    tr = pd.read_csv(EV / "training.csv")
    ox = tr[(tr["dataset"] == "oxford") & (tr["cohort"] == "eligible")]
    ca = tr[(tr["dataset"] == "calce") & (tr["cohort"] == "paired")]

    cal_order = [
        ("QR", "Uncalibrated QR"),
        ("normalized", "Clean CQR-r"),
        ("mixed", "Mixed CQR-r"),
        ("quality", "Quality-grouped CQR-r"),
    ]
    var_order = [
        ("retrained", "Clean-retrained"),
        ("augmented", "Noise-augmented"),
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Complete $2 \times 4$ factorial decoupling of training regime (clean-retrained vs.\ noise-augmented) and conformal calibration (four schemes) under isotonic reconstruction at $5$ and $10\;\mathrm{mV}$ Gaussian voltage noise. Within each training block, all four calibration methods share identical median point predictions (RMSE printed once). Calibration-only quality-grouped CQR-r on clean-retrained CALCE models inflates MPIW to $13.02$ and $13.63\;\mathrm{pp}$, whereas noise-augmented training cuts both RMSE and required interval width ($3.60$ and $4.74\;\mathrm{pp}$; $3.62\times$ and $2.88\times$ narrower). Oxford uses all $517$ records ($200$ epochs); CALCE uses paired common records ($250$ epochs). Three-seed SDs, per-cell coverage breakdowns, training fallback counts, clean ($0\;\mathrm{mV}$) penalties, and $\pm 5\;\mathrm{mV}$ bias blocks are included in the extended calibration tables.}",
        r"\label{tab:calibration}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lll rrrrr rrrrr}",
        r"\toprule",
        r" & & & \multicolumn{5}{c}{Oxford (8 cells, 200 ep)} & \multicolumn{5}{c}{CALCE (4 cells, 250 ep)} \\",
        r"\cmidrule(lr){4-8}\cmidrule(lr){9-13}",
        r"Noise & Training & Calibration & RMSE & PICP & Min & MPIW & Wink. & RMSE & PICP & Min & MPIW & Wink. \\",
        r"\midrule",
    ]

    for c_i, (ck, clbl) in enumerate([("noise_5mV", "5 mV"), ("noise_10mV", "10 mV")]):
        for v_i, (vk, vlbl) in enumerate(var_order):
            for k_i, (calk, callbl) in enumerate(cal_order):
                ro = ox[(ox["variant"] == vk) & (ox["condition"] == ck) & (ox["calibration"] == calk)].iloc[0]
                rc = ca[(ca["variant"] == vk) & (ca["condition"] == ck) & (ca["calibration"] == calk)].iloc[0]
                c_txt = clbl if (v_i == 0 and k_i == 0) else ""
                v_txt = vlbl if k_i == 0 else ""
                ox_rmse = f"{ro['rmse_pp']:.3f}" if k_i == 0 else ""
                ca_rmse = f"{rc['rmse_pp']:.3f}" if k_i == 0 else ""
                if vk == "augmented" and k_i == 0:
                    ox_rmse = f"\\textbf{{{ox_rmse}}}"
                    ca_rmse = f"\\textbf{{{ca_rmse}}}"
                lines.append(
                    f"{c_txt} & {v_txt} & {callbl} & "
                    f"{ox_rmse} & {ro['picp_pct']:.2f} & {ro['min_cell_picp_pct']:.2f} & {ro['mpiw_pp']:.3f} & {ro['winkler_pp']:.3f} & "
                    f"{ca_rmse} & {rc['picp_pct']:.2f} & {rc['min_cell_picp_pct']:.2f} & {rc['mpiw_pp']:.3f} & {rc['winkler_pp']:.3f} \\\\"
                )
            if v_i == 0:
                lines.append(r"\addlinespace[2.5pt]")
        if c_i == 0:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}\scriptsize",
        r"Units: RMSE, MPIW, and Winkler (Wink.) in SOH pp; PICP and worst-cell coverage (Min) in percent. On Oxford, negative calibration margins ($\hat{\gamma} < 0$) under clean, mixed, and quality-grouped CQR-r trim intervals relative to uncalibrated QR; one-sided clamping $\hat{\gamma}_+ = \max(\hat{\gamma}, 0)$ raises Oxford $10\;\mathrm{mV}$ quality-grouped Min PICP from $76.54\%$ to $83.12\%$ ($2.650 \to 2.603\;\mathrm{pp}$ Winkler), though uncalibrated augmented QR retains lower Winkler ($2.484\;\mathrm{pp}$). Separating $5$ and $10\;\mathrm{mV}$ into a 4-band split ($[1.5, 3.5, 7.5]\;\mathrm{mV}$) reduces clean-retrained CALCE $5\;\mathrm{mV}$ MPIW to $7.19\;\mathrm{pp}$ (still $1.99\times$ wider than augmented $3.60\;\mathrm{pp}$) while raising $10\;\mathrm{mV}$ MPIW to $18.21\;\mathrm{pp}$ ($3.72\times$ wider than augmented $4.90\;\mathrm{pp}$; extended CQR margin table).",
        r"\end{minipage}",
        r"\end{table}",
    ]
    (TAB_DIR / "table3_calibration.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_table1()
    build_table2()
    build_table3()
    print("Generated 3 summary LaTeX tables in", TAB_DIR)
