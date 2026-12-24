"""Generate extended breakdown LaTeX tables (t01 - t24)
programmatically from evidence/ and control_audits/.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
EXP03_REV = ROOT / "evidence"
RA = ROOT / "control_audits"
SI_DIR = ROOT / "outputs" / "extended_tables"
SI_DIR.mkdir(parents=True, exist_ok=True)


def fnum(val, dec: int = 3, dash: str = "--") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)) or pd.isna(val):
        return dash
    return f"{float(val):.{dec}f}"


def fsigned(val, dec: int = 3, dash: str = "--") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)) or pd.isna(val):
        return dash
    return f"{float(val):+.{dec}f}"


def fpm(val, sd, dec: int = 3) -> str:
    if val is None or pd.isna(val):
        return "--"
    if sd is None or pd.isna(sd):
        return f"{float(val):.{dec}f}"
    return f"{float(val):.{dec}f} $\\pm$ {float(sd):.{dec}f}"


def esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def wrap_table(
    label: str,
    caption: str,
    colspec: str,
    header_rows: list[str],
    body_rows: list[str],
    footnote: str | None = None,
    tabcolsep: str = "4pt",
    font_cmd: str = r"\footnotesize",
) -> str:
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        font_cmd,
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        *header_rows,
        r"\midrule",
        *body_rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
    ]
    if footnote:
        lines += [
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\scriptsize",
            footnote,
            r"\end{minipage}",
        ]
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def build_s1() -> None:
    # Table S1: Archive SHA-256 provenance + Oxford overlap check
    src = pd.read_csv(EV / "sources.csv")
    ov = pd.read_csv(EV / "oxford_overlap.csv")
    rows = []
    for _, r in src.iterrows():
        sha = str(r["sha256"])
        sha_short = f"\\texttt{{{sha[:16]}...{sha[-12:]}}}"
        mb = float(r["bytes"]) / (1024 * 1024)
        rows.append(
            f"\\texttt{{{esc(r['source'])}}} & \\texttt{{{esc(r['archive'])}}} & {mb:.2f} & {sha_short} \\\\"
        )
    ov_str = "; ".join(
        f"{esc(r['metric'])}: max gap {float(r['max_abs_gap']):.2e}"
        for _, r in ov.iterrows()
    )
    t1 = wrap_table(
        "tab:s1_sources",
        "SHA-256 provenance registry of the six consolidated formal server experiment archives integrated into \\texttt{evidence}.",
        "llrl",
        [r"Experiment ID & Archive filename & Size (MiB) & SHA-256 digest (prefix...suffix) \\"],
        rows,
        footnote=(
            f"Cross-package overlap audit between \\texttt{{exp02}} and \\texttt{{exp03}} on identical Oxford native frozen runs "
            f"($1{{,}}080$ matched cell--seed--condition--method groups): {ov_str}. Only \\texttt{{exp03}} is retained for main figures."
        ),
    )
    (SI_DIR / "s1_sources.tex").write_text(t1, encoding="utf-8")

    # Table S2: Independent current-time integral verification of CALCE Eq. (1) across 1C dev + 0.5C external cells
    e1_all = pd.read_csv(RA / "e1_unified_all6_integral_check.csv")
    e1 = e1_all[e1_all["cohort"] == "dev_1C"]
    e1_ext = e1_all[e1_all["cohort"] == "ext_0.5C"]
    rows = [r"\multicolumn{9}{l}{\textbf{Panel A: CALCE $1\mathrm{C}$ development cohort ($3{,}531$ raw candidate cycles; $3{,}527$ after dropping $4$ duplicate worksheet hashes)}} \\"]
    rows.append(r"\addlinespace[1.5pt]")
    for _, r in e1.iterrows():
        rows.append(
            f"\\texttt{{{esc(r['cell'])}}} & {int(r['n'])} & {r['med_i_dis_mA']:.2f} & {r['med_dt_first_s']:.3f} & "
            f"{r['med_pre_minus_old']:+.4f} & {r['mae_pre_vs_rect']:.5f} & {r['med_pre_minus_rect']:+.5f} & "
            f"{r['mae_old_vs_rect']:.4f} & {r['med_old_minus_rect']:+.4f} \\\\"
        )
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{l}{\textbf{Panel B: CALCE $0.5\mathrm{C}$ external transfer cohort ($1{,}495$ candidate cycles out of $1{,}649$ raw workbook cycles)}} \\")
    rows.append(r"\addlinespace[1.5pt]")
    for _, r in e1_ext.iterrows():
        rows.append(
            f"\\texttt{{{esc(r['cell'])}}} & {int(r['n'])} & {r['med_i_dis_mA']:.2f} & {r['med_dt_first_s']:.3f} & "
            f"{r['med_pre_minus_old']:+.4f} & {r['mae_pre_vs_rect']:.5f} & {r['med_pre_minus_rect']:+.5f} & "
            f"{r['mae_old_vs_rect']:.4f} & {r['med_old_minus_rect']:+.4f} \\\\"
        )
    t_e1 = wrap_table(
        "tab:s1_integral",
        "Same-channel current--time integration audit validating the CALCE pre-discharge capacity-counter convention of equation~(1) across all four $1\\mathrm{C}$ development cells (Panel~A) and both $0.5\\mathrm{C}$ external transfer cells (Panel~B).",
        "lrrrrrrrr",
        [
            r"Cell & Cycles & Med. $|I_{\mathrm{dis}}|$ (mA) & Med. $\Delta t_0$ (s) & Pre $-$ Old (pp) & "
            r"MAE Pre vs.\ $Q_{\mathrm{rect}}$ & Med. Pre $-$ $Q_{\mathrm{rect}}$ & MAE Old vs.\ $Q_{\mathrm{rect}}$ & Med. Old $-$ $Q_{\mathrm{rect}}$ \\"
        ],
        rows,
        footnote=(
            "$Q_{\\mathrm{rect}} = \\frac{1}{3600}\\sum_{k \\in \\mathcal{I}_{\\mathrm{dis}}} |I_k|(t_k - t_{k-1})$ is the Arbin-consistent backward-rectangular current--time integral over the full discharge step, including the first interval $\\Delta t_0 = t_{k_0} - t_{k_0-1}$. "
            "Pre-discharge subtraction matches $Q_{\\mathrm{rect}}$ to $0.0007$--$0.0011\\;\\mathrm{pp}$ MAE across all six $1\\mathrm{C}$ ($|I_{\\mathrm{dis}}| \\approx 1{,}100\\;\\mathrm{mA}$) and $0.5\\mathrm{C}$ ($|I_{\\mathrm{dis}}| \\approx 550\\;\\mathrm{mA}$) cells. On external $0.5\\mathrm{C}$ cells ($730$ \\texttt{CS2\\_33} and $765$ \\texttt{CS2\\_34} candidates matching Table~1 and Table~S5), \\texttt{CS2\\_33} logs $\\Delta t_0 \\approx 30.013\\;\\mathrm{s}$ (median $+0.4170\\;\\mathrm{pp}$ shift, matching $30.013/7200 = 0.4168\\;\\mathrm{pp}$ at $0.5\\mathrm{C}$), whereas most \\texttt{CS2\\_34} cycles log an immediate first discharge sample ($\\Delta t_0 \\approx 0.014\\;\\mathrm{s}$, median $+0.0002\\;\\mathrm{pp}$, while remaining $30\\;\\mathrm{s}$-step cycles yield $0.0625\\;\\mathrm{pp}$ old-convention MAE), explaining the pooled $+0.2524\\;\\mathrm{pp}$ external median shift. For Oxford, the Bio-Logic discharge counter resets strictly to $0.000\\;\\mathrm{mAh}$ at the initial sample across all $519$ cycles, and $2$ cycles (\\texttt{Cell2 cyc7500}, $+8.22\\;\\mathrm{pp}$; \\texttt{Cell5 cyc5000}, $-20.16\\;\\mathrm{pp}$) are excluded by the $>8\\;\\mathrm{pp}$ jump screen. This audit confirms internal computation consistency on the recorded current channel rather than calibrating against an independent external instrument."
        ),
        tabcolsep="3.2pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s1_integral.tex").write_text(t_e1, encoding="utf-8")

    # Table S3: CALCE pre-discharge reference sensitivity
    ref = pd.read_csv(EV / "reference_only.csv")
    ref = ref[ref["dataset"] == "calce"].copy()
    w_map = {"main": "Lower (3.70--4.00 V)", "high": "Upper (3.80--4.10 V)", "route": "Dual-window route"}
    g_map = {
        "all": "All eligible",
        "jump_qc": "Jump-filtered",
        "both_qc": "Common (both QC)",
        "low_current": "Terminal $I \\le 0.10$ A",
        "high_current": "Terminal $I > 0.10$ A",
    }
    v_map = {"old": "Old label", "rescore": "Rescore only", "refit": "Refit (corrected)"}
    rows = []
    for wm in ["main", "high", "route"]:
        for grp in ["all", "jump_qc", "both_qc", "high_current"]:
            sub = ref[(ref["method"] == wm) & (ref["group"] == grp)].set_index("version")
            for idx_v, ver in enumerate(["old", "rescore", "refit"]):
                if ver not in sub.index:
                    continue
                r = sub.loc[ver]
                w_txt = w_map[wm] if idx_v == 0 else ""
                g_txt = g_map[grp] if idx_v == 0 else ""
                rows.append(
                    f"{w_txt} & {g_txt} & {v_map[ver]} & {int(r['n'])} & "
                    f"{fnum(r['rmse_pp'],3)} & {fsigned(r['bias_pp'],3)} & "
                    f"{fnum(r['picp_pct'],2)} & {fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
                )
            if not (wm == "route" and grp == "high_current"):
                rows.append(r"\addlinespace[2pt]")
        if wm != "route":
            rows.append(r"\midrule")

    t3 = wrap_table(
        "tab:s1_reference",
        "CALCE discharge-capacity reference sensitivity comparing first-discharge-sample subtraction (Old label), scoring old-label models against corrected pre-discharge labels (Rescore only), and retraining/recalibrating on corrected pre-discharge labels (Refit).",
        "lllrrrrrr",
        [r"Window & Evaluation cohort & Version & $N$ & RMSE (pp) & Bias (pp) & PICP (\%) & MPIW (pp) & Winkler (pp) \\"],
        rows,
        footnote=(
            "Pre-discharge correction shifts CALCE reference SOH by $+0.8335$ pp median on development cells ($+0.2524$ pp on external cells). "
            "Terminal $I > 0.10$ A isolates cycles with incomplete CV termination ($92$ of $94$ dual-window jump outliers; $71$ of $73$ lower-window jump outliers), exhibiting $0.00\\%$ empirical coverage and $+10.40$ to $+11.22$ pp mean bias ($+11.20$ pp on dual-window route)."
        ),
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s1_reference.tex").write_text(t3, encoding="utf-8")


def build_s2() -> None:
    # Table S4: Complete CALCE multi-window and aging-stage breakdown (deduplicated denominators)
    w = pd.read_csv(EV / "windows.csv")
    cw = w[w["dataset"] == "calce"].copy()
    w_map = {"main": "Lower", "high": "Upper", "route": "Dual-route"}
    c_map = {"eligible": "Eligible", "label_qc": "Jump-filtered", "common": "Common QC", "fallback": "Fallback only"}
    s_map = {"all": "All", "ge90": "$\\ge 90\\%$", "mid80": "$80$--$90\\%$", "lt80": "$<80\\%$"}
    # Deduplicated CALCE denominators for total and lt80 (4 duplicate sheets had SOH < 80% and failed extraction)
    dedup_att = {"all": 3527, "lt80": 1135}
    rows = []
    for win in ["main", "high", "route"]:
        for coh in ["eligible", "label_qc", "common", "fallback"]:
            sub = cw[(cw["window"] == win) & (cw["cohort"] == coh)]
            if sub.empty:
                continue
            sub = sub.set_index("stage")
            for i_s, stg in enumerate(["all", "ge90", "mid80", "lt80"]):
                if stg not in sub.index:
                    continue
                r = sub.loc[stg]
                att = int(r["attempts"])
                if coh in ("eligible", "label_qc") and stg in dedup_att and att in (3531, 1139):
                    att = dedup_att[stg]
                elif coh == "fallback" and att in (1057, 986):
                    att = att - 4
                rows.append(
                    f"{w_map[win] if i_s == 0 else ''} & {c_map[coh] if i_s == 0 else ''} & {s_map[stg]} & "
                    f"{int(r['used'])}/{att} & {int(r['cells_scored'])} & "
                    f"{fnum(r['rmse_pp'],3)} & {fnum(r['picp_pct'],2)} & {fnum(r['min_cell_picp_pct'],2)} & "
                    f"{fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
                )
            rows.append(r"\addlinespace[2pt]")
        if win != "route":
            rows.append(r"\midrule")

    t4 = wrap_table(
        "tab:s2_calce_windows",
        "Complete CALCE development multi-window and aging-stage breakdown under the corrected pre-discharge capacity reference (LightTCN-CQR-r, 250 epochs, three seeds; deduplicated candidate denominators).",
        "lllrr rrrrr",
        [r"Window & Cohort & SOH stage & Usable/Cand. & Cells & RMSE (pp) & PICP (\%) & Min PICP (\%) & MPIW (pp) & Winkler (pp) \\"],
        rows,
        footnote=(
            "Deduplicated denominators exclude four candidate cycles identified by duplicate worksheet hashes ($3{,}527$ total; $1{,}135$ with $\\mathrm{SOH}<80\\%$). "
            "Fallback only denotes cycles failing the lower $[3.70, 4.00]$ V window and routed to the upper $[3.80, 4.10]$ V model."
        ),
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s2_calce_windows.tex").write_text(t4, encoding="utf-8")

    # Table S5: Oxford four-window + aging stages & CALCE External 0.5C summary
    diag = pd.read_csv(EV / "diagnostics.csv")
    base = pd.read_csv(EV / "baselines.csv")
    ox_main = base[(base["dataset"] == "oxford") & (base["method"] == "LightTCN-CQR-r")].iloc[0]
    ox_w = diag[diag["block"] == "oxford_windows"].set_index("window")
    ox_age = diag[(diag["dataset"] == "oxford") & (diag["block"] == "age")].set_index("stage")

    rows = [r"\multicolumn{9}{l}{\textbf{Panel A: Oxford four-window sensitivity and aging-stage breakdown (8 cells, 250 epochs, unperturbed)}} \\"]
    rows.append(r"\addlinespace[2pt]")
    for lbl, r in [
        ("3.60--3.90 V", ox_w.loc["360_390"]),
        ("3.70--4.00 V (main)", ox_main),
        ("3.75--3.95 V", ox_w.loc["375_395"]),
        ("3.80--4.10 V", ox_w.loc["380_410"]),
    ]:
        rows.append(
            f"Window & {lbl} & {int(r['used'])} & {int(r['cells_scored'])} & "
            f"{fpm(r['rmse_pp'], r['rmse_pp_sd'], 3)} & {fnum(r['picp_pct'],2)} & "
            f"{fnum(r['min_cell_picp_pct'],2)} & {fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
        )
    rows.append(r"\addlinespace[2pt]")
    for stg, slbl in [("ge90", "Main: SOH $\\ge 90\\%$"), ("mid80", "Main: SOH $80$--$90\\%$"), ("lt80", "Main: SOH $<80\\%$ (7 cells)")]:
        r = ox_age.loc[stg]
        rows.append(
            f"Stage & {slbl} & {int(r['used'])} & {int(r['cells_scored'])} & "
            f"{fpm(r['rmse_pp'], r['rmse_pp_sd'], 3)} & {fnum(r['picp_pct'],2)} & "
            f"{fnum(r['min_cell_picp_pct'],2)} & {fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
        )

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{l}{\textbf{Panel B: Held-out CALCE external 0.5C transfer (\texttt{CS2\_33}, \texttt{CS2\_34}; trained only on 1C development cells)}} \\")
    rows.append(r"\addlinespace[2pt]")
    ew = w[(w["dataset"] == "external") & (w["stage"] == "all") & (w["cohort"].isin(["eligible", "label_qc"]))]
    for win, wlbl in [("main", "Lower (3.70--4.00 V)"), ("high", "Upper (3.80--4.10 V)"), ("route", "Dual-window route")]:
        for coh, clbl in [("eligible", "Eligible"), ("label_qc", "Jump-filtered")]:
            sub = ew[(ew["window"] == win) & (ew["cohort"] == coh)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append(
                f"{wlbl} & {clbl} (2 cells) & {int(r['used'])}/{int(r['attempts'])} & 2 & "
                f"{fpm(r['rmse_pp'], r['rmse_pp_sd'], 3)} & {fnum(r['picp_pct'],2)} & "
                f"{fnum(r['min_cell_picp_pct'],2)} & {fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
            )

    t5 = wrap_table(
        "tab:s2_oxford_external",
        "Oxford four-window sensitivity and aging-stage breakdown (Panel A) alongside held-out CALCE external 0.5C transfer summary across windows (Panel B).",
        "llrr crrrr",
        [r"Category & Setting & Usable & Cells & RMSE (pp) & PICP (\%) & Min PICP (\%) & MPIW (pp) & Winkler (pp) \\"],
        rows,
        footnote=(
            "Seven Oxford cells reach $\\mathrm{SOH} < 80\\%$ with $\\ge 3$ cycles ($113$ records). "
            "External CALCE models are trained exclusively on $1\\mathrm{C}$ development cells (\\texttt{CS2\\_35}--\\texttt{CS2\\_38}) with zero recalibration on external $0.5\\mathrm{C}$ cells. "
            "In Panel~B, dual-window routing uses a label-free initial-voltage gate ($v_{\\min} \\le 3.70\\;\\mathrm{V}$ selects the lower branch; $v_{\\min} > 3.70\\;\\mathrm{V}$ selects the upper branch); on \\texttt{CS2\\_34}, $3$ cycles satisfied $v_{\\min} \\le 3.70\\;\\mathrm{V}$ yet failed secondary lower-window checks while passing the upper window, yielding $1{,}396$ vs.\\ $1{,}399$ eligible ($1{,}359$ vs.\\ $1{,}362$ jump-filtered) routed cycles."
        ),
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s2_oxford_external.tex").write_text(t5, encoding="utf-8")

    # Table S6 (NEW): Signed bias & aging-stage breakdown of external 0.5C transfer
    eb = pd.read_csv(RA / "external_05c_bias_stages.csv")
    rows = []
    for win, wlbl in [("main", "Lower"), ("route", "Dual-route")]:
        for coh, clbl in [("eligible", "Eligible"), ("label_qc", "Jump-filtered")]:
            sub = eb[(eb["window"] == win) & (eb["cohort"] == coh)]
            for i_r, (cell, stg, slbl) in enumerate([
                ("CS2_33", "all", "All"), ("CS2_33", "ge90", "$\\ge 90\\%$"), ("CS2_33", "mid80", "$80$--$90\\%$"), ("CS2_33", "lt80", "$<80\\%$"),
                ("CS2_34", "all", "All"), ("CS2_34", "ge90", "$\\ge 90\\%$"), ("CS2_34", "mid80", "$80$--$90\\%$"), ("CS2_34", "lt80", "$<80\\%$"),
            ]):
                m = sub[(sub["cell"] == cell) & (sub["stage"] == stg)]
                if m.empty:
                    continue
                r = m.iloc[0]
                rows.append(
                    f"{wlbl if i_r == 0 else ''} & {clbl if i_r == 0 else ''} & "
                    f"\\texttt{{{esc(cell)}}} & {slbl} & {int(r['n'])} & "
                    f"{fnum(r['rmse_pp'],3)} & {fsigned(r['bias_pp'],3)} & {fnum(r['picp_pct'],2)} & "
                    f"{fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
                )
            if not (win == "route" and coh == "label_qc"):
                rows.append(r"\midrule")

    t6 = wrap_table(
        "tab:s2_external_bias",
        "Per-cell signed bias ($\\hat{y} - y_{\\mathrm{ref}}$) and aging-stage breakdown for held-out CALCE $0.5\\mathrm{C}$ external cells (\\texttt{CS2\\_33}, \\texttt{CS2\\_34}), diagnosing the joint cell-identity and discharge-rate measurand shift.",
        "llll rrrrrr",
        [r"Window & Cohort & Cell & Stage & $N$ & RMSE (pp) & Bias (pp) & PICP (\%) & MPIW (pp) & Winkler (pp) \\"],
        rows,
        footnote=(
            "Both held-out $0.5\\mathrm{C}$ cells exhibit negative prediction bias across aging stages, yet they differ sharply from one another under identical $0.5\\mathrm{C}$ discharge: on jump-filtered lower-window cycles, \\texttt{CS2\\_33} shows $-0.653\\;\\mathrm{pp}$ bias ($78.38\\%$ PICP) whereas \\texttt{CS2\\_34} shows $-2.943\\;\\mathrm{pp}$ bias ($24.34\\%$ PICP, already $-2.808\\;\\mathrm{pp}$ at fresh state $\\ge 90\\%$ SOH). This $2.29\\;\\mathrm{pp}$ inter-cell gap exceeds \\texttt{CS2\\_33}'s total shift and confirms that cell-specific and channel-logging differences (Table~\\ref{tab:s1_integral}) confound $0.5\\mathrm{C}$ versus $1\\mathrm{C}$ ohmic-drop effects."
        ),
        tabcolsep="3.2pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s2_external_bias.tex").write_text(t6, encoding="utf-8")


def build_s3() -> None:
    # Table S7 (NEW): Clean baseline architecture & uncertainty specification table
    rows = [
        r"\textbf{LightTCN} (\texttt{TCNQuantileNet}) & $3\times 100$ tensor & 3 residual blocks ($48$ ch, $k=3$, $d\in\{1,2,4\}$, BN+SiLU+Drop $0.1$), GAP, MLP $48\to 48\to 3$ & $38{,}547$ & Pinball + CQR-r / CQR-std / QR \\",
        r"LightTCN w/o dilation & $3\times 100$ tensor & Identical to LightTCN with $d\in\{1,1,1\}$ & $38{,}547$ & Pinball + CQR-r / QR \\",
        r"LightTCN w/o IC & $2\times 100$ ($[\Delta Q, V]$) & Identical to LightTCN without $\mathrm{d}Q/\mathrm{d}V$ input channel & $38{,}355$ & Pinball + CQR-r / QR \\",
        r"LSTM (\texttt{LSTMQuantileNet}) & $100\times 3$ sequence & 2-layer LSTM ($64$ hidden, Drop $0.1$), last step $\to$ MLP $64\to 48\to 3$ & $54{,}211$ & Pinball + CQR-r / QR \\",
        r"MS-CNN-ECA & $3\times 100$ tensor & 2 parallel multi-scale conv blocks ($k\in\{3,5,7\}$, $16$ ch/branch) + ECA + MaxPool(2) + MLP & $14{,}937$ & Pinball + CQR-r / QR \\",
        r"MC-Dropout CNN & $3\times 100$ tensor & 2 Conv1d blocks ($k=5$, $48$ ch, BN+SiLU+Drop $0.15$), MaxPool(2), GAP, MLP $48\to 48\to 1$ & $14{,}929$ & MSE; $T=50$ dropout passes ($\hat{\mu}\pm 1.96\hat{\sigma}$) \\",
        r"Ridge & 20 tabular features$^a$ & $\ell_2$-regularized linear regression ($\alpha=1.0$, \texttt{StandardScaler}) & 21 & Point estimate only \\",
        r"GPR & 20 tabular features$^a$ & Gaussian process, $\mathrm{Mat\acute{e}rn}(\nu=1.5)+\mathrm{WhiteKernel}(10^{-4})$, \texttt{normalize\_y=True} & -- & Gaussian predictive SD ($\hat{\mu}\pm 1.96\hat{\sigma}$) \\",
        r"XGBoost & 20 tabular features$^a$ & Gradient boosted trees ($200$ trees, max depth $4$, learning rate $0.05$, \texttt{hist}) & -- & Point estimate only \\",
    ]
    t_arch = wrap_table(
        "tab:s3_architectures",
        "Architecture, input representation, parameter count, and uncertainty-quantification specifications for all clean-data benchmark models.",
        "llll l",
        [r"Model & Input & Architecture / Hyperparameters & Params & Loss \& Interval Construction \\"],
        rows,
        footnote=(
            "$^a$Tabular baselines extract $20$ compact features from $\\Delta Q(V)$ and $\\mathrm{d}Q/\\mathrm{d}V$ ($10$ per channel: mean, SD, min, max, normalized peak position $\\arg\\max/L$, and $5$ uniform curve samples at stride $20$), standardized on training folds only. All neural models use AdamW (lr $1.5\\times 10^{-3}$, weight decay $10^{-5}$, batch size $64$, cosine annealing for pinball models) across three seeds (\\texttt{42, 43, 44})."
        ),
        tabcolsep="3.5pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s3_architectures.tex").write_text(t_arch, encoding="utf-8")

    # Table S8: Complete 15-method clean benchmarks + inter-cell RMSE SD
    b = pd.read_csv(EV / "baselines.csv")
    cr = pd.read_csv(EV / "cell_results.csv")
    inter_sd = cr.groupby("id")["rmse_pp"].std(ddof=1).to_dict()
    order = [
        "LightTCN-CQR-r", "LightTCN-CQR-std", "LightTCN-QR",
        "no_dilation-CQR-r", "no_dilation-QR",
        "no_IC-CQR-r", "no_IC-QR",
        "Ridge", "GPR", "XGBoost",
        "LSTM-CQR-r", "LSTM-QR",
        "MS-CNN-ECA-CQR-r", "MS-CNN-ECA-QR",
        "MC-Dropout",
    ]
    pretty = {
        "LightTCN-CQR-r": r"\textbf{LightTCN-CQR-r}",
        "LightTCN-CQR-std": "LightTCN-CQR-std",
        "LightTCN-QR": "LightTCN-QR (uncalibrated)",
        "no_dilation-CQR-r": "LightTCN w/o dilation (CQR-r)",
        "no_dilation-QR": "LightTCN w/o dilation (QR)",
        "no_IC-CQR-r": "LightTCN w/o IC (CQR-r)",
        "no_IC-QR": "LightTCN w/o IC (QR)",
        "Ridge": "Ridge regression",
        "GPR": "Gaussian process regression (GPR)",
        "XGBoost": "XGBoost",
        "LSTM-CQR-r": "LSTM-CQR-r",
        "LSTM-QR": "LSTM-QR",
        "MS-CNN-ECA-CQR-r": "MS-CNN-ECA-CQR-r",
        "MS-CNN-ECA-QR": "MS-CNN-ECA-QR",
        "MC-Dropout": "MC-Dropout (50 passes)",
    }
    bc = b[b["dataset"] == "calce"].set_index("method")
    bo = b[b["dataset"] == "oxford"].set_index("method")
    rows = []
    for m in order:
        rc, ro = bc.loc[m], bo.loc[m]
        sdc = inter_sd.get(rc["id"], np.nan)
        sdo = inter_sd.get(ro["id"], np.nan)
        rows.append(
            f"{pretty[m]} & {fpm(rc['rmse_pp'], rc['rmse_pp_sd'], 3)} & {fnum(sdc,3)} & "
            f"{fnum(rc['picp_pct'],2)} & {fnum(rc['min_cell_picp_pct'],2)} & {fnum(rc['mpiw_pp'],3)} & {fnum(rc['winkler_pp'],3)} & "
            f"{fpm(ro['rmse_pp'], ro['rmse_pp_sd'], 3)} & {fnum(sdo,3)} & "
            f"{fnum(ro['picp_pct'],2)} & {fnum(ro['min_cell_picp_pct'],2)} & {fnum(ro['mpiw_pp'],3)} & {fnum(ro['winkler_pp'],3)} \\\\"
        )
        if m in ("no_IC-QR", "XGBoost"):
            rows.append(r"\midrule")

    t8 = wrap_table(
        "tab:s3_baselines",
        "Complete 15-method unperturbed-data benchmark and ablation matrix on the $[3.70, 4.00]$ V lower window including inter-cell RMSE SD ($\\mathrm{SD}_{\\mathrm{cell}}$) and worst-cell coverage (Min).",
        "l crrrrr crrrrr",
        [
            r" & \multicolumn{6}{c}{CALCE (4 cells, 2,401 jump-filtered records)} & \multicolumn{6}{c}{Oxford (8 cells, 517 records)} \\",
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
            r"Method & RMSE (pp) & $\mathrm{SD}_{\mathrm{cell}}$ & PICP & Min & MPIW & Wink. & RMSE (pp) & $\mathrm{SD}_{\mathrm{cell}}$ & PICP & Min & MPIW & Wink. \\",
        ],
        rows,
        footnote=(
            "RMSE reports mean $\\pm$ sample SD across three training seeds (\\texttt{42, 43, 44}); $\\mathrm{SD}_{\\mathrm{cell}}$ is the sample SD of per-cell RMSE across the $4$ CALCE or $8$ Oxford cells, highlighting cell-to-cell heterogeneity relative to seed variability."
        ),
        tabcolsep="2.8pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s3_baselines.tex").write_text(t8, encoding="utf-8")

    # Table S9: Inference latency and parameter counts
    eff = pd.read_csv(EV / "efficiency.csv")
    rows = []
    for _, r in eff.iterrows():
        role = (
            "Single network"
            if int(r["K"]) == 1 and int(r["passes"]) == 1
            else (
                "CALCE 3-net LOCO ensemble"
                if int(r["K"]) == 3
                else ("Oxford 7-net LOCO ensemble" if int(r["K"]) == 7 else "Single net, 50 stochastic passes")
            )
        )
        rows.append(
            f"{esc(r['network'])} & {role} & {int(r['params']):,} & {int(r['passes'])} & "
            f"{fnum(r['ms_mean'],3)} & {fnum(r['ms_median'],3)} & {fnum(r['ms_p95'],3)} \\\\"
        )
    t9 = wrap_table(
        "tab:s3_efficiency",
        "Single-thread CPU batch-1 forward inference latency and total parameter counts (100 timed repeats per configuration, from \\texttt{exp01}).",
        "llrrrrr",
        [r"Architecture & Evaluation configuration & Total params & Forward passes & Mean (ms) & Median (ms) & P95 (ms) \\"],
        rows,
        footnote=(
            "Timing measures neural forward inference and ensemble averaging only. In a separate single-thread CPU benchmark across $100$ Oxford cycles, upstream curve reconstruction plus $100$-point interpolation and $11$-point SG differentiation require $1.485\\;\\mathrm{ms/cycle}$ (PAVA) and $0.675\\;\\mathrm{ms/cycle}$ (SG-21) at $1\\;\\mathrm{Hz}$ ($\\sim 2{,}977$ pts), and $0.987\\;\\mathrm{ms/cycle}$ (PAVA) and $0.514\\;\\mathrm{ms/cycle}$ (SG-21) at $15\\times$ decimation ($\\sim 199$ pts), while window-local PAVA buffers $\\sim 200$--$2{,}500$ $(V, Q)$ float32 pairs ($\\sim 1.6$--$20\\;\\mathrm{KB}$ RAM)."
        ),
    )
    (SI_DIR / "s3_efficiency.tex").write_text(t9, encoding="utf-8")


def build_s4() -> None:
    # Table S10: All 5 frozen reconstruction methods across 2, 5, 10 mV
    m = pd.read_csv(EV / "measurement.csv")
    rec = m[(m["block"] == "reconstruction") & (m["cohort"] == "paired")]
    m_order = ["sort", "median", "sg", "iso", "sg_iso"]
    m_lbl = {"sort": "Sorting", "median": "5-pt Median", "sg": "21-pt SG", "iso": "Isotonic (PAVA)", "sg_iso": "SG + PAVA"}

    rows = []
    for ds, stride, reg_lbl in [
        ("oxford", 1, "Oxford native (8 cells, 200 ep)"),
        ("oxford", 15, "Oxford 15$\\times$ decimated (8 cells, 200 ep)"),
        ("calce", 1, "CALCE native (4 cells, 250 ep)"),
    ]:
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\textbf{{{reg_lbl}}}}} \\\\")
        rows.append(r"\addlinespace[2pt]")
        sub_r = rec[(rec["dataset"] == ds) & (rec["stride"] == stride)]
        for c_key, c_lbl in [("noise_2mV", "2 mV"), ("noise_5mV", "5 mV"), ("noise_10mV", "10 mV")]:
            sub_c = sub_r[sub_r["condition"] == c_key].set_index("method")
            avail = [k for k in m_order if k in sub_c.index]
            for i_m, mk in enumerate(avail):
                r = sub_c.loc[mk]
                rows.append(
                    f"{c_lbl if i_m == 0 else ''} & {m_lbl[mk]} & {fnum(r['ic_mae'],3)} & {fnum(r['reversal_pct'],2)} & "
                    f"{fpm(r['rmse_pp'], r['rmse_pp_sd'], 3)} & {fnum(r['picp_pct'],2)} & "
                    f"{fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} & {fnum(r['source_yield_pct'],2)} \\\\"
                )
            rows.append(r"\addlinespace[2pt]")
        if not (ds == "calce" and stride == 1):
            rows.append(r"\midrule")

    t10 = wrap_table(
        "tab:s4_recon_all",
        "Complete frozen-estimator comparison across all five evaluated full-trace reconstruction methods (paired common records per cell, draw, and noise level; 2, 5, and 10 mV Gaussian voltage noise; 5 paired draws, 3 seeds).",
        "llrr crrrr",
        [r"Noise & Method & IC MAE & Reversal (\%) & RMSE (pp) & PICP (\%) & MPIW (pp) & Winkler (pp) & Yield (\%) \\"],
        rows,
        footnote=(
            "IC MAE is in $\\mathrm{Ah\\;V^{-1}}$ relative to the unperturbed native sorted reference. Reversal (\\%) denotes the mean percentage of adjacent voltage-grid steps with $\\Delta Q < 0$ (distinct from raw acquisition-order voltage inversions and post-differentiation negative $\\mathrm{d}Q/\\mathrm{d}V$ ringing). "
            "Yield (\\%) reports independent extraction success rate on pre-qualified records."
        ),
        tabcolsep="3.5pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s4_recon_all.tex").write_text(t10, encoding="utf-8")

    # Table S11: Fixed-record sensitivity
    fix = m[m["block"] == "fixed"]
    rows = []
    for ds, stride, reg_lbl in [
        ("oxford", 1, "Oxford native ($N=516$)"),
        ("oxford", 15, "Oxford 15$\\times$ ($N=516$)"),
        ("calce", 1, "CALCE native ($N=2{,}052$)"),
    ]:
        sub = fix[(fix["dataset"] == ds) & (fix["stride"] == stride)]
        for i_c, (ck, clbl) in enumerate([("clean", "0 mV"), ("noise_5mV", "5 mV"), ("noise_10mV", "10 mV")]):
            sc = sub[sub["condition"] == ck].set_index("method")
            r_s, r_g, r_i = sc.loc["sort"], sc.loc["sg"], sc.loc["iso"]
            diff = float(r_i["rmse_pp"]) - float(r_g["rmse_pp"])
            rows.append(
                f"{reg_lbl if i_c == 0 else ''} & {clbl} & "
                f"{fnum(r_s['rmse_pp'],3)} / {fnum(r_g['rmse_pp'],3)} / {fnum(r_i['rmse_pp'],3)} & "
                f"{diff:+.3f} & "
                f"{fnum(r_s['picp_pct'],2)} / {fnum(r_g['picp_pct'],2)} / {fnum(r_i['picp_pct'],2)} & "
                f"{fnum(r_s['winkler_pp'],2)} / {fnum(r_g['winkler_pp'],2)} / {fnum(r_i['winkler_pp'],2)} \\\\"
            )
        if ds != "calce":
            rows.append(r"\midrule")

    t11 = wrap_table(
        "tab:s4_fixed_support",
        "Fixed-record sensitivity audit retaining only records valid simultaneously across all noise doses ($0$--$10$ mV), all 5 draws, and all candidate reconstruction methods (without retraining).",
        "llcrcc",
        [r"Sampling regime & Noise & RMSE: Sort / SG / PAVA (pp) & PAVA $-$ SG & PICP: Sort / SG / PAVA (\%) & Winkler: Sort / SG / PAVA (pp) \\"],
        rows,
        footnote=(
            "Excluding boundary records that fail under any method or dose ($1$ Oxford record; $349$ CALCE records) confirms that the ranking reversal is independent of varying valid-sample denominators."
        ),
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s4_fixed_support.tex").write_text(t11, encoding="utf-8")

    # Table S12: Per-cell paired contrasts + cell interaction J_c + CALCE operational coverage C_op
    pc = pd.read_csv(EV / "paired_cells.csv")
    jc = pd.read_csv(RA / "cell_interaction_Jc.csv").set_index("condition")
    cop = pd.read_csv(RA / "calce_operational_coverage.csv")
    rows = []
    for ds, stride, reg_lbl in [
        ("oxford", 1, "Oxford native"),
        ("oxford", 15, "Oxford 15$\\times$"),
        ("calce", 1, "CALCE native"),
    ]:
        sub5a = pc[(pc["scope"] == "all_methods") & (pc["dataset"] == ds) & (pc["stride"] == stride) & (pc["condition"] == "noise_5mV")].set_index("cell")
        sub10a = pc[(pc["scope"] == "all_methods") & (pc["dataset"] == ds) & (pc["stride"] == stride) & (pc["condition"] == "noise_10mV")].set_index("cell")
        sub5t = pc[(pc["scope"] == "two_methods") & (pc["dataset"] == ds) & (pc["stride"] == stride) & (pc["condition"] == "noise_5mV")].set_index("cell")
        for i_c, cell in enumerate(sorted(sub5a.index)):
            r5, r10, r5t = sub5a.loc[cell], sub10a.loc[cell], sub5t.loc[cell]
            rows.append(
                f"{reg_lbl if i_c == 0 else ''} & \\texttt{{{esc(cell)}}} & "
                f"{fnum(r5['rmse_pp_iso'],3)} & {fnum(r5['rmse_pp_sg'],3)} & {float(r5['rmse_pp_iso_minus_sg']):+.3f} & "
                f"{float(r5['winkler_pp_iso_minus_sg']):+.2f} & "
                f"{float(r10['rmse_pp_iso_minus_sg']):+.3f} & {float(r10['winkler_pp_iso_minus_sg']):+.2f} & "
                f"{float(r5t['rmse_pp_iso_minus_sg']):+.3f} \\\\"
            )
        if ds != "calce":
            rows.append(r"\midrule")

    j5, j10 = jc.loc["noise_5mV"], jc.loc["noise_10mV"]
    c0_iso = float(cop[(cop["condition"] == "clean") & (cop["method"] == "iso")]["c_op_pct"].iloc[0])
    c0_sg = float(cop[(cop["condition"] == "clean") & (cop["method"] == "sg")]["c_op_pct"].iloc[0])
    c5_iso = float(cop[(cop["condition"] == "noise_5mV") & (cop["method"] == "iso")]["c_op_pct"].iloc[0])
    c5_sg = float(cop[(cop["condition"] == "noise_5mV") & (cop["method"] == "sg")]["c_op_pct"].iloc[0])
    c10_iso = float(cop[(cop["condition"] == "noise_10mV") & (cop["method"] == "iso")]["c_op_pct"].iloc[0])
    c10_sg = float(cop[(cop["condition"] == "noise_10mV") & (cop["method"] == "sg")]["c_op_pct"].iloc[0])
    t12 = wrap_table(
        "tab:s4_per_cell",
        "Complete per-cell paired contrasts between PAVA and 21-point cubic SG smoothing at 5 and 10 mV Gaussian voltage noise (negative favors PAVA; positive favors SG).",
        "llrrrrrrr",
        [
            r" & & \multicolumn{4}{c}{5 mV (all-method common)} & \multicolumn{2}{c}{10 mV (all-method)} & \multicolumn{1}{c}{5 mV (2-method)} \\",
            r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}",
            r"Regime & Cell & PAVA & SG & $\Delta$RMSE & $\Delta$Winkler & $\Delta$RMSE & $\Delta$Winkler & $\Delta$RMSE \\",
        ],
        rows,
        footnote=(
            f"Oxford cell-level decimation interaction $J_c = D_{{c,15\\times}} - D_{{c,1\\times}}$ (where $D_c = \\mathrm{{RMSE}}_{{c,\\mathrm{{PAVA}}}} - \\mathrm{{RMSE}}_{{c,\\mathrm{{SG}}}}$): "
            f"at $5\\;\\mathrm{{mV}}$, mean $+{j5['Jc_mean']:.3f}$ pp (median $+{j5['Jc_med']:.3f}$, range $[+{j5['Jc_min']:.3f}, +{j5['Jc_max']:.3f}]$, cell-bootstrap $95\\%$ CI $[+{j5['Jc_boot_lo']:.3f}, +{j5['Jc_boot_hi']:.3f}]$); "
            f"at $10\\;\\mathrm{{mV}}$, mean $+{j10['Jc_mean']:.3f}$ pp (median $+{j10['Jc_med']:.3f}$, range $[+{j10['Jc_min']:.3f}, +{j10['Jc_max']:.3f}]$, $95\\%$ CI $[+{j10['Jc_boot_lo']:.3f}, +{j10['Jc_boot_hi']:.3f}]$). "
            f"On unperturbed CALCE ($N=2{{,}}401$), all $93/93$ SG rejections fail $v_{{\\min}} > 3.70\\;\\mathrm{{V}}$ via cubic endpoint lift. Computing operational coverage $C_{{\\mathrm{{op}}}} = Y \\times \\mathrm{{PICP}}_{{\\mathrm{{own}}}}/100$ per cell--seed--draw before averaging yields {c0_iso:.2f}\\% (PAVA) vs.\\ {c0_sg:.2f}\\% (SG) unperturbed, {c5_iso:.2f}\\% vs.\\ {c5_sg:.2f}\\% at $5\\;\\mathrm{{mV}}$, and {c10_iso:.2f}\\% vs.\\ {c10_sg:.2f}\\% at $10\\;\\mathrm{{mV}}$."
        ),
        tabcolsep="3.8pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s4_per_cell.tex").write_text(t12, encoding="utf-8")

    # Table S13 (NEW E3a/b + E6 + E7): Physical-span SG, Multi-stride, Anti-aliasing, AR(1) across LightTCN, Ridge, GPR
    e3a_rg = pd.read_csv(RA / "e3a_ridge_gpr_sg_span_oxford.csv")
    e3b_rg = pd.read_csv(RA / "e3b_ridge_gpr_multistride_antialias_ar1.csv")
    lt_path = RA / "lighttcn_e3_e7_summary.csv"
    lt_df = pd.read_csv(lt_path) if lt_path.exists() else None

    def get_lt(task: str, cond: str, meth: str) -> str:
        if lt_df is None:
            return "--"
        sub = lt_df[(lt_df["task"] == task) & (lt_df["condition"] == cond) & (lt_df["method"] == meth)]
        if sub.empty:
            return "--"
        r = sub.iloc[0]
        return fpm(r["rmse_pp"], r["rmse_pp_sd"], 3)

    rows = [r"\multicolumn{7}{l}{\textbf{Panel A: Oxford native ($1\;\mathrm{Hz}$) physical-span Savitzky--Golay sweep vs.\ PAVA (5 mV and 10 mV)}} \\"]
    rows.append(r"\addlinespace[2pt]")
    span_labels = [
        ("sort", "Voltage sorting", "0 s"),
        ("sg_21", "21-pt SG (fixed)", "20 s"),
        ("sg_51", "51-pt SG", "50 s"),
        ("sg_101", "101-pt SG", "100 s"),
        ("sg_151", "151-pt SG", "150 s"),
        ("sg_201", "201-pt SG", "200 s"),
        ("sg_301", "301-pt SG (matched)", "300 s"),
        ("iso", "Isotonic (PAVA)", "adaptive"),
    ]
    for ck, clbl in [("noise_5mV", "5 mV"), ("noise_10mV", "10 mV")]:
        sub = e3a_rg[e3a_rg["condition"] == ck].set_index("method")
        for i_m, (mk, mlbl, span_s) in enumerate(span_labels):
            r = sub.loc[mk]
            rows.append(
                f"{clbl if i_m == 0 else ''} & {mlbl} & {span_s} & {r['ic_mae']:.3f} & "
                f"{get_lt('e3a_span', ck, mk)} & {r['ridge_rmse_pp']:.3f} & {r['gpr_rmse_pp']:.3f} \\\\"
            )
        rows.append(r"\addlinespace[2pt]")

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\textbf{Panel B: Multi-stride decimation ($s=1$--$20$), anti-aliased $15\times$ block averaging, and AR(1) correlated noise (Oxford, 5 mV)}} \\")
    rows.append(r"\addlinespace[2pt]")
    b_specs = [
        ("stride_1", "e3a_span", "Stride $1\\times$ (1 Hz)", [("iso", "PAVA", "iso"), ("sg_21", "SG-21", "sg_21"), ("sg_matched", "SG-301 (300 s)", "sg_301")]),
        ("stride_3", "stride_3", "Stride $3\\times$", [("iso", "PAVA", "iso"), ("sg_21", "SG-21", "sg_21"), ("sg_matched", "SG-101 (300 s)", "sg_matched")]),
        ("stride_5", "stride_5", "Stride $5\\times$", [("iso", "PAVA", "iso"), ("sg_21", "SG-21", "sg_21"), ("sg_matched", "SG-61 (300 s)", "sg_matched")]),
        ("stride_10", "stride_10", "Stride $10\\times$", [("iso", "PAVA", "iso"), ("sg_21", "SG-21", "sg_21"), ("sg_matched", "SG-31 (300 s)", "sg_matched")]),
        ("stride_15_p0", "stride_15", "Stride $15\\times$ (phase 0)", [("iso", "PAVA", "iso"), ("sg_21", "SG-21 (300 s)", "sg_21")]),
        ("stride_20", "stride_20", "Stride $20\\times$", [("iso", "PAVA", "iso"), ("sg_21", "SG-21", "sg_21")]),
        ("avg_15_antialias", "avg_15_antialias", "Anti-aliased $15\\times$ avg.", [("iso", "PAVA", "iso"), ("sg_21", "SG-21", "sg_21")]),
        ("ar1_rho0.5_s1", "ar1_rho0.5_s1", "AR(1) $\\rho=0.5$ ($1\\times$)", [("iso", "PAVA", "iso"), ("sg_21", "SG-21", "sg_21"), ("sg_matched", "SG-301", "sg_matched")]),
        ("ar1_rho0.9_s1", "ar1_rho0.9_s1", "AR(1) $\\rho=0.9$ ($1\\times$)", [("iso", "PAVA", "iso"), ("sg_21", "SG-21", "sg_21"), ("sg_matched", "SG-301", "sg_matched")]),
    ]
    for cfg_rg, task_lt, clbl, mlist in b_specs:
        sub = e3b_rg[(e3b_rg["condition"] == "noise_5mV") & (e3b_rg["config"] == cfg_rg)].set_index("method")
        for i_m, (mk_rg, mlbl, mk_lt) in enumerate(mlist):
            r = sub.loc[mk_rg]
            sw = f"{int(r['sg_win'])} pts" if r["sg_win"] > 0 else "adaptive"
            rows.append(
                f"{clbl if i_m == 0 else ''} & {mlbl} & {sw} & {r['ic_mae']:.3f} & "
                f"{get_lt(task_lt, 'noise_5mV', mk_lt)} & {r['ridge_rmse_pp']:.3f} & {r['gpr_rmse_pp']:.3f} \\\\"
            )
        if cfg_rg != "ar1_rho0.9_s1":
            rows.append(r"\addlinespace[2pt]")

    # Phase sensitivity summary note for stride 15 p0/p5/p10
    p0 = e3b_rg[(e3b_rg["condition"] == "noise_5mV") & (e3b_rg["config"] == "stride_15_p0")].set_index("method")
    p5 = e3b_rg[(e3b_rg["condition"] == "noise_5mV") & (e3b_rg["config"] == "stride_15_p5")].set_index("method")
    p10 = e3b_rg[(e3b_rg["condition"] == "noise_5mV") & (e3b_rg["config"] == "stride_15_p10")].set_index("method")
    t13 = wrap_table(
        "tab:s4_e3_mechanism",
        "Sampling controls for the analysis of the sampling-density crossover across frozen LightTCN (three seeds, 200 epochs), Ridge, and GPR on Oxford ($8$ cells, $5$ paired draws): physical-span SG matching (Panel A) and multi-stride, anti-aliased block averaging, and AR(1) temporally correlated noise (Panel B).",
        "lllr crr",
        [r"Regime / Dose & Reconstruction & Span / Window & IC MAE ($\mathrm{Ah\;V^{-1}}$) & LightTCN RMSE & Ridge RMSE & GPR RMSE \\"],
        rows,
        footnote=(
            'RMSE in SOH pp. The 300 s SG series uses 301, 101, 61, 31 and 21 samples at strides 1, 3, 5, 10 and 15. At stride 20, SG-21 spans 400 s and has no matched point. A common duration approximates the smoothing scale. '
            'At stride 15, phases 0, 5 and 10 give IC MAE of 0.259, 0.257 and 0.258 for PAVA and 0.135, 0.135 and 0.136 for SG-21, in $\\mathrm{Ah\\,V^{-1}}$ at the displayed precision.'
        ),
        tabcolsep="3.2pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s4_e3_mechanism.tex").write_text(t13, encoding="utf-8")

    # Table S14 (NEW): Equal-time 600 s SG, 2x2 noise-variance-matched 15x downsampling, tie-handling + IC integral errors, and synthetic ground-truth benchmark
    ox_p = pd.read_csv(RA / "oxford_p1_p2_lighttcn_summary.csv")
    sig_tie = pd.read_csv(RA / "ic_integral_and_tie_ablation_signal.csv")
    syn = pd.read_csv(RA / "synthetic_ground_truth_paired_audit.csv")
    cp_s14 = pd.read_csv(RA / "calce_p1_p2_lighttcn_summary.csv")

    rows = [r"\multicolumn{7}{l}{\textbf{Panel A: Oxford $15\times$ downsampling $2 \times 2$ noise-variance decomposition and $600\;\mathrm{s}$ SG ($1\;\mathrm{Hz}$) --- outer-LOCO LightTCN RMSE (pp)}} \\"]
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Protocol & Effective $\sigma_{\mathrm{eff}}$ (5 / 10 mV) & \multicolumn{2}{c}{PAVA (5 mV / 10 mV)} & \multicolumn{2}{c}{SG-21 or Span-SG (5 / 10 mV)} & Interpretation \\")
    rows.append(r"\addlinespace[1.5pt]")

    def _ox(task, cond, meth):
        r = ox_p[(ox_p["task"] == task) & (ox_p["condition"] == cond) & (ox_p["method"] == meth)].iloc[0]
        return f"{r['rmse_pp']:.3f}"

    rows.append(f"$15\\times$ instantaneous decimation & $5.00$ / $10.00$ mV & \\multicolumn{{2}}{{c}}{{{_ox('ds15_inst_full','noise_5mV','pava_mean')} / {_ox('ds15_inst_full','noise_10mV','pava_mean')}}} & \\multicolumn{{2}}{{c}}{{{_ox('ds15_inst_full','noise_5mV','sg_21')} / {_ox('ds15_inst_full','noise_10mV','sg_21')}}} & Full noise, sparse \\\\")
    rows.append(f"$15\\times$ block-avg (variance-matched) & $5.00$ / $10.00$ mV & \\multicolumn{{2}}{{c}}{{{_ox('ds15_block15_varmatch','noise_5mV','pava_mean')} / {_ox('ds15_block15_varmatch','noise_10mV','pava_mean')}}} & \\multicolumn{{2}}{{c}}{{{_ox('ds15_block15_varmatch','noise_5mV','sg_21')} / {_ox('ds15_block15_varmatch','noise_10mV','sg_21')}}} & Matches inst. decimation \\\\")
    rows.append(f"$15\\times$ block-avg (natural noisy) & $1.29$ / $2.58$ mV & \\multicolumn{{2}}{{c}}{{{_ox('ds15_block15_nat','noise_5mV','pava_mean')} / {_ox('ds15_block15_nat','noise_10mV','pava_mean')}}} & \\multicolumn{{2}}{{c}}{{{_ox('ds15_block15_nat','noise_5mV','sg_21')} / {_ox('ds15_block15_nat','noise_10mV','sg_21')}}} & $\\sqrt{{15}}$ variance drop \\\\")
    rows.append(f"$15\\times$ instantaneous ($\\sigma_V/\\sqrt{{15}}$) & $1.29$ / $2.58$ mV & \\multicolumn{{2}}{{c}}{{{_ox('ds15_inst_varmatch','noise_5mV','pava_mean')} / {_ox('ds15_inst_varmatch','noise_10mV','pava_mean')}}} & \\multicolumn{{2}}{{c}}{{{_ox('ds15_inst_varmatch','noise_5mV','sg_21')} / {_ox('ds15_inst_varmatch','noise_10mV','sg_21')}}} & Matches natural block-avg \\\\")
    rows.append(f"$1\\;\\mathrm{{Hz}}$ equal-time SG ($300\\;\\mathrm{{s}}$ vs.\\ $600\\;\\mathrm{{s}}$) & $5.00$ / $10.00$ mV & \\multicolumn{{2}}{{c}}{{{_ox('equal_time_sg_1hz','noise_5mV','pava_mean')} / {_ox('equal_time_sg_1hz','noise_10mV','pava_mean')} (PAVA)}} & \\multicolumn{{2}}{{c}}{{{_ox('equal_time_sg_1hz','noise_5mV','sg_301')}/{_ox('equal_time_sg_1hz','noise_10mV','sg_301')} vs.\\ {_ox('equal_time_sg_1hz','noise_5mV','sg_601')}/{_ox('equal_time_sg_1hz','noise_10mV','sg_601')}}} & SG-601 beats SG-301 \\\\")

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\textbf{Panel B: Duplicate-voltage tie-handling ablation (stable mergesort) and IC integral errors ($\left|\int_{3.7}^{4.0}\mathrm{IC}\,\mathrm{d}V - \Delta Q\right|$, mAh)}} \\")
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Dataset / Regime & Condition & Method & IC MAE ($\mathrm{Ah\;V^{-1}}$) & Rev. (\%) & Int. err (mAh) & Neg. IC / RMSE (PICP) \\")
    rows.append(r"\addlinespace[1.5pt]")
    for ds_k, st_k, reg_l, cond_k, cond_l in [
        ("oxford", 1, "Oxford $1\\times$", "noise_5mV", "5 mV"),
        ("oxford", 1, "Oxford $1\\times$", "adc_5mV", "ADC 5 mV"),
        ("oxford", 15, "Oxford $15\\times$", "adc_5mV", "ADC 5 mV"),
        ("calce", 1, "CALCE $1\\times$", "noise_5mV", "5 mV"),
        ("calce", 1, "CALCE $1\\times$", "adc_5mV", "ADC 5 mV"),
    ]:
        for i_m, (mk, ml) in enumerate([("sort_first", "Sort (first)"), ("sort_mean", "Sort (mean)"), ("pava_mean", "PAVA (mean)")]):
            sr = sig_tie[(sig_tie["dataset"] == ds_k) & (sig_tie["stride"] == st_k) & (sig_tie["condition"] == cond_k) & (sig_tie["method"] == mk)].iloc[0]
            if ds_k == "oxford":
                rm = _ox(f"tie_s{st_k}", cond_k, mk)
                tail = f"{sr['neg_ic_pct']:.2f}\\% / {rm} (--)"
            else:
                cr_row = cp_s14[(cp_s14["cohort"] == "Jump-QC") & (cp_s14["stage"] == "all") & (cp_s14["condition"] == cond_k) & (cp_s14["method"] == mk)].iloc[0]
                tail = f"{sr['neg_ic_pct']:.2f}\\% / {cr_row['rmse_pp']:.3f} ({cr_row['picp_pct']:.2f}\\%)"
            rows.append(
                f"{reg_l if i_m == 0 else ''} & {cond_l if i_m == 0 else ''} & {ml} & "
                f"{sr['ic_mae_AhV']:.4f} & {sr['reversal_pct']:.2f} & {sr['ic_int_abs_err_mAh']:.3f} & {tail} \\\\"
            )
        if not (ds_k == "calce" and cond_k == "adc_5mV"):
            rows.append(r"\addlinespace[1.5pt]")

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\textbf{Panel C: Paired-draw analytical curve validation (two-peak $\mathrm{IC}_{\mathrm{true}}(V)$, $50$ paired draws at $5\;\mathrm{mV}$ and ADC $5\;\mathrm{mV}$)}} \\")
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Synthetic regime & Condition ($\sigma_{\mathrm{eff}}$) & $P_{\mathrm{inv}}$ theo./emp. (\%) & Sort (first/mean) & PAVA & SG-21 & SG-300s / SG-600s \\")
    rows.append(r"\addlinespace[1.5pt]")
    for reg_k, reg_l, cond_k, c_l in [
        ("1Hz_native", "$1\\;\\mathrm{Hz}$ native", "noise_5mV", "5 mV (5.00)"),
        ("15x_inst", "$15\\times$ inst.", "noise_5mV", "5 mV (5.00)"),
        ("15x_block_varmatch", "$15\\times$ block (var-match)", "noise_5mV", "5 mV (5.00)"),
        ("15x_block_nat", "$15\\times$ block (natural)", "noise_5mV", "5 mV (1.29)"),
        ("30s_native", "$30\\;\\mathrm{s}$ native", "noise_5mV", "5 mV (5.00)"),
        ("1Hz_native", "$1\\;\\mathrm{Hz}$ native", "adc_5mV", "ADC 5 mV"),
        ("30s_native", "$30\\;\\mathrm{s}$ native", "adc_5mV", "ADC 5 mV"),
    ]:
        sr = syn[(syn["regime"] == reg_k) & (syn["cond"] == cond_k)].iloc[0]
        p_str = f"{sr['p_theo']:.2f} / {sr['p_emp']:.2f}" if pd.notna(sr["p_theo"]) else "--"
        rows.append(
            f"{reg_l} & {c_l} & {p_str} & {sr['sort_first']:.3f} / {sr['sort_mean']:.3f} & "
            f"{sr['pava']:.3f} & {sr['sg_21']:.3f} & "
            f"{sr['sg_300']:.3f} / {sr['sg_600']:.3f} \\\\"
        )

    t14_new = wrap_table(
        "tab:s4_variance_and_ties",
        "Noise-variance-matched downsampling decomposition and $600\\;\\mathrm{s}$ SG control (Panel~A), stable-sort duplicate-voltage tie-handling ablation and IC integral errors (Panel~B), and paired-draw analytical curve validation (Panel~C; IC MAE vs.\\ exact $\\mathrm{IC}_{\\mathrm{true}}(V)$ in $\\mathrm{Ah\\;V^{-1}}$).",
        "ll lrrrr",
        [r"Experiment / Regime & Specification & \multicolumn{5}{c}{Metrics (see panel headers)} \\"],
        rows,
        footnote=(
            "Panel~A uses a single outer-LOCO LightTCN control (seeds $s+100j$); compare treatments within this panel. "
            "Panel~B uses stable \\texttt{mergesort} for \\texttt{Sort (first)} and reports CALCE nested-LOCO PICP in parentheses (Oxford outer-LOCO omits conformal intervals). Under $5\\;\\mathrm{mV}$ ADC quantization on Oxford, deterministic first-point selection shifts $Q(V)$ by half a quantization step, partially offsetting clean negative baseline bias ($-0.194 \\to -0.137\\;\\mathrm{pp}$, RMSE $0.361$ vs.\\ $0.390\\;\\mathrm{pp}$) despite $2.7\\times$ larger IC MAE ($0.0326$ vs.\\ $0.0120\\;\\mathrm{Ah\\;V^{-1}}$); by contrast, formal sweeps in Table~S21 use NumPy's default unstable \\texttt{quicksort}, which randomly mixes charge values within quantized voltage tiers and degrades sorting RMSE to $0.534$ (Oxford) and $0.777\\;\\mathrm{pp}$ (CALCE). "
            "Panel~C evaluates $50$ paired Gaussian draws per regime on the analytical two-peak curve $\\mathrm{IC}_{\\mathrm{true}}(V) = 0.35 + 3.20/[1+((V-3.81)/0.032)^2] + 1.65/[1+((V-3.93)/0.040)^2]\\;\\mathrm{Ah\\;V^{-1}}$ over $[3.55, 4.15]\\;\\mathrm{V}$ ($I_{\\mathrm{CC}}=0.74\\;\\mathrm{A}$), yielding exact agreement between mathematically identical estimators (\\texttt{Sort first} vs.\\ \\texttt{mean} under continuous noise; \\texttt{SG-21} vs.\\ \\texttt{SG-300s} at $15\\times$)."
        ),
        tabcolsep="3.0pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s4_variance_and_ties.tex").write_text(t14_new, encoding="utf-8")

    # Table S15 (UPGRADED): CALCE three-cohort + SOH<80% subgroup + SG-11 (300 s) vs SG-21 (600 s) on nested-LOCO LightTCN+CQR-r (Panel A) & Ridge/GPR (Panel B)
    cp = pd.read_csv(RA / "calce_p1_p2_lighttcn_summary.csv")
    e2 = pd.read_csv(RA / "e2_e6_calce_three_cohorts_ridge_gpr.csv")

    rows = [r"\multicolumn{10}{l}{\textbf{Panel A. Frozen nested-LOCO LightTCN with CQR-r on method-specific successful records}} \\"]
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Cohort (Stage, $N$) & Noise & Method & Yield (\%) & RMSE (pp) & Bias (pp) & PICP (\%) & Min (\%) & Winkler & $C_{\mathrm{op}}$ (\%) \\")
    rows.append(r"\addlinespace[1.5pt]")
    for coh_l, stg_k, stg_l in [
        ("Eligible", "all", "Eligible (All, 2,474)"),
        ("Protocol-QC", "all", "Protocol-QC (All, 2,403)"),
        ("Jump-QC", "all", "Jump-QC (All, 2,401)"),
        ("Eligible", "lt80", "Eligible ($<80\\%$, 153)"),
        ("Protocol-QC", "lt80", "Protocol-QC ($<80\\%$, 121)"),
        ("Jump-QC", "lt80", "Jump-QC ($<80\\%$, 120)"),
    ]:
        first_coh = True
        for cond_k, cond_l in [("clean", "0 mV"), ("noise_5mV", "5 mV"), ("noise_10mV", "10 mV")]:
            mlist = [("pava_mean", "PAVA"), ("sg_21", "SG-21 (600 s)")] if cond_k == "clean" else [("sort_first", "Sort"), ("pava_mean", "PAVA"), ("sg_11", "SG-11 (300 s)"), ("sg_21", "SG-21 (600 s)")]
            for i_m, (mk, ml) in enumerate(mlist):
                r = cp[(cp["cohort"] == coh_l) & (cp["stage"] == stg_k) & (cp["condition"] == cond_k) & (cp["method"] == mk)].iloc[0]
                rows.append(
                    f"{stg_l if first_coh else ''} & {cond_l if i_m == 0 else ''} & {ml} & "
                    f"{r['yield_pct']:.2f} & {r['rmse_pp']:.3f} & {r['bias_pp']:+.3f} & "
                    f"{r['picp_pct']:.2f} & {r['min_cell_picp_pct']:.2f} & {r['winkler_pp']:.2f} & {r['c_op_pct']:.2f} \\\\"
                )
                first_coh = False
        if not (coh_l == "Jump-QC" and stg_k == "lt80"):
            rows.append(r"\midrule")

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{10}{l}{\textbf{Panel B. Ridge and GPR outer-LOCO RMSE in pp on common successful records}} \\")
    rows.append(r"\addlinespace[1.0pt]")
    rows.append(r"CALCE Cohort & Noise & \multicolumn{2}{c}{Ridge: Sort / PAVA} & \multicolumn{2}{c}{Ridge: SG-21} & \multicolumn{2}{c}{GPR: Sort / PAVA} & \multicolumn{2}{c}{GPR: SG-21} \\")
    rows.append(r"\addlinespace[1.0pt]")
    for ck, clbl in [("eligible", "Eligible ($N=2{,}474$)"), ("proto_qc", "Protocol-QC ($N=2{,}403$)"), ("jump_qc", "Jump-QC ($N=2{,}401$)")]:
        sub = e2[e2["cohort"] == ck]
        for i_d, (dk, dlbl) in enumerate([("noise_5mV", "5 mV"), ("noise_10mV", "10 mV")]):
            sd = sub[sub["condition"] == dk].set_index("method")
            rows.append(
                f"{clbl if i_d == 0 else ''} & {dlbl} & "
                f"\\multicolumn{{2}}{{c}}{{{sd.loc['sort','ridge_rmse_pp']:.3f} / {sd.loc['iso','ridge_rmse_pp']:.3f}}} & "
                f"\\multicolumn{{2}}{{c}}{{{sd.loc['sg_21','ridge_rmse_pp']:.3f}}} & "
                f"\\multicolumn{{2}}{{c}}{{{sd.loc['sort','gpr_rmse_pp']:.3f} / {sd.loc['iso','gpr_rmse_pp']:.3f}}} & "
                f"\\multicolumn{{2}}{{c}}{{{sd.loc['sg_21','gpr_rmse_pp']:.3f}}} \\\\"
            )

    t14 = wrap_table(
        "tab:s4_calce_cohorts",
        "CALCE three-cohort screening sensitivity, late-life ($\\mathrm{SOH} < 80\\%$) subgroup audit, and physical-span $300\\;\\mathrm{s}$ (\\texttt{SG-11}) versus $600\\;\\mathrm{s}$ (\\texttt{SG-21}) comparison under nested-LOCO LightTCN+CQR-r ($3$ seeds, $250$ epochs; Panel~A) and Ridge/GPR cross-estimator comparison (Panel~B).",
        "lllrrrrrrr",
        [r"Cohort / Stage & Noise & Method & \multicolumn{7}{c}{Performance metrics (see panel headers)} \\"],
        rows,
        footnote=(
            'Panel~A reports RMSE and PICP on method-specific successful records. Min PICP takes the minimum across cells after averaging draws and seeds within each cell. Yield and $C_{\\mathrm{op}}$ use all attempts within the specified cohort and stage. '
            'Protocol-QC uses the terminal current observed after charging. Of 121 prequalified records below 80\\% SOH, wide SG retains a smaller fraction on average than SG-11 or PAVA. '
            'Panel~B uses common successful records for paired RMSE. Its comparisons have a different denominator from panel~A.'
        ),
        tabcolsep="2.6pt",
        font_cmd=r"\scriptsize\renewcommand{\arraystretch}{0.82}",
    )
    t14 = t14.replace(r"\resizebox{\textwidth}", r"\resizebox{0.83\textwidth}")
    (SI_DIR / "s4_calce_cohorts.tex").write_text(t14, encoding="utf-8")


def build_s5() -> None:
    tr = pd.read_csv(EV / "training.csv")
    cr = pd.read_csv(EV / "cell_results.csv")
    worst_cell = {}
    for rid, grp in cr.groupby("id"):
        if grp["picp_pct"].notna().any():
            idx = grp["picp_pct"].idxmin()
            worst_cell[rid] = str(grp.loc[idx, "cell"])

    cal_lbl = {
        "QR": "Uncalibrated QR",
        "standard": "Standard CQR (add.)",
        "normalized": "Clean CQR-r",
        "mixed": "Mixed CQR-r",
        "quality": "Quality-grouped",
        "balanced": "Balanced-grouped",
    }
    cond_lbl = {
        "clean": "0 mV",
        "noise_5mV": "5 mV",
        "noise_10mV": "10 mV",
        "bias_-5mV": "$-5$ mV bias",
        "bias_+5mV": "$+5$ mV bias",
    }

    # Table S15: Oxford complete 2x4 + 6-calibration matrix with worst-cell IDs
    ox = tr[(tr["dataset"] == "oxford") & (tr["cohort"] == "eligible")]
    rows = []
    for ck in ["clean", "noise_5mV", "noise_10mV", "bias_-5mV", "bias_+5mV"]:
        for i_c, calk in enumerate(["QR", "normalized", "mixed", "quality"]):
            r = ox[(ox["variant"] == "retrained") & (ox["condition"] == ck) & (ox["calibration"] == calk)].iloc[0]
            wc = worst_cell.get(r["id"], "--")
            rows.append(
                f"{cond_lbl[ck] if i_c == 0 else ''} & {'Clean-retrained' if i_c == 0 else ''} & {cal_lbl[calk]} & "
                f"{fnum(r['rmse_pp'],3) if i_c == 0 else ''} & {fpm(r['picp_pct'], r['picp_pct_sd'], 2)} & "
                f"{fnum(r['min_cell_picp_pct'],2)} (\\texttt{{{esc(wc)}}}) & {fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
            )
        rows.append(r"\addlinespace[2pt]")
        for i_cal, calk in enumerate(["QR", "standard", "normalized", "mixed", "quality", "balanced"]):
            r = ox[(ox["variant"] == "augmented") & (ox["condition"] == ck) & (ox["calibration"] == calk)].iloc[0]
            wc = worst_cell.get(r["id"], "--")
            rows.append(
                f" & {'Noise-augmented' if i_cal == 0 else ''} & {cal_lbl[calk]} & {fnum(r['rmse_pp'],3) if i_cal == 0 else ''} & "
                f"{fpm(r['picp_pct'], r['picp_pct_sd'], 2)} & {fnum(r['min_cell_picp_pct'],2)} (\\texttt{{{esc(wc)}}}) & "
                f"{fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
            )
        if ck != "bias_+5mV":
            rows.append(r"\midrule")

    t15 = wrap_table(
        "tab:s5_oxford_train",
        "Complete Oxford isotonic $2\\times 4$ factorial and extended 6-calibration matrix under random noise and $\\pm 5$ mV constant voltage bias (8 cells, 517 records, 200 epochs, three seeds), including worst-cell identities.",
        "lllr ccrr",
        [r"Condition & Training & Calibration & RMSE (pp) & PICP (\%) & Min PICP (Cell) & MPIW (pp) & Winkler (pp) \\"],
        rows,
        footnote=(
            "Within each training block, all calibration variants share identical median point predictions (RMSE printed once). "
            "Cell-balanced quality-grouped CQR-r weights each calibration record in band $b$ by $w_i = 1 / n_{c(i),b}$ before computing the empirical quantile. "
            "Under $-5$ mV constant bias, all conformal schemes drop to $82.93\\%$--$86.41\\%$ mean PICP (\\texttt{Cell5} $15.56\\%$--$26.67\\%$) because $\\hat{\\sigma}_V$ does not detect constant offsets."
        ),
        tabcolsep="3.2pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s5_oxford_train_cal.tex").write_text(t15, encoding="utf-8")

    # Table S16: CALCE complete 2x4 factorial matrix + worst-cell IDs + corrected footnote
    ca = tr[tr["dataset"] == "calce"]
    rows = []
    for ck in ["clean", "noise_5mV", "noise_10mV", "bias_-5mV", "bias_+5mV"]:
        for i_c, calk in enumerate(["QR", "normalized", "mixed", "quality"]):
            r = ca[(ca["cohort"] == "paired") & (ca["variant"] == "retrained") & (ca["condition"] == ck) & (ca["calibration"] == calk)].iloc[0]
            wc = worst_cell.get(r["id"], "--")
            rows.append(
                f"{cond_lbl[ck] if i_c == 0 else ''} & {'Clean-retrained' if i_c == 0 else ''} & {cal_lbl[calk]} & "
                f"{fnum(r['rmse_pp'],3) if i_c == 0 else ''} & {fpm(r['picp_pct'], r['picp_pct_sd'], 2)} & "
                f"{fnum(r['min_cell_picp_pct'],2)} (\\texttt{{{esc(wc)}}}) & {fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
            )
        rows.append(r"\addlinespace[2pt]")
        for i_cal, calk in enumerate(["QR", "normalized", "mixed", "quality"]):
            r = ca[(ca["cohort"] == "paired") & (ca["variant"] == "augmented") & (ca["condition"] == ck) & (ca["calibration"] == calk)].iloc[0]
            wc = worst_cell.get(r["id"], "--")
            rows.append(
                f" & {'Noise-augmented' if i_cal == 0 else ''} & {cal_lbl[calk]} & {fnum(r['rmse_pp'],3) if i_cal == 0 else ''} & "
                f"{fpm(r['picp_pct'], r['picp_pct_sd'], 2)} & {fnum(r['min_cell_picp_pct'],2)} (\\texttt{{{esc(wc)}}}) & "
                f"{fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
            )
        if ck != "bias_+5mV":
            rows.append(r"\midrule")

    e5 = ca[(ca["cohort"] == "eligible") & (ca["variant"] == "augmented") & (ca["condition"] == "noise_5mV") & (ca["calibration"] == "normalized")].iloc[0]
    e10 = ca[(ca["cohort"] == "eligible") & (ca["variant"] == "augmented") & (ca["condition"] == "noise_10mV") & (ca["calibration"] == "normalized")].iloc[0]
    t16 = wrap_table(
        "tab:s5_calce_train",
        "Complete CALCE isotonic $2\\times 4$ factorial training and calibration matrix on paired common jump-filtered records under random noise and $\\pm 5$ mV constant voltage bias (4 cells, 250 epochs, three seeds).",
        "lllr ccrr",
        [r"Condition & Training & Calibration & RMSE (pp) & PICP (\%) & Min PICP (Cell) & MPIW (pp) & Winkler (pp) \\"],
        rows,
        footnote=(
            f"Unpaired jump-filtered isotonic-cohort sensitivity (scoring all jump-filtered records extractable by PAVA without cross-method pairing) for noise-augmented Clean CQR-r: "
            f"5 mV RMSE {fnum(e5['rmse_pp'],3)} pp, PICP {fnum(e5['picp_pct'],2)}\\%, Winkler {fnum(e5['winkler_pp'],3)} pp; "
            f"10 mV RMSE {fnum(e10['rmse_pp'],3)} pp, PICP {fnum(e10['picp_pct'],2)}\\%, Winkler {fnum(e10['winkler_pp'],3)} pp. "
            f"Note that on CALCE, $+5$ mV bias (not $-5$ mV) is the adverse polarity ($89.88\\%$ quality-grouped PICP)."
        ),
        tabcolsep="3.2pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s5_calce_train_cal.tex").write_text(t16, encoding="utf-8")

    # Table S18 (NEW): Per-cell coverage matrix across all 8 Oxford and 4 CALCE cells + augmentation fallback counts
    pcc = pd.read_csv(RA / "per_cell_coverage_matrix.csv")
    fb = pd.read_csv(RA / "augmentation_fallback_counts.csv")
    rows = [r"\multicolumn{10}{l}{\textbf{Panel A: Per-cell empirical coverage (PICP, \%) and RMSE (pp): unperturbed baseline (250 ep, sort) vs.\ noise-augmented PAVA (200 ep Oxford / 250 ep CALCE)}} \\"]
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Dataset & Cell & Clean$^a$ RMSE & Clean$^a$ PICP & 5 mV RMSE & 5 mV QR & 5 mV Qual. & 10 mV RMSE & 10 mV QR & 10 mV Qual. \\")
    rows.append(r"\addlinespace[1.5pt]")
    for ds_k, ds_l, cell_list in [
        ("oxford", "Oxford", [f"Cell{i}" for i in range(1, 9)]),
        ("calce", "CALCE", ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]),
    ]:
        sub = pcc[pcc["dataset"] == ds_k]
        for i_c, cell in enumerate(cell_list):
            cb = sub[(sub["regime"] == "clean_baseline") & (sub["cell"] == cell)].iloc[0]
            a5q = sub[(sub["regime"] == "augmented") & (sub["condition"] == "noise_5mV") & (sub["calibration"] == "QR") & (sub["cell"] == cell)].iloc[0]
            a5g = sub[(sub["regime"] == "augmented") & (sub["condition"] == "noise_5mV") & (sub["calibration"] == "quality") & (sub["cell"] == cell)].iloc[0]
            a10q = sub[(sub["regime"] == "augmented") & (sub["condition"] == "noise_10mV") & (sub["calibration"] == "QR") & (sub["cell"] == cell)].iloc[0]
            a10g = sub[(sub["regime"] == "augmented") & (sub["condition"] == "noise_10mV") & (sub["calibration"] == "quality") & (sub["cell"] == cell)].iloc[0]
            rows.append(
                f"{ds_l if i_c == 0 else ''} & \\texttt{{{esc(cell)}}} & {cb['rmse_pp']:.3f} & {cb['picp_pct']:.2f} & "
                f"{a5g['rmse_pp']:.3f} & {a5q['picp_pct']:.2f} & {a5g['picp_pct']:.2f} & "
                f"{a10g['rmse_pp']:.3f} & {a10q['picp_pct']:.2f} & {a10g['picp_pct']:.2f} \\\\"
            )
        if ds_k == "oxford":
            rows.append(r"\midrule")

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{10}{l}{\textbf{Panel B: Training-stream invalid-sample fallback-to-clean counts during noise-augmented PAVA training}} \\")
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Dataset & Total candidates & \multicolumn{2}{c}{1 mV fallback (\%)} & \multicolumn{2}{c}{2 mV fallback (\%)} & \multicolumn{2}{c}{5 mV fallback (\%)} & \multicolumn{2}{c}{10 mV fallback (\%)} \\")
    rows.append(r"\addlinespace[1.5pt]")
    for ds_k, ds_l in [("oxford", "Oxford (8 cells)"), ("calce", "CALCE (4 cells)")]:
        sub = fb[fb["dataset"] == ds_k].set_index("condition")
        ntot = int(sub.loc["noise_1mV", "n_total"])
        cells_fb = []
        for ck in ["noise_1mV", "noise_2mV", "noise_5mV", "noise_10mV"]:
            r = sub.loc[ck]
            cells_fb.append(f"\\multicolumn{{2}}{{c}}{{{int(r['n_fallback'])} ({r['fallback_pct']:.2f}\\%)}}")
        rows.append(f"{ds_l} & {ntot:,} & " + " & ".join(cells_fb) + " \\\\")

    t18_pc = wrap_table(
        "tab:s5_per_cell_cov",
        "Complete cell-level RMSE and empirical coverage breakdown across all $8$ Oxford cells and $4$ CALCE development cells (Panel~A) and exact training-stream invalid-sample fallback counts under noise-augmented training (Panel~B).",
        "llrrrrrrrr",
        [r"Dataset & Cell / Cohort & \multicolumn{8}{c}{Cell-level metrics / Fallback counts (see panel headers)} \\"],
        rows,
        footnote=(
            "$^a$Clean columns show the $250$-epoch unperturbed voltage-sorted baseline from Table~2, whereas the $5$ and $10\\;\\mathrm{mV}$ columns show noise-augmented PAVA ensembles ($200$ epochs Oxford, $250$ epochs CALCE). "
            "Panel~A highlights inter-cell dispersion masked by fleet-average PICP: on Oxford at $10\\;\\mathrm{mV}$ quality-grouped CQR-r, seven cells achieve $93.19\\%$--$100.00\\%$ coverage while \\texttt{Cell7} attains $76.54\\%$ (rising to $83.12\\%$ under non-negative clamping $\\hat{\\gamma}_+ = \\max(\\hat{\\gamma},0)$ in Table~\\ref{tab:s5_cqr_margins}); on CALCE, three cells reach $94.81\\%$--$98.75\\%$ while \\texttt{CS2\\_38} attains $89.46\\%$. "
            "Panel~B discloses the exact training fallback rule: when a precomputed perturbed training realization fails PAVA window extraction, the unperturbed trace substitutes ($0/517$ on Oxford; $81/2{,}401 = 3.37\\%$ on CALCE at $10\\;\\mathrm{mV}$)."
        ),
        tabcolsep="3.0pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s5_per_cell_cov.tex").write_text(t18_pc, encoding="utf-8")

    # Table S19: Outer-fold CQR margin forensics (Panel A), Oxford clamping (Panel B), and 4-band / CALCE balanced audit (Panel C)
    cm = pd.read_csv(RA / "cqr_margins_summary.csv")
    nn = pd.read_csv(RA / "oxford_nonneg_cqr.csv")
    c4 = pd.read_csv(RA / "cqr_4band_and_calce_balanced_audit.csv")
    rows = [r"\multicolumn{9}{l}{\textbf{Panel A: Outer-fold calibration margin ($\hat{\gamma}$) distribution and quality-band fallback audit (noise-augmented ensembles)}} \\"]
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Dataset & Calibration & Band & Folds & Mean $n_{\mathrm{cal}}$ & Fallbacks & Mean $\hat{\gamma}$ & Range & $\%\,\hat{\gamma}<0$ \\")
    rows.append(r"\addlinespace[1.5pt]")
    b_map = {-1: "Pooled", 0: "Band 0 ($<1.5$ mV)", 1: "Band 1 ($1.5$--$3.5$ mV)", 2: "Band 2 ($\\ge 3.5$ mV)"}
    for _, r in cm.iterrows():
        rows.append(
            f"{'Oxford' if r['dataset']=='oxford' else 'CALCE'} & {cal_lbl.get(r['calibration'], r['calibration'])} & "
            f"{b_map[int(r['band'])]} & {int(r['n_folds'])} & {r['n_cal_mean']:.1f} & {int(r['fallback_count'])} & "
            f"{r['qhat_mean']:+.4f} & [{r['qhat_min']:+.3f}, {r['qhat_max']:+.3f}] & {100.0*r['frac_neg']:.1f}\\% \\\\"
        )

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{l}{\textbf{Panel B: Oxford one-sided non-negative CQR clamping ($\hat{\gamma}_+ = \max(\hat{\gamma}, 0)$) on noise-augmented ensembles}} \\")
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Condition & Calibration & \multicolumn{3}{c}{Original CQR-r (PICP / Min / Wink.)} & \multicolumn{4}{c}{Non-negative $\hat{\gamma}_+$ (PICP / Min / MPIW / Wink.)} \\")
    rows.append(r"\addlinespace[1.5pt]")
    for ck in ["clean", "noise_5mV", "noise_10mV", "bias_-5mV"]:
        sub = nn[nn["condition"] == ck]
        for i_c, calk in enumerate(["normalized", "mixed", "quality"]):
            r = sub[sub["calibration"] == calk].iloc[0]
            rows.append(
                f"{cond_lbl[ck] if i_c == 0 else ''} & {cal_lbl[calk]} & "
                f"{r['picp_orig']:.2f}\\% & {r['min_picp_orig']:.2f}\\% & {r['wink_orig']:.3f} & "
                f"{r['picp_nonneg']:.2f}\\% & {r['min_picp_nonneg']:.2f}\\% & {r['mpiw_nonneg']:.3f} & {r['wink_nonneg']:.3f} \\\\"
            )
        if ck != "bias_-5mV":
            rows.append(r"\addlinespace[1.5pt]")

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{l}{\textbf{Panel C: CALCE 4-band sensitivity ($[1.5, 3.5, 7.5]$ mV separating $5$ vs.\ $10$ mV) and cell-balanced weighting (PAVA, all valid Jump-QC)}} \\")
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Training & Scheme & \multicolumn{3}{c}{5 mV (PICP / MPIW / Wink.)} & \multicolumn{4}{c}{10 mV (PICP / Min / MPIW / Wink.)} \\")
    rows.append(r"\addlinespace[1.5pt]")
    sch_map = [
        ("3band", "3-band ($[1.5, 3.5]$ mV)"),
        ("4band_split5_10", "4-band ($[1.5, 3.5, 7.5]$ mV)"),
        ("3band_bal", "3-band cell-balanced"),
        ("4band_bal", "4-band cell-balanced"),
    ]
    for var_k, var_l in [("retrained", "Clean-retrained"), ("augmented", "Noise-augmented")]:
        for i_s, (sk, sl) in enumerate(sch_map):
            r5 = c4[(c4["variant"] == var_k) & (c4["scheme"] == sk) & (c4["cond"] == "noise_5mV")].iloc[0]
            r10 = c4[(c4["variant"] == var_k) & (c4["scheme"] == sk) & (c4["cond"] == "noise_10mV")].iloc[0]
            rows.append(
                f"{var_l if i_s == 0 else ''} & {sl} & "
                f"{r5['picp']:.2f}\\% & {r5['mpiw']:.3f} & {r5['wink']:.3f} & "
                f"{r10['picp']:.2f}\\% & {r10['min_picp']:.2f}\\% & {r10['mpiw']:.3f} & {r10['wink']:.3f} \\\\"
            )
        if var_k == "retrained":
            rows.append(r"\addlinespace[1.5pt]")

    t17 = wrap_table(
        "tab:s5_cqr_margins",
        "Outer-fold conformal margin ($\\hat{\\gamma}$) forensics (Panel~A), Oxford one-sided non-negative clamping $\\hat{\\gamma}_+ = \\max(\\hat{\\gamma}, 0)$ (Panel~B), and CALCE 4-band and inverse-cell-size weighting sensitivity (Panel~C).",
        "lll rrr rcr",
        [r"Panel / Group & Setting & \multicolumn{7}{c}{Metrics (see dedicated panel column headers)} \\"],
        rows,
        footnote=(
            "In Panel~A, all $24$ Oxford and $12$ CALCE outer folds satisfy band occupancy thresholds with zero fallbacks. "
            "On Oxford, negative $\\hat{\\gamma}$ occurs in $70.8\\%$--$75.0\\%$ of clean, mixed, and low-noise folds because six to seven cells are over-covered by raw QR, trimming intervals when outlier \\texttt{Cell7} is held out. In Panel~B, one-sided clamping $\\hat{\\gamma}_+$ improves worst-cell coverage relative to unclamped CQR-r (e.g., $76.54\\% \\to 83.12\\%$ at $10\\;\\mathrm{mV}$), yet uncalibrated augmented QR still attains lower Winkler scores ($2.325$ vs.\\ $2.450\\;\\mathrm{pp}$ at $5\\;\\mathrm{mV}$; $2.484$ vs.\\ $2.603\\;\\mathrm{pp}$ at $10\\;\\mathrm{mV}$) and clamping slightly degrades $0\\;\\mathrm{mV}$ mixed/quality Winkler ($2.275 \\to 2.309\\;\\mathrm{pp}$). "
            "Panel~C isolates Band 2 pooling on CALCE: separating $5$ and $10\\;\\mathrm{mV}$ into distinct bands lowers clean-retrained $5\\;\\mathrm{mV}$ MPIW from $13.15$ to $7.19\\;\\mathrm{pp}$ (still $1.99\\times$ wider than augmented $3.60\\;\\mathrm{pp}$) while raising $10\\;\\mathrm{mV}$ MPIW from $13.75$ to $18.21\\;\\mathrm{pp}$ ($3.72\\times$ wider than augmented $4.90\\;\\mathrm{pp}$); inverse-cell-size weighting shifts CALCE metrics by $<0.1\\;\\mathrm{pp}$."
        ),
        tabcolsep="2.8pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s5_cqr_margins.tex").write_text(t17, encoding="utf-8")

    # Table S20: Timestamp uniformity, theoretical P_inv, and Eq. (5) noise-proxy audit (including Oxford 15x & AR(1))
    ts = pd.read_csv(RA / "timestamp_and_pinv_audit.csv")
    npv = pd.read_csv(RA / "noise_proxy_validation.csv")
    np15 = pd.read_csv(RA / "noise_proxy_15x_ar1_audit.csv")
    rows = [r"\multicolumn{9}{l}{\textbf{Panel A: Acquisition sampling uniformity and analytical adjacent voltage-inversion probability $P_{\mathrm{inv}} = \Phi(-\Delta V_i / (\sqrt{2}\sigma_V))$}} \\"]
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Dataset & Cycles & Med. $\Delta t$ [IQR] & Med. $\Delta V$ [IQR] & Med. pts & \multicolumn{2}{c}{$P_{\mathrm{inv}}$ (5 mV)} & \multicolumn{2}{c}{$P_{\mathrm{inv}}$ (10 mV)} \\")
    rows.append(r"\addlinespace[1.5pt]")
    for _, r in ts.iterrows():
        rows.append(
            f"{'Oxford' if r['dataset']=='oxford' else 'CALCE'} & {int(r['n_cycles'])} cycles & "
            f"{r['dt_med_s']:.3f} [{r['dt_q25_s']:.3f}, {r['dt_q75_s']:.3f}] s & "
            f"{r['dv_med_mV']:.3f} [{r['dv_q25_mV']:.3f}, {r['dv_q75_mV']:.3f}] mV & "
            f"{int(r['pts_med'])} pts & \\multicolumn{{2}}{{c}}{{$5$ mV: {r['p_inv_5mV']:.2f}\\%}} & "
            f"\\multicolumn{{2}}{{c}}{{$10$ mV: {r['p_inv_10mV']:.2f}\\%}} \\\\"
        )
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{l}{\textbf{Panel B: Empirical validation of the second-difference MAD noise proxy $\hat{\sigma}_V$ (equation~(5)) across white, biased, quantized, decimated, and AR(1) traces}} \\")
    rows.append(r"\addlinespace[1.5pt]")
    rows.append(r"Dataset (Stride) & Condition & $N$ & Mean $\hat{\sigma}_V$ & SD / Theo. & Median & $\%\,\hat{\sigma}_V=0$ & \multicolumn{2}{c}{Bands 0 / 1 / 2 (\%)} \\")
    rows.append(r"\addlinespace[1.5pt]")
    keep_c = ["clean", "noise_1mV", "noise_2mV", "noise_5mV", "noise_10mV", "bias_+5mV", "bias_-5mV", "adc_1mV", "adc_5mV"]
    for ds, st, lbl in [("oxford", 1, "Oxford ($1\\times$)"), ("calce", 1, "CALCE ($1\\times$)")]:
        sub = npv[(npv["dataset"] == ds) & (npv["stride"] == st)].set_index("condition")
        for i_c, ck in enumerate(keep_c):
            if ck not in sub.index:
                continue
            r = sub.loc[ck]
            bands = f"{r['band0_pct']:.1f} / {r['band1_pct']:.1f} / {r['band2_pct']:.1f}"
            rows.append(
                f"{lbl if i_c == 0 else ''} & \\texttt{{{esc(ck)}}} & {int(r['n'])} & "
                f"{r['proxy_mean']:.3f} & {r['proxy_sd']:.3f} & {r['proxy_med']:.3f} & "
                f"{r['frac_zero']:.1f}\\% & \\multicolumn{{2}}{{c}}{{{bands}}} \\\\"
            )
        rows.append(r"\addlinespace[2pt]")

    # Append Oxford 15x and AR(1) rows
    ext_specs = [
        ("Oxford ($1\\times$)", "Oxford 1Hz, 5 mV AR(1) rho=0.5", "AR(1) $\\rho=0.5$, 5 mV"),
        ("", "Oxford 1Hz, 5 mV AR(1) rho=0.9", "AR(1) $\\rho=0.9$, 5 mV"),
        ("Oxford ($15\\times$)", "Oxford 15x, 0 mV", "clean (0 mV)"),
        ("", "Oxford 15x, 1 mV white", "noise 1 mV"),
        ("", "Oxford 15x, 2 mV white", "noise 2 mV"),
        ("", "Oxford 15x, 5 mV white", "noise 5 mV"),
        ("", "Oxford 15x, 10 mV white", "noise 10 mV"),
    ]
    np15_i = np15.set_index("regime")
    for ds_l, rk, cl in ext_specs:
        r = np15_i.loc[rk]
        theo_s = f"th.\\ {r['theo_mV']:.3f}" if pd.notna(r["theo_mV"]) else "--"
        bands = f"{r['b0_lt1p5']:.1f} / {r['b1_1p5_3p5']:.1f} / {r['b2_ge3p5']:.1f}"
        rows.append(
            f"{ds_l} & {cl} & 519 & {r['mean_mV']:.3f} & {theo_s} & {r['med_mV']:.3f} & 0.0\\% & \\multicolumn{{2}}{{c}}{{{bands}}} \\\\"
        )

    t18 = wrap_table(
        "tab:s5_noise_proxy",
        "Acquisition sampling uniformity and analytical adjacent inversion probability (Panel~A), together with empirical accuracy, DC-bias invariance, ADC-quantization collapse, $15\\times$ decimation accuracy, and AR(1) correlation attenuation of the second-difference noise proxy $\\hat{\\sigma}_V$ (Panel~B).",
        "ll rrrrr rc",
        [r"Dataset & Scope / Condition & \multicolumn{7}{c}{Sampling statistics / Proxy metrics (see dedicated panel headers)} \\"],
        rows,
        footnote=(
            "Panel~A averages equation~(3) evaluated at the cycle-specific median recorded voltage increment inside the window. Panel~B evaluates equation~(5). Under independent Gaussian noise, the intended quality band is selected for $98.8\\%$--$100\\%$ of cycles across Oxford $1\\times$, Oxford $15\\times$, and CALCE $1\\times$ (at $10\\;\\mathrm{mV}$, $98.3\\%$ of Oxford $15\\times$ cycles also exceed $7.5\\;\\mathrm{mV}$). "
            "Under stationary AR(1) noise with lag-one correlation $\\rho$, $\\operatorname{Var}(\\Delta^2 \\varepsilon) = 2\\sigma_V^2(1-\\rho)(3-\\rho)$, attenuating $\\hat{\\sigma}_V$ by $\\sqrt{(1-\\rho)(3-\\rho)/3}$ ($3.222$ vs.\\ theoretical $3.227\\;\\mathrm{mV}$ at $\\rho=0.5$; $1.327$ vs.\\ $1.323\\;\\mathrm{mV}$ at $\\rho=0.9$, misrouting $100\\%$ of $5\\;\\mathrm{mV}$ cycles into Band~0). "
            "On densely sampled Oxford traces under uniform $1$--$5\\;\\mathrm{mV}$ ADC quantization, flat step plateaus force $\\Delta^2 \\tilde{V} = 0$ on $>50\\%$ of triplets, collapsing $\\hat{\\sigma}_V$ to $0.000\\;\\mathrm{mV}$ on $100\\%$ of cycles."
        ),
        tabcolsep="3.0pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s5_noise_proxy.tex").write_text(t18, encoding="utf-8")


def build_s6() -> None:
    # Table S19: Complete single-factor frozen sensor error sensitivity WITH signed bias_pp, % I_CC, and ADC sort rows
    ar = pd.read_csv(EV / "all_results.csv")
    sens_iso = ar[(ar["variant"] == "frozen") & (ar["method"] == "iso") & (ar["stride"] == 1) & (ar["cohort"] == "eligible")]
    so = sens_iso[sens_iso["dataset"] == "oxford"].set_index("condition")
    sc = sens_iso[sens_iso["dataset"] == "calce"].set_index("condition")

    sens_srt = ar[(ar["variant"] == "frozen") & (ar["method"] == "sort") & (ar["stride"] == 1) & (ar["cohort"] == "eligible")]
    so_s = sens_srt[sens_srt["dataset"] == "oxford"].set_index("condition")
    sc_s = sens_srt[sens_srt["dataset"] == "calce"].set_index("condition")

    cond_order = [
        ("clean", "Unperturbed baseline (PAVA)", False),
        ("adc_1mV", "ADC quantization (1 mV, PAVA)", False),
        ("adc_2mV", "ADC quantization (2 mV, PAVA)", False),
        ("adc_5mV", "ADC quantization (5 mV, PAVA)", False),
        ("adc_1mV", "ADC quantization (1 mV, sort)", True),
        ("adc_2mV", "ADC quantization (2 mV, sort)", True),
        ("adc_5mV", "ADC quantization (5 mV, sort)", True),
        ("bias_+2mV", "Voltage bias ($+2$ mV)", False),
        ("bias_-2mV", "Voltage bias ($-2$ mV)", False),
        ("bias_+5mV", "Voltage bias ($+5$ mV)", False),
        ("bias_-5mV", "Voltage bias ($-5$ mV)", False),
        ("offset_+5mA", "Current offset ($+5$ mA; $+0.68/+0.91\\%\\,I_{\\mathrm{CC}}$)", False),
        ("offset_-5mA", "Current offset ($-5$ mA; $-0.68/-0.91\\%\\,I_{\\mathrm{CC}}$)", False),
        ("offset_+10mA", "Current offset ($+10$ mA; $+1.35/+1.82\\%\\,I_{\\mathrm{CC}}$)", False),
        ("offset_-10mA", "Current offset ($-10$ mA; $-1.35/-1.82\\%\\,I_{\\mathrm{CC}}$)", False),
        ("gain_+0.5pct", "Current gain ($+0.5\\%$)", False),
        ("gain_-0.5pct", "Current gain ($-0.5\\%$)", False),
        ("gain_+1pct", "Current gain ($+1.0\\%$)", False),
        ("gain_-1pct", "Current gain ($-1.0\\%$)", False),
        ("gain_+2pct", "Current gain ($+2.0\\%$)", False),
        ("gain_-2pct", "Current gain ($-2.0\\%$)", False),
    ]
    rows = []
    for ck, clbl, is_sort in cond_order:
        ro = so_s.loc[ck] if is_sort else so.loc[ck]
        rc = sc_s.loc[ck] if is_sort else sc.loc[ck]
        rows.append(
            f"{clbl} & {fnum(ro['rmse_pp'],3)} & {fsigned(ro['bias_pp'],3)} & {fnum(ro['picp_pct'],2)} & {fnum(ro['winkler_pp'],2)} & "
            f"{fnum(rc['source_yield_pct'],2)} & {fnum(rc['rmse_pp'],3)} & {fsigned(rc['bias_pp'],3)} & {fnum(rc['picp_pct'],2)} & {fnum(rc['winkler_pp'],2)} \\\\"
        )
        if (ck == "clean") or (ck == "adc_5mV" and is_sort) or (ck in ("bias_-5mV", "offset_-10mA")):
            rows.append(r"\midrule")

    t19 = wrap_table(
        "tab:s6_sensor_budget",
        "Complete single-factor frozen sensor perturbation sensitivity including signed prediction bias ($\\hat{y} - y_{\\mathrm{ref}}$), CC-normalized current offsets ($I_{\\mathrm{CC}}=740\\;\\mathrm{mA}$ Oxford, $550\\;\\mathrm{mA}$ CALCE), and ADC quantization under both PAVA tie-averaging and naive voltage sorting.",
        "l rrrr rrrrr",
        [
            r" & \multicolumn{4}{c}{Oxford (8 cells, 100\% yield, 200 ep)} & \multicolumn{5}{c}{CALCE (4 cells, 250 ep)} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-10}",
            r"Perturbation & RMSE & Bias & PICP (\%) & Wink. & Yield (\%) & RMSE & Bias & PICP (\%) & Wink. \\",
        ],
        rows,
        footnote=(
            "RMSE, signed bias, and Winkler are in SOH pp. Comparing \\texttt{ADC 5 mV (sort)} against \\texttt{ADC 5 mV (PAVA)} shows that PAVA with plateau averaging retains $>90\\%$ coverage under $5$ mV quantization (vs.\\ $76.17\\%$ Oxford and $80.64\\%$ CALCE under NumPy's default unstable \\texttt{quicksort} tie ordering; see Table~S14 for stable \\texttt{mergesort} vs.\\ tie averaging). "
            "Perturbations apply to input charging features only (feature-only corruption; reference discharge capacities remain unperturbed)."
        ),
        tabcolsep="3.0pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s6_sensor_budget.tex").write_text(t19, encoding="utf-8")

    # Table S20 (NEW E5 + Feature SNR): Finite-difference local sensitivities + feature SNR
    e5 = pd.read_csv(RA / "e5_sensitivities.csv")
    diag = pd.read_csv(EV / "diagnostics.csv")
    fn = diag[diag["block"] == "feature_noise"]

    rows = [r"\multicolumn{7}{l}{\textbf{Panel A: Local finite-difference SOH sensitivities ($S_g$, $S_I$, $S_V$) verifying exact charge-scale equivalence}} \\"]
    rows.append(r"\addlinespace[2pt]")
    rows.append(r"Dataset & $I_{\mathrm{CC}}$ (mA) & Clean bias (pp) & $S_g$ (pp / \%) & $S_I \cdot (I_{\mathrm{CC}}/100)$ (pp / \%) & $S_I$ (pp / mA) & $S_V$ (pp / mV) \\")
    rows.append(r"\addlinespace[1.5pt]")
    for _, r in e5.iterrows():
        rows.append(
            f"{'Oxford' if r['dataset']=='oxford' else 'CALCE'} & {r['i_cc_mA']:.0f} & {r['clean_bias_pp']:+.3f} & "
            f"{r['S_g_2pct_pp_per_pct']:+.4f} & {r['S_I_implied_pp_per_pct']:+.4f} & "
            f"{r['S_I_10mA_pp_per_mA']:+.4f} & {r['S_V_5mV_pp_per_mV']:+.4f} \\\\"
        )

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\textbf{Panel B: Feature-space additive Gaussian noise stress test ($20$--$40$ dB SNR, unperturbed 250-epoch LightTCN-CQR-r)}} \\")
    rows.append(r"\addlinespace[2pt]")
    rows.append(r"Dataset & Feature SNR & RMSE (pp) & PICP (\%) & Min PICP (\%) & MPIW (pp) & Winkler (pp) \\")
    rows.append(r"\addlinespace[1.5pt]")
    for ds, dlbl in [("calce", "CALCE (4 cells, 2,401 rec)"), ("oxford", "Oxford (8 cells, 517 rec)")]:
        sub = fn[fn["dataset"] == ds].set_index("condition")
        for i_s, (ck, snr_lbl) in enumerate([("features_40dB", "40 dB"), ("features_30dB", "30 dB"), ("features_20dB", "20 dB")]):
            r = sub.loc[ck]
            rows.append(
                f"{dlbl if i_s == 0 else ''} & {snr_lbl} & {fpm(r['rmse_pp'], r['rmse_pp_sd'], 3)} & "
                f"{fnum(r['picp_pct'],2)} & {fnum(r['min_cell_picp_pct'],2)} & {fnum(r['mpiw_pp'],3)} & {fnum(r['winkler_pp'],3)} \\\\"
            )
        if ds == "calce":
            rows.append(r"\addlinespace[2pt]")

    t20 = wrap_table(
        "tab:s6_sensitivities_snr",
        "Finite-difference local sensitivity coefficients testing the approximation $\\delta_g^{\\mathrm{eff}} = \\delta_g + \\delta_I / I_{\\mathrm{CC}}$ and opposite voltage-bias slopes across datasets (Panel A), alongside feature-space SNR stress tests (Panel B).",
        "ll crrrr",
        [r"Dataset & Quantity / SNR & Value / RMSE & $S_g$ / PICP & $S_I$ eq. / Min & $S_I$ / MPIW & $S_V$ / Winkler \\"],
        rows,
        footnote=(
            "Central finite-difference sensitivities are computed from $\\pm 2\\%$ gain ($S_g$), $\\pm 10\\;\\mathrm{mA}$ offset ($S_I$), and $\\pm 5\\;\\mathrm{mV}$ voltage bias ($S_V$). Step-size checks from Table~\\ref{tab:s6_sensor_budget} confirm local linearity across $\\pm 0.5\\%$, $\\pm 1.0\\%$, and $\\pm 2.0\\%$ gain ($S_g = +0.513, +0.513, +0.514\\;\\mathrm{pp/\\%}$ Oxford; $+0.545, +0.546, +0.546\\;\\mathrm{pp/\\%}$ CALCE) and across $\\pm 2$ vs.\\ $\\pm 5\\;\\mathrm{mV}$ bias ($S_V = +0.0530$ vs.\\ $+0.0528\\;\\mathrm{pp/mV}$ Oxford; $-0.0398$ vs.\\ $-0.0395\\;\\mathrm{pp/mV}$ CALCE)."
        ),
        tabcolsep="3.2pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s6_sensitivities_snr.tex").write_text(t20, encoding="utf-8")

    # Table S23 (NEW): Feature-only vs Reference-only vs Shared-sensor current error propagation (exact from exp03 nested-LOCO predictions)
    sh = pd.read_csv(RA / "shared_sensor_current_audit.csv")
    scen_map = [
        ("feature_only_vs_true", "Feature-only (vs.\\ fixed ref.)"),
        ("reference_only_vs_apparent", "Reference-only (vs.\\ app.\\ SOH)"),
        ("shared_sensor_vs_apparent", "Shared sensor (vs.\\ app.\\ SOH)"),
    ]
    cond_map = [
        ("gain_-2pct", "Current gain $-2\\%$"),
        ("gain_+2pct", "Current gain $+2\\%$"),
        ("offset_-10mA", "Shunt offset $-10$ mA"),
        ("offset_+10mA", "Shunt offset $+10$ mA"),
    ]
    rows = []
    for ds_k, ds_l in [("oxford", "Oxford ($I_{\\mathrm{chg}}=I_{\\mathrm{dis}}=740$ mA)"), ("calce", "CALCE ($I_{\\mathrm{chg}}=550$, $I_{\\mathrm{dis}}=1100$ mA)")]:
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\textbf{{{ds_l}}}}} \\\\")
        rows.append(r"\addlinespace[1.5pt]")
        sub = sh[sh["dataset"] == ds_k]
        for ck, clbl in cond_map:
            for i_s, (sk, slbl) in enumerate(scen_map):
                r = sub[(sub["condition"] == ck) & (sub["scenario"] == sk)].iloc[0]
                rows.append(
                    f"{clbl if i_s == 0 else ''} & {slbl} & {r['rmse_pp']:.3f} & {r['bias_pp']:+.3f} & "
                    f"{r['picp_pct']:.2f} & {r['min_cell_picp_pct']:.2f} & {r['winkler_pp']:.2f} \\\\"
                )
            if ck != "offset_+10mA":
                rows.append(r"\addlinespace[1.5pt]")
        if ds_k == "oxford":
            rows.append(r"\midrule")

    t23_sh = wrap_table(
        "tab:s6_shared_sensor",
        "Exact comparison of feature-only, reference-only, and shared-sensor current-error propagation using formal nested-LOCO LightTCN+CQR-r predictions (PAVA reconstruction, $3$ seeds).",
        "llrrrrr",
        [r"Current error & Evaluation scenario & RMSE (pp) & Bias (pp) & PICP (\%) & Min (\%) & Winkler (pp) \\"],
        rows,
        footnote=(
            'The fixed reference is the recorded discharge capacity without added error. A shared gain gives $y_{\\mathrm{app}}=(1+\\delta_g)y_{\\mathrm{ref}}$. On Oxford, switching to this apparent reference changes coverage from 7.88\\% to 91.08\\% at $-2\\%$ gain and from 48.88\\% to 31.66\\% at $+2\\%$. '
            'A bipolar offset shifts current magnitudes oppositely, giving $y_{\\mathrm{app}}=(1-\\delta_I/|I_{\\mathrm{dis}}|)y_{\\mathrm{ref}}$. At $-10$ mA apparent coverage is 1.05\\% on Oxford and 1.58\\% on CALCE.'
        ),
        tabcolsep="3.4pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s6_shared_sensor.tex").write_text(t23_sh, encoding="utf-8")


def build_s7() -> None:
    # Table S21: Window-local isotonic [3.65, 4.05] V audit summary + debounced closure sensitivity
    ls = pd.read_csv(EV / "local_summary.csv")
    ex = pd.read_csv(EV / "local_exception.csv")
    db = pd.read_csv(RA / "local_pava_debounce.csv")

    def family(cond: str) -> str:
        if cond == "clean":
            return "Unperturbed (0 mV)"
        if cond.startswith("noise_"):
            return "Gaussian V noise (1--10 mV)"
        if cond.startswith("bias_"):
            return "DC voltage bias ($\\pm 2, \\pm 5$ mV)"
        if cond.startswith("adc_"):
            return "ADC quantization (1--5 mV)"
        if cond.startswith("gain_"):
            return "Current gain ($\\pm 0.5$--$2\\%$)"
        return "Current offset ($\\pm 5, \\pm 10$ mA)"

    ls["family"] = ls["condition"].map(family)
    fam_order = [
        "Unperturbed (0 mV)",
        "Gaussian V noise (1--10 mV)",
        "DC voltage bias ($\\pm 2, \\pm 5$ mV)",
        "ADC quantization (1--5 mV)",
        "Current gain ($\\pm 0.5$--$2\\%$)",
        "Current offset ($\\pm 5, \\pm 10$ mA)",
    ]
    rows = [r"\multicolumn{9}{l}{\textbf{Panel A: Window-local ($[3.65, 4.05]$ V) vs.\ full-CC isotonic equivalence across all 49 condition blocks}} \\"]
    rows.append(r"\addlinespace[2pt]")
    for ds, stride, reg_lbl in [
        ("oxford", 1, "Oxford native"),
        ("oxford", 15, "Oxford 15$\\times$"),
        ("calce", 1, "CALCE native"),
    ]:
        sub = ls[(ls["dataset"] == ds) & (ls["stride"] == stride)]
        fams = [f for f in fam_order if f in sub["family"].values]
        for i_f, fam in enumerate(fams):
            g = sub[sub["family"] == fam]
            rows.append(
                f"{reg_lbl if i_f == 0 else ''} & {fam} & {int(g['n'].sum()):,} & {int(g['both'].sum()):,} & "
                f"{int(g['lost'].sum())} & {int(g['different_hit'].sum())} & "
                f"{g['mid_delta_pp'].max():.6f} & {g['interval_delta_pp'].max():.6f} & "
                f"{100.0 * g['mean_stop_fraction'].mean():.1f}\\% \\\\"
            )
        if not (ds == "calce" and stride == 1):
            rows.append(r"\midrule")

    rows.append(r"\midrule")
    rows.append(
        f"\\textbf{{All 49 blocks}} & \\textbf{{Combined total / max}} & \\textbf{{{int(ls['n'].sum()):,}}} & "
        f"\\textbf{{{int(ls['both'].sum()):,}}} & \\textbf{{{int(ls['lost'].sum())}}} & "
        f"\\textbf{{{int(ls['different_hit'].sum())}}} & "
        f"\\textbf{{{ls['mid_delta_pp'].max():.6f}}} & \\textbf{{{ls['interval_delta_pp'].max():.6f}}} & -- \\\\"
    )

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{l}{\textbf{Panel B: Debounced buffer-closure sensitivity on worst-case Oxford $15\times$ decimated $10\;\mathrm{mV}$ stress ($2{,}585$ cycle--draws)}} \\")
    rows.append(r"\addlinespace[2pt]")
    rows.append(r"Closure rule & Threshold & Total draws & Full valid & Local valid & Extra fail & \multicolumn{2}{c}{Remedy status} & Mean stop frac. \\")
    rows.append(r"\addlinespace[1.5pt]")
    for _, r in db.iterrows():
        m = int(r["m_consecutive"])
        stat = "1 boundary pooling fail" if m == 1 else "Zero failures (exact match)"
        rows.append(
            f"$m = {m}$ consecutive & $\\tilde{{V}} \\ge 4.05$ V & {int(r['total_evals']):,} & {int(r['full_ok']):,} & "
            f"{int(r['local_ok']):,} & {int(r['extra_failures'])} & \\multicolumn{{2}}{{c}}{{{stat}}} & {r['mean_stop_frac_pct']:.1f}\\% \\\\"
        )

    ex_loc = ex[ex["method"] == "local_iso"].iloc[0]
    ex_ful = ex[ex["method"] == "iso"].iloc[0]
    t21 = wrap_table(
        "tab:s7_local_audit",
        "Audit of window-local isotonic reconstruction ($[3.65, 4.05]$ V buffer) versus full-CC isotonic reconstruction across all 49 blocks (Panel A) and debounced closure rule elimination of premature noise-triggered closure (Panel B).",
        "llrrrrrrr",
        [r"Regime / Rule & Perturbation family / Threshold & Total & Joint/Full & Extra/Local & Hit diff./Fail & Max $|\Delta\hat{y}|$ & Max $|\Delta\mathrm{PI}|$ & Stop frac. \\"],
        rows,
        footnote=(
            f"All $3$ extra failures under $m=1$ correspond to a single isolated cycle repeated across $3$ seeds: \\texttt{{Oxford {ex_loc['cell']} {ex_loc['cycle']}}} "
            f"(15$\\times$ decimated, $10$ mV, draw {int(ex_loc['draw'])}), where single-sample closure at sample {int(ex_loc['last_1based'])}/{int(ex_ful['last_1based'])} "
            f"($V={float(ex_loc['last_voltage_V']):.4f}$ V) allowed PAVA to pool the upper plateau to ${float(ex_loc['max_retained_V']):.5f}$ V $< 4.00$ V. "
            f"Requiring $m=2$ consecutive crossings of $4.05$ V eliminates this failure ($0/2{{,}}585$ draws) at $+1.3$ percentage points in mean ingested CC sample fraction ($83.4\\% \\to 84.7\\%$). Evaluation counts include $3$-seed and $5$-draw repetitions and do not represent independent cells."
        ),
        tabcolsep="3.2pt",
        font_cmd=r"\scriptsize",
    )
    (SI_DIR / "s7_local_summary.tex").write_text(t21, encoding="utf-8")


if __name__ == "__main__":
    build_s1()
    build_s2()
    build_s3()
    build_s4()
    build_s5()
    build_s6()
    build_s7()
    print(f"Generated {len(list(SI_DIR.glob('s*.tex')))} extended LaTeX tables in {SI_DIR}")
