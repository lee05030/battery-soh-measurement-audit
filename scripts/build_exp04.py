"""Rebuild Figure 6 (unified CVD/grayscale style) and extended tables t25-t26."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

ROOT = Path(__file__).resolve().parents[1]
RELEASE = True
SRC = ROOT / "evidence" / "exp04"
RA = ROOT / "control_audits"
FIGDIR = ROOT / "outputs" / "figures"
TABDIR = ROOT / "outputs" / "extended_tables"
QADIR = ROOT / "outputs" / "qa"
for d in (FIGDIR, TABDIR, QADIR):
    d.mkdir(parents=True, exist_ok=True)

S = pd.read_csv(SRC / "summary.csv")
C = pd.read_csv(SRC / "cells.csv")
SEEDS = pd.read_csv(SRC / "seeds.csv")

METHODS = ["pava", "sg11", "sg21"]
LABELS = {"pava": "PAVA", "sg11": "SG-11", "sg21": "SG-21", "sg301": "SG-301"}
DISP_LABELS = {"pava": "PAVA", "sg11": "SG-11\n(300 s)", "sg21": "SG-21\n(600 s)"}

# Unified Okabe-Ito / Paul Tol CVD-safe & grayscale-safe palette matching Figs. 1-5
INK = "#1A222A"
GRAPHITE = "#2B3440"
SPINE = "#475569"
MUTED = "#64748B"
HAIRLINE = "#CBD5E1"
REF_FILL = "#E2E8F0"
C_HERO = "#004488"     # Deep Navy: PAVA / Covered
C_SEC = "#D55E00"      # Warm Vermilion: SG-21 better / Missed
BG_SEC = "#FDF3EC"     # Subtle vermilion tint for SG-21-lower region


def entry(ds: str, co: str, st: str, noise: str, m: str, support: str = "paired", v: str = "augmented", k: str = "quality"):
    row = S[
        (S.dataset == ds)
        & (S.cohort == co)
        & (S.stage == st)
        & (S.method == m)
        & (S.support == support)
        & (S.condition == noise)
        & (S.variant == v)
        & (S.calibration == k)
    ]
    assert len(row) == 1, f"Expected 1 row, got {len(row)} for {(ds, co, st, noise, m, support, v, k)}"
    return row.iloc[0]


def late(m: str, support: str = "own", noise: str = "noise_5mV", v: str = "augmented", k: str = "quality", co: str = "protocol"):
    return entry("calce", co, "lt80", noise, m, support, v, k)


def add_panel_label(ax, letter: str, dx_pt: float = -2.0, dy_pt: float = 5.0) -> None:
    trans = offset_copy(ax.transAxes, fig=ax.figure, x=dx_pt, y=dy_pt, units="points")
    ax.text(0.0, 1.0, letter, transform=trans, fontsize=8.5, fontweight="bold", color=INK, ha="left", va="bottom")


def figure() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7.4,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.4,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.75,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "hatch.linewidth": 0.55,
    })

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(7.08, 2.95), gridspec_kw={"width_ratios": [1.0, 1.32]}
    )
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.285, top=0.825, wspace=0.33)

    # ── Panel (a): Paired RMSE difference (PAVA minus SG-21) on common successful late-life records
    f = C.query(
        "dataset=='calce' and cohort=='protocol' and stage=='lt80' and calibration=='quality' "
        "and variant=='augmented' and condition=='noise_5mV' and support=='paired'"
    )
    assert len(f) == 12
    x = f.pivot(index="cell", columns="method", values="rmse_pp")
    used_c = f[f["method"] == "pava"].set_index("cell")["used"]
    diff = x["pava"] - x["sg21"]
    assert (diff > 0).all()

    # Exact 3-seed SD of the equal-cell mean difference from seeds.csv
    sd_sub = SEEDS.query(
        "dataset=='calce' and cohort=='protocol' and stage=='lt80' and calibration=='quality' "
        "and variant=='augmented' and condition=='noise_5mV' and support=='paired'"
    ).pivot(index="seed", columns="method", values="rmse_pp")
    mean_sd = float((sd_sub["pava"] - sd_sub["sg21"]).std(ddof=1))

    axa.axvspan(0.0, 0.088, color=BG_SEC, zorder=0)
    axa.axvline(0.0, color=INK, lw=0.90, ls="--", zorder=1)
    axa.axhline(3.52, color=HAIRLINE, lw=0.80, ls="-", zorder=1)

    cells_ord = list(x.index)
    for i, cell in enumerate(cells_ord):
        v = float(diff.loc[cell])
        axa.plot([0.0, v], [i, i], color=C_SEC, lw=1.45, zorder=2)
        axa.scatter([v], [i], s=26, marker="s", fc=C_SEC, ec="white", lw=0.6, zorder=4)
        axa.text(v + 0.0032, i, f"+{v:.3f}", ha="left", va="center", fontsize=6.4, fontweight="bold", color=C_SEC, zorder=5)

    m_val = float(diff.mean())
    axa.plot([0.0, m_val], [4.0, 4.0], color=INK, lw=1.60, zorder=2)
    axa.errorbar(
        [m_val], [4.0], xerr=[mean_sd], fmt="none", ecolor=INK, elinewidth=1.05, capsize=2.4, capthick=0.9, zorder=3
    )
    axa.scatter([m_val], [4.0], s=44, marker="D", fc=C_SEC, ec=INK, lw=0.85, zorder=5)
    axa.text(m_val + mean_sd + 0.0032, 4.0, f"+{m_val:.3f}", ha="left", va="center", fontsize=6.5, fontweight="bold", color=INK, zorder=5)

    axa.text(
        0.085, -0.35, "→ SG-21 lower RMSE",
        ha="right", va="top", fontsize=5.5, color=C_SEC, style="italic",
    )

    ytick_labels = [f"{c} (n={used_c.loc[c]:.1f})" for c in cells_ord] + ["Equal-cell mean"]
    axa.set_yticks(range(5))
    axa.set_yticklabels(ytick_labels, fontsize=6.2)
    axa.set_ylim(4.62, -0.62)
    axa.set_xlim(0.0, 0.088)
    axa.set_xticks([0.00, 0.02, 0.04, 0.06, 0.08])
    axa.tick_params(axis="y", length=0)
    axa.spines["left"].set_visible(False)
    axa.set_xlabel("Paired RMSE difference, PAVA − SG-21 (pp)")
    axa.set_title("Paired error on common records", fontsize=7.8, fontweight="bold", pad=8.5)
    add_panel_label(axa, "a", dx_pt=-2.0, dy_pt=5.0)

    # ── Panel (b): Stacked operational outcomes across all 121 prequalified late-life attempts
    own_cells = C.query(
        "dataset=='calce' and cohort=='protocol' and stage=='lt80' and calibration=='quality' "
        "and variant=='augmented' and condition=='noise_5mV' and support=='own'"
    )

    bar_h = 0.50
    for j, m in enumerate(METHODS):
        r = late(m)
        cov = float(r.cop_pct_mean)
        yld = float(r.yield_pct_mean)
        miss = yld - cov
        nofail = 100.0 - yld

        # Covered: solid Deep Navy (dark luminance)
        axb.barh(j, cov, bar_h, color=C_HERO, edgecolor="none", zorder=2)
        # Missed: solid Warm Vermilion (mid luminance) with crisp white separator
        axb.barh(j, miss, bar_h, left=cov, color=C_SEC, edgecolor="white", lw=0.75, zorder=3)
        # No interval: Pale Slate (light luminance) with dashed slate border (CVD & grayscale distinct)
        axb.barh(j, nofail, bar_h, left=yld, color="#EEF2F6", edgecolor=MUTED, ls="--", lw=0.90, zorder=2)

        # Consistent 1-decimal % formatting inside/above every segment (0 collisions!)
        axb.text(cov / 2.0, j, f"{cov:.1f}%", color="white", va="center", ha="center", fontweight="bold", fontsize=6.9, zorder=5)
        axb.text(yld + nofail / 2.0, j, f"{nofail:.1f}%", color=INK, va="center", ha="center", fontweight="bold", fontsize=6.4, zorder=5)
        axb.text(cov + miss / 2.0, j - bar_h / 2.0 - 0.06, f"{miss:.1f}%", color=C_SEC, va="bottom", ha="center", fontweight="bold", fontsize=5.6, zorder=6)

        # Individual 4-cell C_op dispersion strip cleanly below each bar (y = j + 0.36)
        c_vals = own_cells[own_cells["method"] == m]["cop_pct"].to_numpy(float)
        y_strip = j + 0.35
        axb.plot([c_vals.min(), c_vals.max()], [y_strip, y_strip], color=MUTED, lw=0.95, zorder=3)
        axb.scatter(c_vals, np.full_like(c_vals, y_strip), s=13, marker="o", fc="white", ec=INK, lw=0.75, zorder=5)

    axb.set_yticks(range(3))
    axb.set_yticklabels([DISP_LABELS[k] for k in METHODS], fontsize=6.5)
    axb.tick_params(axis="y", length=0)
    axb.spines["left"].set_visible(False)
    axb.set_xlim(0.0, 100.8)
    axb.set_xticks([0, 25, 50, 75, 100])
    axb.set_ylim(2.58, -0.58)
    axb.set_xlabel("Share of 121 prequalified late-life attempts (%)")
    axb.set_title("Operational outcomes (all attempts)", fontsize=7.8, fontweight="bold", pad=8.5)
    add_panel_label(axb, "b", dx_pt=-2.0, dy_pt=5.0)

    # Unified figure-bottom legend (zero overlap with x-axis labels)
    handles = [
        Patch(fc=C_HERO, ec="none", label="Covered (operational)"),
        Patch(fc=C_SEC, ec="white", lw=0.75, label="Missed interval"),
        Patch(fc="#EEF2F6", ec=MUTED, ls="--", lw=0.90, label="No interval (failed)"),
        Line2D([0], [0], marker="o", color=MUTED, lw=0.95, mfc="white", mec=INK, mew=0.75, ms=3.8, label="Per-cell coverage (4 cells)"),
        Line2D([0], [0], marker="D", color="none", mfc=C_SEC, mec=INK, mew=0.8, ms=5.0, label="Equal-cell mean (±1 seed SD)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.535, 0.014),
        ncol=5,
        fontsize=5.9,
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=0.80,
    )

    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            json_out=QADIR / "fig6_retraining.alignment.json",
            overlay_svg=QADIR / "fig6_retraining.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            exemptions=[{"panels": ["a", "b"], "checks": ["panel-width"], "reason": "intentional 1:1.32 width ratio"}],
            strict=True,
        )

    fig.savefig(FIGDIR / "fig6_retraining.pdf", dpi=600)
    fig.savefig(FIGDIR / "fig6_retraining.svg", dpi=600)
    fig.savefig(FIGDIR / "fig6_retraining.png", dpi=600)
    plt.close(fig)


def write_table(n: int, caption: str, fmt: str, rows: list[str], note: str) -> None:
    key = "retraining" if n == 25 else "late_life"
    content = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{tab:t" + str(n) + "_" + key + "}",
        r"\scriptsize\setlength{\tabcolsep}{2.8pt}\renewcommand{\arraystretch}{1.08}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + fmt + "}",
        r"\toprule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}\scriptsize",
        note,
        r"\end{minipage}",
        r"\end{table}",
    ]
    fname = f"t{n}_{key}.tex" if RELEASE else f"s8_{key}.tex"
    (TABDIR / fname).write_text("\n".join(content) + "\n", encoding="utf8")


def tables() -> None:
    # ── Table S25: Independent refits on common successful records + Panel B Oxford per-cell contrasts & J_c
    rows = [
        r"\multicolumn{9}{l}{\textbf{Panel A. Fleet-level accuracy and interval reliability on common successful test records}} \\",
        r"\addlinespace[1.5pt]",
        r"Regime & Noise & Method & Clean fit & Augmented fit & PICP & Min & MPIW & Winkler \\",
        r"\midrule",
    ]
    for ds, title in [("oxford", "Oxford 1 Hz"), ("thin", r"Oxford $15\times$"), ("calce", "CALCE")]:
        scope = "jump" if ds == "calce" else "eligible"
        for dose in (0, 5, 10):
            noise = "clean" if not dose else f"noise_{dose}mV"
            mlist = ["pava", "sg21", "sg301"] if ds == "oxford" else METHODS
            for i, m in enumerate(mlist):
                u = entry(ds, scope, "all", noise, m, v="clean")
                t = entry(ds, scope, "all", noise, m)
                assert t.used_total == u.used_total
                vals = [
                    title if not i and not dose else "",
                    str(dose) if not i else "",
                    LABELS[m],
                    *[f"{r.rmse_pp_mean:.3f} $\\pm$ {r.rmse_pp_std:.3f}" for r in (u, t)],
                    f"{t.picp_pct_mean:.2f}",
                    f"{t.min_cell_picp_pct:.2f}",
                    f"{t.mpiw_pp_mean:.3f}",
                    f"{t.winkler_pp_mean:.3f}",
                ]
                rows.append(" & ".join(vals) + r" \\")
            rows.append(r"\addlinespace[2.5pt]")
        rows.append(r"\midrule")

    # Panel B: Oxford refitted per-cell paired contrasts & decimation interaction J_c (augmented + quality)
    rows.extend([
        r"\multicolumn{9}{l}{\textbf{Panel B. Oxford noise-augmented refit cell-level paired contrasts ($D_c = \mathrm{RMSE}_{c,\mathrm{PAVA}} - \mathrm{RMSE}_{c,\mathrm{SG}}$) and decimation interaction ($J_c = D_{c,15\times} - D_{c,1\times}$)}} \\",
        r"\addlinespace[1.5pt]",
        r"Noise & \multicolumn{2}{l}{Contrast (paired RMSE, pp)} & Mean (pp) & Min--Max (pp) & \multicolumn{2}{c}{95\% Cell-Boot. CI} & \multicolumn{2}{c}{Cell count} \\",
        r"\midrule",
    ])
    rng = np.random.default_rng(42)
    for dose in (5, 10):
        cond = f"noise_{dose}mV"
        ox1 = C[(C.dataset == "oxford") & (C.cohort == "eligible") & (C.stage == "all") & (C.support == "paired") & (C.condition == cond) & (C.variant == "augmented") & (C.calibration == "quality")].pivot(index="cell", columns="method", values="rmse_pp")
        ox15 = C[(C.dataset == "thin") & (C.cohort == "eligible") & (C.stage == "all") & (C.support == "paired") & (C.condition == cond) & (C.variant == "augmented") & (C.calibration == "quality")].pivot(index="cell", columns="method", values="rmse_pp")
        d1 = ox1["pava"] - ox1["sg21"]
        d301 = ox1["pava"] - ox1["sg301"]
        d15 = ox15["pava"] - ox15["sg21"]
        jc = d15 - d1
        specs = [
            ("1 Hz: PAVA $-$ SG-21 ($D_{c,1\\times}$)", d1, f"{int((d1 < 0).sum())}/8 PAVA lower"),
            ("1 Hz: PAVA $-$ SG-301", d301, f"{int((d301 > 0).sum())}/8 SG-301 lower"),
            ("15$\\times$: PAVA $-$ SG-21 ($D_{c,15\\times}$)", d15, f"{int((d15 > 0).sum())}/8 SG-21 lower"),
            ("Interaction $J_c = D_{c,15\\times} - D_{c,1\\times}$", jc, f"{int((jc > 0).sum())}/8 positive"),
        ]
        for idx_s, (slbl, ser, cnt_txt) in enumerate(specs):
            arr = ser.to_numpy(float)
            boots = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(10000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(
                f"{str(dose) + ' mV' if idx_s == 0 else ''} & \\multicolumn{{2}}{{l}}{{{slbl}}} & "
                f"{arr.mean():+.3f} & [{arr.min():+.3f}, {arr.max():+.3f}] & "
                f"\\multicolumn{{2}}{{c}}{{[{lo:+.3f}, {hi:+.3f}]}} & \\multicolumn{{2}}{{c}}{{{cnt_txt}}} \\\\"
            )
        if dose == 5:
            rows.append(r"\addlinespace[2.5pt]")

    write_table(
        25,
        r"Independent reconstruction-specific refits on common successful test records (Panel~A; clean vs.\ noise-augmented RMSE, with augmented quality-grouped CQR-r interval metrics) and Oxford cell-level paired contrasts and decimation interaction statistics (Panel~B).",
        "lllr rrrrr",
        rows,
        r"Noise is added Gaussian SD in mV. Panel~A reports 3-seed mean $\pm$ sample SD for RMSE (SOH pp); PICP and minimum cell PICP are percentages; MPIW and Winkler are in pp. Intersections are formed separately within each regime, cell, and draw (517 Oxford records at both sampling rates, 200 epochs; 2,401 CALCE Jump-QC test records trained on the 2,308-record common clean pool, 250 epochs). A 300 s SG span corresponds to SG-301 at 1 Hz, SG-21 after $15\times$ decimation, and SG-11 on 30 s CALCE. Panel~B confirms that although $J_c > 0$ on 8/8 Oxford cells after noise-augmented refitting, refitting shrinks the $15\times$ PAVA--SG-21 RMSE gap by $>95\%$ ($+0.411 \to +0.019$ pp at 5 mV; $+0.541 \to +0.017$ pp at 10 mV, where PAVA surpasses SG-21 in PICP, Min PICP, and Winkler).",
    )

    # ── Table S26: Late-life CALCE refits (Protocol-QC N=121 + Jump-QC N=120, Paired Winkler, Panel B with MPIW, Panel C with |J_c|, Panel D SG boundary & dual-window)
    rows = [
        r"\multicolumn{11}{l}{\textbf{Panel A. Late-life accuracy and operational coverage (augmented training + quality-grouped CQR-r)}} \\",
        r"Cohort ($N$) & Noise & Method & $|J|$ & Paired RMSE & Paired Wink. & Own RMSE & Yield & Own PICP & Own MPIW & $C_{\mathrm{op}}$ \\",
        r"\midrule",
    ]
    for coh, clbl in [("protocol", "Protocol-QC (121)"), ("jump", "Jump-QC (120)")]:
        for idx_n, (noise, tag) in enumerate([("clean", "0"), ("noise_5mV", "5"), ("noise_10mV", "10")]):
            for i, m in enumerate(METHODS):
                r = late(m, "own", noise, co=coh)
                w = late(m, "paired", noise, co=coh)
                rows.append(
                    " & ".join([
                        clbl if (idx_n == 0 and i == 0) else "",
                        tag if i == 0 else "",
                        LABELS[m],
                        f"{w.used_total:.1f}" if i == 0 else "",
                        f"{w.rmse_pp_mean:.3f}",
                        f"{w.winkler_pp_mean:.3f}",
                        f"{r.rmse_pp_mean:.3f}",
                        f"{r.yield_pct_mean:.2f}",
                        f"{r.picp_pct_mean:.2f}",
                        f"{r.mpiw_pp_mean:.3f}",
                        f"{r.cop_pct_mean:.2f}",
                    ]) + r" \\"
                )
            rows.append(r"\addlinespace[2pt]")
        if coh == "protocol":
            rows.append(r"\midrule")

    rows.extend([
        r"\midrule",
        r"\multicolumn{11}{l}{\textbf{Panel B. Protocol-QC ($N=121$) operational coverage $C_{\mathrm{op}}$ (\%) and interval width (Own MPIW, pp) across training and calibration}} \\",
        r"Training & \multicolumn{2}{l}{Calibration} & \multicolumn{2}{c}{5 mV: PAVA} & \multicolumn{2}{c}{5 mV: SG-11} & \multicolumn{2}{c}{5 mV: SG-21} & \multicolumn{2}{c}{10 mV: PAVA / SG-21} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r" & \multicolumn{2}{l}{} & $C_{\mathrm{op}}$ & MPIW & $C_{\mathrm{op}}$ & MPIW & $C_{\mathrm{op}}$ & MPIW & $C_{\mathrm{op}}$ (P / S21) & MPIW (P / S21) \\",
    ])
    for v in ("clean", "augmented"):
        for k, lab in [("QR", "QR"), ("normalized", "Clean CQR-r"), ("mixed", "Mixed CQR-r"), ("quality", "Quality-grouped")]:
            p5 = late("pava", "own", "noise_5mV", v, k)
            s11_5 = late("sg11", "own", "noise_5mV", v, k)
            s21_5 = late("sg21", "own", "noise_5mV", v, k)
            p10 = late("pava", "own", "noise_10mV", v, k)
            s21_10 = late("sg21", "own", "noise_10mV", v, k)
            rows.append(
                f"{v.capitalize() if k == 'QR' else ''} & \\multicolumn{{2}}{{l}}{{{lab}}} & "
                f"{p5.cop_pct_mean:.2f} & {p5.mpiw_pp_mean:.2f} & "
                f"{s11_5.cop_pct_mean:.2f} & {s11_5.mpiw_pp_mean:.2f} & "
                f"{s21_5.cop_pct_mean:.2f} & {s21_5.mpiw_pp_mean:.2f} & "
                f"{p10.cop_pct_mean:.2f} / {s21_10.cop_pct_mean:.2f} & {p10.mpiw_pp_mean:.2f} / {s21_10.mpiw_pp_mean:.2f} \\\\"
            )
        rows.append(r"\addlinespace[2pt]")

    rows.extend([
        r"\midrule",
        r"\multicolumn{11}{l}{\textbf{Panel C. Cell-level Protocol-QC ($N=121$) outcomes at 5 mV (augmented + quality-grouped CQR-r)}} \\",
        r"Cell & $N$ & Mean $|J_c|$ & \multicolumn{3}{c}{Paired RMSE (pp)} & \multicolumn{3}{c}{Own $C_{\mathrm{op}}$ (\%)} & $\Delta C_{\mathrm{op}}$ & Own Wink. \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
        r" & & (common) & PAVA & SG-11 & SG-21 & PAVA & SG-11 & SG-21 & (P$-$S21) & (P / S21) \\",
    ])
    data = C.query(
        "dataset=='calce' and cohort=='protocol' and stage=='lt80' and calibration=='quality' "
        "and variant=='augmented' and condition=='noise_5mV'"
    )
    for cell, g in data.groupby("cell"):
        o = g[g.support == "own"].set_index("method")
        p = g[g.support == "paired"].set_index("method")
        h = o["cop_pct"]
        cell_tex = cell.replace("_", r"\_")
        rows.append(
            f"{cell_tex} & {int(o.attempts.iloc[0])} & {p.loc['pava', 'used']:.1f} & "
            + " & ".join(f"{p.loc[m, 'rmse_pp']:.3f}" for m in METHODS)
            + " & "
            + " & ".join(f"{h[m]:.2f}" for m in METHODS)
            + f" & {h['pava'] - h['sg21']:+.2f} & {o.loc['pava', 'winkler_pp']:.2f} / {o.loc['sg21', 'winkler_pp']:.2f} \\\\"
        )

    # Panel D: SG boundary-mode & dual-window fallback yield audit on the 121 late-life Protocol-QC records
    sg_csv = RA / "sg_boundary_and_dual_window_late_life.csv"
    if sg_csv.exists():
        sg_df = pd.read_csv(sg_csv)
        rows.extend([
            r"\midrule",
            r"\multicolumn{11}{l}{\textbf{Panel D. SG boundary-mode sensitivity and dual-window ($[3.80, 4.10]$ V fallback) extraction yield on 121 late-life Protocol-QC records}} \\",
            r"\multicolumn{3}{l}{Method (boundary mode)} & \multicolumn{2}{c}{0 mV Yield (\%)} & \multicolumn{2}{c}{5 mV Yield (\%)} & \multicolumn{2}{c}{10 mV Yield (\%)} & \multicolumn{2}{c}{Dual-window yield} \\",
            r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
            r"\multicolumn{3}{l}{} & \multicolumn{2}{c}{Lower $[3.7,4.0]$ V} & \multicolumn{2}{c}{Lower $[3.7,4.0]$ V} & \multicolumn{2}{c}{Lower $[3.7,4.0]$ V} & \multicolumn{2}{c}{All doses (0--10 mV)} \\",
        ])
        for mlbl in ["PAVA", "SG-11 (interp)", "SG-21 (interp, default)", "SG-21 (nearest)", "SG-21 (mirror)"]:
            sub_m = sg_df[sg_df["method"] == mlbl].set_index("dose")
            rows.append(
                f"\\multicolumn{{3}}{{l}}{{{mlbl}}} & "
                f"\\multicolumn{{2}}{{c}}{{{sub_m.loc['0 mV', 'lower_yield_pct']:.2f}}} & "
                f"\\multicolumn{{2}}{{c}}{{{sub_m.loc['5 mV', 'lower_yield_pct']:.2f}}} & "
                f"\\multicolumn{{2}}{{c}}{{{sub_m.loc['10 mV', 'lower_yield_pct']:.2f}}} & "
                f"\\multicolumn{{2}}{{c}}{{100.00\\% (all 121 rescued)}} \\\\"
            )

    write_table(
        26,
        r"Late-life ($\mathrm{SOH}<80\%$) CALCE refitted results comparing Protocol-QC ($N=121$) and Jump-QC ($N=120$, removing the single unscreened $>8\;\mathrm{pp}$ jump cycle on \texttt{CS2\_38}) (Panel~A), operational coverage paired with interval width across training and calibration regimes (Panel~B), cell-level 5 mV outcomes with common-intersection counts $|J_c|$ (Panel~C), and SG boundary-mode / dual-window fallback extraction yield (Panel~D).",
        "lllrrrrrrrr",
        rows,
        r"Noise is in mV. $|J|$ denotes the mean total common successful records across the four cells per draw. Paired RMSE and Paired Winkler use the intersection of all three methods' successes; Own metrics use each method's own successful subset. Yield, PICP, and $C_{\mathrm{op}}$ are equal-cell percentages; RMSE, MPIW, and Winkler are in pp. In Panel~B, Clean + Quality-grouped CQR-r attains higher unpenalized $C_{\mathrm{op}}$ than Augmented + Quality-grouped only by inflating late-life MPIW to $17.33$--$18.85$ pp ($3.0$--$3.3\times$ wider than augmented $5.19$--$6.31$ pp). In Panel~D, SciPy's default cubic polynomial edge fitting (\texttt{mode='interp'}) yields the highest lower-window availability among standard SG boundary modes (\texttt{nearest} drops 5 mV yield to $7.44\%$, \texttt{mirror} to $0.32\%$; across all 2,401 clean Jump-QC records, SG-21 fails on 93, 245, and 907 records under \texttt{interp}, \texttt{nearest}, and \texttt{mirror}, respectively), whereas dual-window fallback to $[3.80, 4.10]$ V rescues $100\%$ of lower-boundary rejections.",
    )


if __name__ == "__main__":
    figure()
    tables()
    print("Generated fig6_retraining and extended tables t25-t26.")
