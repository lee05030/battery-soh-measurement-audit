"""Generate multi-panel analytical figures (five composite plots)
with colorblind-safe (Okabe-Ito / Paul Tol) and grayscale-distinguishable encoding.

Visual encoding conventions:
- Zero red-green pairs; every series uses a redundant 4-channel signature:
  * Isotonic (PAVA) / Augmented: Deep Navy (#004488) | solid line | filled triangle
  * Savitzky-Golay (21-pt) / Secondary: Vermilion (#D55E00) | dashed line | filled square
  * Physical-span SG / Anti-aliased: Paul Tol Purple (#AA3377) | dash-dot | filled diamond
  * Voltage sorting / Baseline: Cool Slate (#52606D) | dotted line | hollow circle
- Generated directly from evidence/*.csv, control_audits/*.csv, and data/real_curves.npz.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None
    print("Optional alignment helper unavailable. Inspect rendered panels manually.")

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
EXP03_REV = ROOT / "evidence"
REV_AUD = ROOT / "control_audits"
REAL_DATA = ROOT / "data" / "real_curves.npz"
OUT_DIR = ROOT / "outputs" / "figures"
QA_DIR = ROOT / "outputs" / "qa"
OUT_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)

# ── Verified CVD-safe (Deuteranopia / Protanopia / Tritanopia) & Grayscale-safe Palette ──
INK = "#1A222A"        # deep charcoal text
GRAPHITE = "#2B3440"   # reference lines / dividers
SLATE = "#52606D"      # voltage sorting / neutral baseline (paired with dotted + hollow)
MUTED = "#64748B"      # secondary captions / subtle connectors
SPINE = "#475569"      # crisp minimalist axes
HAIRLINE = "#CBD5E1"   # light guide lines
REF_FILL = "#E2E8F0"   # clean reference silhouette fill

C_HERO = "#004488"     # Paul Tol High-Contrast Deep Navy (L=0.06): PAVA / Augmented / Oxford
C_SEC = "#D55E00"      # Okabe-Ito Warm Vermilion (L=0.22): SG 21-pt / 10 mV / CALCE / Penalty
C_TERT = "#AA3377"     # Paul Tol Vibrant Purple (L=0.14): Physical-span SG / Anti-aliased
C_SKY = "#56B4E9"      # Okabe-Ito Sky Blue (L=0.41): architecture accent / light shading
C_BASE = "#52606D"     # Cool Slate (L=0.12): Voltage sorting (always dotted + hollow circle)

BG_CARD = "#F8FAFC"
BG_HERO = "#EEF4FA"    # ultra-pale navy tint
BG_SEC = "#FDF3EC"     # ultra-pale vermilion tint
BG_BAND = "#F1F5F9"    # neutral pale gray stress / target highlight

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7.4,
    "axes.titlesize": 7.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "legend.fontsize": 6.7,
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


def add_panel_label(ax, letter: str, dx_pt: float = -2.0, dy_pt: float = 4.5) -> None:
    """Place a Nature-style bold lowercase panel label at a fixed physical offset."""
    trans = offset_copy(ax.transAxes, fig=ax.figure, x=dx_pt, y=dy_pt, units="points")
    ax.text(
        0.0, 1.0, letter,
        transform=trans,
        fontsize=8.5,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )


def export_figure(
    fig: mpl.figure.Figure,
    stem: str,
    *,
    is_multipanel: bool = True,
    require_labels: bool = True,
    exemptions: list[dict] | None = None,
) -> None:
    """Run render-time alignment gate and export editable PDF, SVG, and 600-DPI PNG."""
    if is_multipanel and require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            json_out=QA_DIR / f"{stem}.alignment.json",
            overlay_svg=QA_DIR / f"{stem}.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=require_labels,
            exemptions=exemptions or [],
            strict=True,
        )
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.svg")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600)
    plt.close(fig)


def build_fig1_framework() -> None:
    """Fig. 1: CVD-safe, calibrated data-embedded measurement-chain framework."""
    rc = np.load(REAL_DATA)

    fig = plt.figure(figsize=(7.08, 3.95))
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0.0, 100.0)
    ax_bg.set_ylim(0.0, 56.0)
    ax_bg.axis("off")

    def card(x, y, w, h, accent, num_tag, title, subtitle):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.2,rounding_size=1.1",
            linewidth=0.75, edgecolor="#CBD5E1", facecolor=BG_CARD, zorder=1,
        )
        ax_bg.add_patch(box)
        bar = Rectangle((x + 0.6, y + h - 0.85), w - 1.2, 0.75, facecolor=accent, edgecolor="none", zorder=2)
        ax_bg.add_patch(bar)
        ax_bg.text(
            x + 1.0, y + h - 2.6, num_tag,
            fontsize=6.3, fontweight="bold", color=accent, ha="left", va="center", zorder=3,
        )
        ax_bg.text(
            x + 1.0, y + h - 5.1, title,
            fontsize=7.3, fontweight="bold", color=INK, ha="left", va="center", zorder=3,
        )
        ax_bg.text(
            x + w / 2, y + 2.3, subtitle,
            fontsize=5.9, color=MUTED, ha="center", va="center", zorder=3,
        )

    def arrow(x0, y0, x1, y1, color=SPINE, ls="-"):
        arr = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>", mutation_scale=9.5,
            linewidth=1.05, linestyle=ls, color=color, zorder=4,
        )
        ax_bg.add_patch(arr)

    cy, ch = 17.2, 37.0
    cw = 22.3
    cxs = [1.2, 26.3, 51.4, 76.5]

    card(
        cxs[0], cy, cw, ch, C_HERO, "STAGE 1", "Raw CC Acquisition",
        "V noise 1–10 mV · ±bias · ADC · I error\nOxford (~2,977 pts) vs. CALCE (~201 pts)",
    )
    card(
        cxs[1], cy, cw, ch, C_SEC, "STAGE 2", "Curve Reconstruction",
        "Sort · SG (21-pt & matched) · PAVA\nResample [3.70, 4.00] V → ΔQ, dQ/dV",
    )
    card(
        cxs[2], cy, cw, ch, C_HERO, "STAGE 3", "LightTCN Ensemble",
        "38.5K params/net · K inner-LOCO nets\nFrozen vs. clean-retrained vs. augmented",
    )
    card(
        cxs[3], cy, cw, ch, C_SEC, "STAGE 4", "Conformal Intervals",
        "Out-of-fold inner-LOCO calibration\nQR · Clean · Mixed · Grouped CQR-r",
    )

    for i in range(3):
        arrow(cxs[i] + cw + 0.4, cy + ch * 0.52, cxs[i + 1] - 0.4, cy + ch * 0.52)

    # ── MINI-PLOT 1: Zoomed [3.795, 3.865] V segment with calibrated 1 Hz relative time (s)
    ax1 = fig.add_axes([0.064, 0.452, 0.156, 0.346])
    ax1.set_facecolor("white")
    t_ox = rc["ox_t"]
    v_cl = rc["ox_v_clean"]
    v_ns = rc["ox_v_noisy"]
    m_zoom = (v_cl >= 3.795) & (v_cl <= 3.865)
    t0, t1 = float(t_ox[m_zoom].min()), float(t_ox[m_zoom].max())
    span_s = float(m_zoom.sum() - 1)  # 1.000 s exact native Oxford sampling (661 s)
    t_rel = (t_ox[m_zoom] - t0) / (t1 - t0) * span_s
    ax1.scatter(t_rel[::2], v_ns[m_zoom][::2], s=3.0, color=C_SEC, alpha=0.42, linewidths=0, zorder=2)
    ax1.plot(t_rel, v_cl[m_zoom], color=INK, lw=1.15, ls="-.", zorder=3)
    t15, v15 = rc["ox_t15"], rc["ox_v15_noisy"]
    m15 = (t15 >= t0) & (t15 <= t1)
    t15_rel = (t15[m15] - t0) / (t1 - t0) * span_s
    ax1.scatter(t15_rel, v15[m15], s=14, marker="s", facecolors="white", edgecolors=C_HERO, linewidths=0.85, zorder=4)
    ax1.set_xlim(0.0, span_s)
    ax1.set_ylim(3.782, 3.880)
    ax1.set_yticks([3.80, 3.84, 3.88])
    ax1.set_xticks([0, 300, 600])
    ax1.set_ylabel("V (V)", fontsize=5.9, labelpad=1.0)
    ax1.set_xlabel("Rel. time (s)", fontsize=5.8, labelpad=1.5)
    ax1.tick_params(labelsize=5.5, length=2.0, pad=1.2)
    ax1.text(0.04, 0.91, "5 mV pts", transform=ax1.transAxes, fontsize=5.4, color=C_SEC, fontweight="bold")
    ax1.text(0.96, 0.08, "□ 15× sparse", transform=ax1.transAxes, fontsize=5.4, color=C_HERO, fontweight="bold", ha="right")

    # ── MINI-PLOT 2: 3 NON-OVERLAPPING stacked ridgeline lanes + calibrated 2 Ah/V scale bar
    ax2 = fig.add_axes([0.312, 0.452, 0.160, 0.346])
    ax2.set_facecolor("white")
    vg = rc["ox_ref"][2]
    ic_ref = rc["ox_ref"][1]
    lane_specs = [
        (6.4, rc["ox_nat_iso"][1], C_HERO, "-", 1.15, "PAVA"),
        (3.2, rc["ox_nat_sg"][1], C_SEC, "--", 1.05, "SG"),
        (0.0, rc["ox_nat_sort"][1], C_BASE, ":", 0.95, "Sort"),
    ]
    for y0, ic_cur, col, ls, lw, lbl in lane_specs:
        ax2.axhline(y0, color=HAIRLINE, lw=0.5, zorder=1)
        ax2.fill_between(vg, y0, y0 + ic_ref, color=REF_FILL, lw=0, zorder=1)
        ax2.plot(vg, y0 + ic_cur, color=col, ls=ls, lw=lw, zorder=3)
        ax2.text(3.705, y0 + 2.55, lbl, fontsize=5.4, fontweight="bold", color=col, ha="left", va="center", zorder=4)
    # Calibrated vertical scale bar (2 Ah/V) cleanly clear of PAVA gray reference silhouette
    ax2.plot([3.988, 3.988], [8.55, 10.55], color=INK, lw=1.1, zorder=5)
    ax2.text(3.978, 9.55, "2\nAh/V", fontsize=5.2, color=INK, ha="right", va="center", linespacing=1.05, zorder=5)
    ax2.set_xlim(3.70, 4.00)
    ax2.set_ylim(-0.35, 10.85)
    ax2.set_yticks([])
    ax2.set_xticks([3.7, 3.85, 4.0])
    ax2.set_ylabel("Offset dQ/dV", fontsize=5.9, labelpad=2.0)
    ax2.set_xlabel("V (V)", fontsize=5.8, labelpad=1.5)
    ax2.tick_params(labelsize=5.5, length=2.0, pad=1.2)

    # ── ARCHITECTURE 3: Dilated LightTCN schematic (CVD-safe Navy + Sky Blue)
    ax3 = fig.add_axes([0.523, 0.438, 0.205, 0.375])
    ax3.set_xlim(0.0, 10.6)
    ax3.set_ylim(0.0, 10.0)
    ax3.axis("off")
    ax3.add_patch(FancyBboxPatch((0.15, 2.2), 1.65, 5.6, boxstyle="round,pad=0.08,rounding_size=0.3",
                                 fc="#E2E8F0", ec=SPINE, lw=0.7))
    ax3.text(0.975, 5.0, "3×100\nInput", ha="center", va="center", fontsize=5.5, fontweight="bold", color=INK)
    dil_cols = [C_SKY, "#2B6CB0", C_HERO]
    for k, (dx, dl, col) in enumerate([(2.35, "d=1", dil_cols[0]), (4.05, "d=2", dil_cols[1]), (5.75, "d=4", dil_cols[2])]):
        ax3.add_patch(FancyBboxPatch((dx, 2.6 - 0.15 * k), 1.2, 4.8 + 0.3 * k,
                                     boxstyle="round,pad=0.06,rounding_size=0.25",
                                     fc=col, ec="white", lw=0.6))
        ax3.text(dx + 0.60, 5.0, f"TCN\n{dl}", ha="center", va="center",
                 fontsize=5.4, fontweight="bold", color="white" if k > 0 else INK)
    for xa, xb in [(1.90, 2.30), (3.62, 4.00), (5.32, 5.70), (7.02, 7.55)]:
        ax3.annotate("", xy=(xb, 5.0), xytext=(xa, 5.0),
                     arrowprops=dict(arrowstyle="-|>", color=SPINE, lw=0.75, shrinkA=0, shrinkB=0))
    for yq, qtxt, qc in [(7.6, "q(0.975)", C_HERO), (5.0, "q(0.50)", GRAPHITE), (2.4, "q(0.025)", C_HERO)]:
        ax3.add_patch(FancyBboxPatch((7.65, yq - 0.85), 2.75, 1.7,
                                     boxstyle="round,pad=0.06,rounding_size=0.25",
                                     fc=BG_HERO if qc == C_HERO else "#F1F5F9", ec=qc, lw=0.7))
        ax3.text(9.025, yq, qtxt, ha="center", va="center", fontsize=5.4, fontweight="bold", color=qc)
    ax3.text(5.3, 0.5, "Pinball loss + Cross-conformal", ha="center", va="center", fontsize=5.6, color=MUTED)

    # ── MINI-PLOT 4: NON-OVERLAPPING 2-track residual PI with numeric ticks & cycle index
    ax4 = fig.add_axes([0.816, 0.452, 0.158, 0.346])
    ax4.set_facecolor("white")
    x4 = rc["ox_froz_sort_x"]
    y4 = rc["ox_froz_sort_y"]
    off_top, off_bot = 3.0, -2.5
    iso_lo = rc["ox_froz_iso_lo"] - y4 + off_top
    iso_hi = rc["ox_froz_iso_hi"] - y4 + off_top
    iso_md = rc["ox_froz_iso_mid"] - y4 + off_top
    srt_lo = rc["ox_froz_sort_lo"] - y4 + off_bot
    srt_hi = rc["ox_froz_sort_hi"] - y4 + off_bot
    srt_md = rc["ox_froz_sort_mid"] - y4 + off_bot

    ax4.axhline(off_top, color=INK, lw=0.75, ls="--", zorder=2)
    ax4.fill_between(x4, iso_lo, iso_hi, color=C_HERO, alpha=0.25, lw=0, zorder=3)
    ax4.plot(x4, iso_md, color=C_HERO, lw=0.95, zorder=4)

    ax4.axhline(0.0, color=HAIRLINE, lw=0.65, zorder=1)

    ax4.axhline(off_bot, color=INK, lw=0.75, ls="--", zorder=2)
    ax4.fill_between(x4, srt_lo, srt_hi, facecolor=BG_SEC, edgecolor=C_SEC, hatch="///", alpha=0.85, lw=0.45, zorder=3)
    ax4.plot(x4, srt_md, color=C_SEC, lw=0.85, ls=":", zorder=4)

    ax4.set_xlim(1, len(x4))
    ax4.set_ylim(-9.4, 6.4)
    ax4.set_yticks([off_bot - 3.0, off_bot, off_top, off_top + 3.0])
    ax4.set_yticklabels(["−3", "0", "0", "+3"], fontsize=5.4)
    ax4.set_xticks([1, 25, 45])
    ax4.set_ylabel(r"Residual $\hat{y}-y_{\mathrm{ref}}$ (pp)", fontsize=7.2, labelpad=1.0)
    ax4.set_xlabel("Cycle index", fontsize=5.8, labelpad=1.5)
    ax4.tick_params(labelsize=5.4, length=2.0, pad=1.2)
    ax4.text(0.05, 0.89, "PAVA (5 mV): covers 0", transform=ax4.transAxes, fontsize=5.1, color=C_HERO, fontweight="bold")
    ax4.text(0.05, 0.03, "Sort (5 mV): misses 0", transform=ax4.transAxes, fontsize=5.1, color=C_SEC, fontweight="bold")

    # ── Bottom metrological-boundaries strip (3 slim subtle cards)
    by, bh = 1.5, 11.2
    bw = 31.2
    bxs = [1.2, 34.4, 67.6]
    bottom_items = [
        (bxs[0], C_SEC, "A. Measurability & Reference Audit",
         "Pre-discharge counter (+0.83 pp, integral-verified)\nDual-window routing · Post-CV Protocol-QC vs. Jump-QC"),
        (bxs[1], C_HERO, "B. Leak-Free Aggregation & Controls",
         "Equal-cell scoring · 5 paired draws · 3 seeds\nPhysical-span SG · Block-avg. · Matched refits"),
        (bxs[2], C_BASE, "C. Error Sensitivity & Boundaries",
         "Current gain, shared-shunt & DC bias limits\nLate-life operational coverage · 0.5C transfer"),
    ]
    for bx, col, btitle, bsub in bottom_items:
        ax_bg.add_patch(FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.18,rounding_size=0.9",
            linewidth=0.7, edgecolor="#CBD5E1", facecolor="white", zorder=1,
        ))
        ax_bg.add_patch(Rectangle((bx + 0.5, by + bh - 0.65), bw - 1.0, 0.55, facecolor=col, edgecolor="none", zorder=2))
        ax_bg.text(bx + 1.2, by + bh - 2.6, btitle, fontsize=6.5, fontweight="bold", color=INK, ha="left", va="center", zorder=3)
        ax_bg.text(bx + 1.2, by + 3.4, bsub, fontsize=5.8, color=MUTED, ha="left", va="center", zorder=3)

    arrow(cxs[0] + cw * 0.5, cy - 0.3, bxs[0] + bw * 0.38, by + bh + 0.35, color=C_SEC, ls="--")
    arrow(cxs[1] + cw * 0.9, cy - 0.3, bxs[1] + bw * 0.50, by + bh + 0.35, color=C_HERO, ls="--")
    arrow(cxs[3] + cw * 0.5, cy - 0.3, bxs[2] + bw * 0.62, by + bh + 0.35, color=C_BASE, ls="--")

    export_figure(fig, "fig1_framework", is_multipanel=False)


def build_fig2_propagation() -> None:
    """Fig. 2: Signal-to-interval propagation across 3 sampling regimes (4 x 3 grid)
    with explicit physical vertical scale bars in ridgeline IC panels (a-c).
    """
    rc = np.load(REAL_DATA)
    ms = pd.read_csv(EVIDENCE / "main_selection.csv")
    ar = pd.read_csv(EVIDENCE / "all_results.csv")
    df = ms[ms["panel"] == "F2"][["id"]].merge(ar, on="id", how="left")

    regimes = [
        ("oxford", 1, "Oxford native (~2,977 pts)", "ox_ref", "ox_nat"),
        ("oxford", 15, "Oxford 15× decimated (~199 pts)", "ox_ref", "ox_dec"),
        ("calce", 1, "CALCE native (~201 pts)", "cal_ref", "cal_nat"),
    ]
    conds = ["clean", "noise_1mV", "noise_2mV", "noise_5mV", "noise_10mV"]
    x_pos = np.arange(len(conds))
    x_labels = ["0", "1", "2", "5", "10"]

    methods = [
        ("sort", "Voltage sorting", C_BASE, "o", ":", "white", 1.15, 4.6, 1.35),
        ("sg", "Savitzky–Golay (21-pt)", C_SEC, "s", "--", C_SEC, 0.55, 4.4, 1.50),
        ("iso", "Isotonic (PAVA)", C_HERO, "^", "-", C_HERO, 0.55, 5.0, 1.65),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(7.08, 6.85), gridspec_kw={"height_ratios": [1.45, 1.0, 1.0, 1.0]})
    fig.subplots_adjust(left=0.098, right=0.985, top=0.925, bottom=0.10, wspace=0.18, hspace=0.32)

    letters = [chr(ord("a") + i) for i in range(12)]

    # ── ROW 0 (a, b, c): NON-OVERLAPPING VERTICALLY OFFSET RIDGELINE IC TRACKS ──
    for c_i, (ds, stride, col_title, ref_key, pref) in enumerate(regimes):
        ax = axes[0, c_i]
        v_grid = rc[ref_key][2]
        ic_ref = rc[ref_key][1]
        sub5 = df[(df["dataset"] == ds) & (df["stride"] == stride) & (df["condition"] == "noise_5mV")].set_index("method")

        step = 3.55 if ds == "oxford" else 7.10
        offsets = [2.0 * step, 1.0 * step, 0.0]
        track_defs = [
            (offsets[0], "iso", rc[f"{pref}_iso"][1], C_HERO, "-", 1.35, "PAVA"),
            (offsets[1], "sg", rc[f"{pref}_sg"][1], C_SEC, "--", 1.25, "SG"),
            (offsets[2], "sort", rc[f"{pref}_sort"][1], C_BASE, ":", 1.15, "Sort"),
        ]

        for y0, m_key, ic_cur, col, ls, lw, short_lbl in track_defs:
            ax.axhline(y0, color=HAIRLINE, lw=0.6, zorder=1)
            ax.fill_between(v_grid, y0, y0 + ic_ref, color=REF_FILL, lw=0, zorder=1)
            ax.plot(v_grid, y0 + ic_ref, color="#94A3B8", lw=0.65, zorder=2)
            ax.plot(v_grid, y0 + ic_cur, color=col, ls=ls, lw=lw, zorder=4)
            mae_val = float(sub5.loc[m_key, "ic_mae"])
            ax.text(
                3.704, y0 + 0.80 * step, f"{short_lbl}: {mae_val:.3f}",
                fontsize=5.6, fontweight="bold", color=col, ha="left", va="center", zorder=5,
            )

        # Calibrated vertical scale bar in open top-right corner of PAVA lane
        if c_i in (0, 2):
            bar_h = 2.0 if ds == "oxford" else 4.0
            y_top = offsets[0] + 1.15 * step
            ax.plot([3.992, 3.992], [y_top - bar_h, y_top], color=INK, lw=1.15, zorder=6)
            ax.text(
                3.984, y_top - 0.5 * bar_h, f"{int(bar_h)} Ah/V",
                fontsize=5.3, fontweight="bold", color=INK, ha="right", va="center", zorder=6,
            )

        ax.set_xlim(3.70, 4.00)
        ax.set_xticks([3.70, 3.85, 4.00])
        ax.set_ylim(-0.22 * step, 3.24 * step)
        ax.set_yticks([offsets[2] + 0.35 * step, offsets[1] + 0.35 * step, offsets[0] + 0.35 * step])
        if c_i == 0:
            ax.set_yticklabels(["Sort", "SG", "PAVA"], fontsize=6.4, fontweight="bold")
            ax.set_ylabel("5 mV dQ/dV (offset)", labelpad=3.0)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Voltage (V)", labelpad=2.0)
        ax.set_title(col_title, fontsize=7.8, fontweight="bold", pad=13.5, loc="center")
        add_panel_label(ax, letters[c_i], dx_pt=-2.0, dy_pt=3.0)

    # ── ROWS 1-3 (d-l): TRIPLE-ENCODED RIBBON TRENDS ──
    rows_spec = [
        (1, "rmse_pp", "rmse_pp_sd", "SOH RMSE (pp)", (0.0, 4.25), [0, 1, 2, 3, 4]),
        (2, "picp_pct", "picp_pct_sd", "PICP (%)", (0.0, 108.0), [0, 25, 50, 75, 100]),
        (3, "winkler_pp", "winkler_pp_sd", "Winkler score (pp)", (-2.0, 99.0), [0, 25, 50, 75]),
    ]

    for r_i, col_y, col_sd, ylabel, ylim, yticks in rows_spec:
        for c_i, (ds, stride, _, _, _) in enumerate(regimes):
            ax = axes[r_i, c_i]
            sub = df[(df["dataset"] == ds) & (df["stride"] == stride)]

            ax.axvspan(2.68, 3.32, color=BG_BAND, zorder=0)
            if col_y == "picp_pct":
                ax.axhspan(93.0, 97.0, color="#E2E8F0", alpha=0.55, zorder=0)
                ax.axhline(95.0, color=INK, linestyle="-.", linewidth=0.80, alpha=0.75, zorder=1)

            for m_key, m_label, color, marker, ls, mfc, mew, ms, lw in methods:
                msub = sub[sub["method"] == m_key].set_index("condition").loc[conds]
                y = msub[col_y].to_numpy(dtype=float)
                sd = msub[col_sd].fillna(0.0).to_numpy(dtype=float)
                ax.fill_between(x_pos, y - sd, y + sd, color=color, alpha=0.14, lw=0, zorder=2)
                ax.plot(
                    x_pos, y,
                    color=color, marker=marker, linestyle=ls,
                    linewidth=lw, markersize=ms,
                    markerfacecolor=mfc,
                    markeredgecolor=color if mfc == "white" else "white",
                    markeredgewidth=mew,
                    zorder=5 if m_key == "iso" else (4 if m_key == "sg" else 3),
                )

            ax.set_xlim(-0.35, 4.35)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels if r_i == 3 else [])
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            if c_i > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(ylabel)
            if r_i == 3:
                ax.set_xlabel("Voltage noise SD (mV)", labelpad=3.0)

            add_panel_label(ax, letters[r_i * 3 + c_i], dx_pt=-2.0, dy_pt=2.5)

    handles = [
        Patch(facecolor=REF_FILL, edgecolor="#94A3B8", lw=0.6, label="Unperturbed ref. IC (a–c)"),
        Line2D([0], [0], color=C_BASE, marker="o", ls=":", lw=1.35, ms=4.6, mfc="white", mec=C_BASE, mew=1.1, label="Voltage sorting"),
        Line2D([0], [0], color=C_SEC, marker="s", ls="--", lw=1.50, ms=4.5, mfc=C_SEC, mec="white", mew=0.5, label="Savitzky–Golay (21-pt)"),
        Line2D([0], [0], color=C_HERO, marker="^", ls="-", lw=1.65, ms=5.0, mfc=C_HERO, mec="white", mew=0.5, label="Isotonic (PAVA)"),
        Patch(facecolor=BG_BAND, edgecolor="none", label="5 mV stress"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=5,
        bbox_to_anchor=(0.54, 0.008), handlelength=1.8, columnspacing=0.9, handletextpad=0.35,
    )

    export_figure(fig, "fig2_propagation", is_multipanel=True, require_labels=True)


def build_fig3_crossover() -> None:
    """Fig. 3: CVD-safe & shape-encoded crossover slopegraph + sparse yield dumbbell."""
    cbc = pd.read_csv(EVIDENCE / "contrasts_by_cell.csv")
    con = pd.read_csv(EVIDENCE / "contrasts.csv")
    ms = pd.read_csv(EVIDENCE / "main_selection.csv")
    ar = pd.read_csv(EVIDENCE / "all_results.csv")

    cbc = cbc[(cbc["comparison"] == "iso - sg") & (cbc["cohort"] == "paired")]
    con = con[(con["comparison"] == "iso - sg") & (con["cohort"] == "paired")]

    fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.35))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.84, bottom=0.23, wspace=0.32)

    for p_i, (cond, title, ylim, yticks) in enumerate([
        ("noise_5mV", "5 mV Gaussian noise", (-0.32, 0.84), [-0.2, 0.0, 0.2, 0.4, 0.6]),
        ("noise_10mV", "10 mV Gaussian noise", (-0.70, 1.08), [-0.4, 0.0, 0.4, 0.8]),
    ]):
        ax = axes[p_i]
        ax.axhspan(ylim[0], 0.0, color=BG_HERO, zorder=0)
        ax.axhspan(0.0, ylim[1], color=BG_SEC, zorder=0)
        ax.axhline(0.0, color=INK, lw=0.95, ls="--", zorder=1)
        ax.axvline(1.52, color=HAIRLINE, lw=0.80, ls=":", zorder=1)

        ox_nat = cbc[(cbc["dataset"] == "oxford") & (cbc["stride"] == 1) & (cbc["condition"] == cond)].set_index("cell")["rmse_pp"]
        ox_dec = cbc[(cbc["dataset"] == "oxford") & (cbc["stride"] == 15) & (cbc["condition"] == cond)].set_index("cell")["rmse_pp"]
        cal_nat = cbc[(cbc["dataset"] == "calce") & (cbc["stride"] == 1) & (cbc["condition"] == cond)].set_index("cell")["rmse_pp"]

        ox_nat_x = np.linspace(-0.07, 0.07, len(ox_nat))
        for k_c, cell in enumerate(sorted(ox_nat.index)):
            y0, y1 = float(ox_nat.loc[cell]), float(ox_dec.loc[cell])
            ax.plot([ox_nat_x[k_c], 1.0], [y0, y1], color=MUTED, lw=0.80, alpha=0.60, zorder=2)

        ax.scatter(ox_nat_x, ox_nat.loc[sorted(ox_nat.index)].values, s=22, marker="^", color=C_HERO, alpha=0.85, ec="white", lw=0.4, zorder=3)
        ax.scatter(np.ones(len(ox_dec)), ox_dec.values, s=18, marker="s", color=C_SEC, alpha=0.82, ec="white", lw=0.4, zorder=3)
        cal_x = 2.0 + np.linspace(-0.08, 0.08, len(cal_nat))
        ax.scatter(cal_x, cal_nat.values, s=20, marker="s", color=C_SEC, alpha=0.85, ec="white", lw=0.4, zorder=3)

        m0 = float(con[(con["dataset"] == "oxford") & (con["stride"] == 1) & (con["condition"] == cond)]["rmse_pp"].iloc[0])
        m1 = float(con[(con["dataset"] == "oxford") & (con["stride"] == 15) & (con["condition"] == cond)]["rmse_pp"].iloc[0])
        m2 = float(con[(con["dataset"] == "calce") & (con["stride"] == 1) & (con["condition"] == cond)]["rmse_pp"].iloc[0])

        ax.scatter([0.0], [m0], s=42, marker="D", color=C_HERO, ec="white", lw=0.85, zorder=5)
        ax.scatter([1.0], [m1], s=42, marker="D", color=C_SEC, ec="white", lw=0.85, zorder=5)
        ax.scatter([2.0], [m2], s=42, marker="D", color=C_SEC, ec="white", lw=0.85, zorder=5)

        dy_lo = 0.045 if p_i == 0 else 0.068
        dy_hi = 0.045 if p_i == 0 else 0.068
        ax.text(0.0, float(ox_nat.min()) - dy_lo, f"{m0:+.3f}\n(8/8)", ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_HERO)
        ax.text(1.0, float(ox_dec.max()) + dy_hi, f"{m1:+.3f}\n(8/8)", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_SEC)
        ax.text(2.0, float(cal_nat.max()) + dy_hi, f"{m2:+.3f}\n(4/4)", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_SEC)

        ax.text(2.36, ylim[1] - 0.05 * (ylim[1] - ylim[0]), "↑ SG better", ha="right", va="top", fontsize=5.6, color=C_SEC, style="italic")
        ax.text(2.36, ylim[0] + 0.05 * (ylim[1] - ylim[0]), "↓ PAVA better", ha="right", va="bottom", fontsize=5.6, color=C_HERO, style="italic")

        ax.set_xlim(-0.42, 2.42)
        ax.set_xticks([0.0, 1.0, 2.0])
        ax.set_xticklabels(["Oxford\nnative", "Oxford\n15×", "CALCE\nnative"], fontsize=6.6)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        if p_i == 0:
            ax.set_ylabel("RMSE(Isotonic) − RMSE(SG) (pp)")
        ax.set_title(title, fontsize=7.8, fontweight="bold", pad=9.0)
        add_panel_label(ax, "a" if p_i == 0 else "b", dx_pt=-2.0, dy_pt=5.5)

    # Panel (c): Paired horizontal dumbbell for CALCE extraction yield
    axc = axes[2]
    f3 = ms[ms["panel"] == "F3"][["id"]].merge(ar, on="id", how="left")
    cal_f3 = f3[f3["dataset"] == "calce"]
    y_conds = ["clean", "noise_5mV", "noise_10mV"]
    iso_y = cal_f3[cal_f3["method"] == "iso"].set_index("condition").loc[y_conds, "source_yield_pct"].to_numpy(float)
    sg_y = cal_f3[cal_f3["method"] == "sg"].set_index("condition").loc[y_conds, "source_yield_pct"].to_numpy(float)

    y_pos = np.array([2.0, 1.0, 0.0])
    for yi, v_iso, v_sg in zip(y_pos, iso_y, sg_y):
        axc.plot([v_sg, v_iso], [yi, yi], color=MUTED, lw=1.6, alpha=0.70, zorder=2)
    axc.scatter(sg_y, y_pos, s=48, marker="s", color=C_SEC, ec="white", lw=0.7, zorder=4)
    axc.scatter(iso_y, y_pos, s=56, marker="^", color=C_HERO, ec="white", lw=0.7, zorder=5)

    axc.text(sg_y[0], 2.0 - 0.24, f"{sg_y[0]:.1f}%", ha="center", va="top", fontsize=6.0, color=C_SEC, fontweight="bold")
    axc.text(iso_y[0] - 0.15, 2.0 + 0.24, f"{iso_y[0]:.1f}%", ha="right", va="bottom", fontsize=6.0, color=C_HERO, fontweight="bold")
    axc.text(sg_y[1], 1.0 - 0.24, f"{sg_y[1]:.1f}%", ha="center", va="top", fontsize=6.0, color=C_SEC, fontweight="bold")
    axc.text(iso_y[1], 1.0 + 0.24, f"{iso_y[1]:.1f}%", ha="center", va="bottom", fontsize=6.0, color=C_HERO, fontweight="bold")
    axc.text(sg_y[2], 0.0 - 0.24, f"{sg_y[2]:.1f}%", ha="center", va="top", fontsize=6.0, color=C_SEC, fontweight="bold")
    axc.text(iso_y[2] + 0.22, 0.0 + 0.24, f"{iso_y[2]:.1f}%", ha="left", va="bottom", fontsize=6.0, color=C_HERO, fontweight="bold")

    axc.set_xlim(95.0, 100.7)
    axc.set_xticks([95, 96, 97, 98, 99, 100])
    axc.set_ylim(-0.68, 2.78)
    axc.set_yticks(y_pos)
    axc.set_yticklabels(["0 mV", "5 mV", "10 mV"], fontsize=6.7)
    axc.set_xlabel("CALCE extraction yield (%)")
    axc.set_title("Sparse yield (full Jump-QC)", fontsize=7.6, fontweight="bold", pad=9.0)
    axc.text(
        0.96, 0.06, "N = 2,401 CALCE\nOxford (all): 100%",
        transform=axc.transAxes, ha="right", va="bottom", fontsize=5.8, color=MUTED, style="italic",
    )
    add_panel_label(axc, "c", dx_pt=-2.0, dy_pt=5.5)

    handles = [
        Line2D([0], [0], marker="^", color="none", mfc=C_HERO, mec="white", ms=5.8, label="Isotonic (PAVA) better / yield"),
        Line2D([0], [0], marker="s", color="none", mfc=C_SEC, mec="white", ms=5.0, label="SG (21-pt) better / yield"),
        Line2D([0], [0], marker="D", color="none", mfc=INK, mec="white", ms=5.0, label="Equal-cell mean"),
        Line2D([0], [0], color=MUTED, lw=0.95, label="Same Oxford cell (1× → 15×)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4,
        bbox_to_anchor=(0.53, 0.012), columnspacing=0.9, handletextpad=0.35, handlelength=1.4,
    )

    export_figure(fig, "fig3_crossover", is_multipanel=True, require_labels=True)


def build_fig4_mechanism() -> None:
    """Fig. 4 (NEW): Causal mechanism decomposition of the sampling-density crossover
    on Oxford (outer-LOCO frozen LightTCN, 8 cells, 3 seeds, 5 paired draws).
    Consistent 3-method encoding across all panels:
      - Deep Navy solid / triangle: Isotonic (PAVA)
      - Vermilion dashed / square: Fixed 21-pt SG
      - Purple dash-dot / diamond: Physical-span SG (~300 s, or M sweep in a)
    """
    lt_path = REV_AUD / "lighttcn_e3_e7_summary.csv"
    if not lt_path.exists():
        print("Skipping fig4_mechanism (waiting for lighttcn_e3_e7_summary.csv)...")
        return

    lt = pd.read_csv(lt_path)
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.30))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.845, bottom=0.235, wspace=0.32)

    # ── Panel (a): Oxford native SG physical-span sweep M in {21, 51, 101, 151, 201, 301}
    axa = axes[0]
    e3a = lt[lt["task"] == "e3a_span"]
    wins = [21, 51, 101, 151, 201, 301]
    x_w = np.arange(len(wins))
    for cond, ls_sg, ls_iso, mfc_sg, lw_sg in [
        ("noise_5mV", "-", "-", C_TERT, 1.50),
        ("noise_10mV", "--", "--", "white", 1.35),
    ]:
        sub = e3a[e3a["condition"] == cond].set_index("method")
        ys = np.array([float(sub.loc[f"sg_{w}", "rmse_pp"]) for w in wins])
        sds = np.array([float(sub.loc[f"sg_{w}", "rmse_pp_sd"]) for w in wins])
        pava_y = float(sub.loc["iso", "rmse_pp"])
        axa.fill_between(x_w, ys - sds, ys + sds, color=C_TERT, alpha=0.11, lw=0, zorder=2)
        axa.plot(
            x_w, ys, color=C_TERT, ls=ls_sg, marker="D", lw=lw_sg, ms=4.2,
            mfc=mfc_sg, mec=C_TERT if mfc_sg == "white" else "white", mew=0.9 if mfc_sg == "white" else 0.5,
            zorder=4,
        )
        # Highlight fixed M=21 point with Vermilion square to connect visually to Panels b-c
        axa.scatter([0], [ys[0]], s=30, marker="s", fc=C_SEC if cond == "noise_5mV" else "white", ec=C_SEC, lw=1.0, zorder=5)
        axa.axhline(pava_y, color=C_HERO, ls=ls_iso, lw=1.15, alpha=0.90, zorder=3)

    axa.set_xlim(-0.35, 5.35)
    axa.set_xticks(x_w)
    axa.set_xticklabels([str(w) for w in wins], fontsize=6.3)
    axa.set_ylim(0.32, 1.06)
    axa.set_yticks([0.4, 0.6, 0.8, 1.0])
    axa.set_xlabel("SG window M (pts at 1 Hz)")
    axa.set_ylabel("Frozen LightTCN RMSE (pp)")
    axa.set_title("Physical-span SG sweep (1 Hz)", fontsize=7.6, fontweight="bold", pad=8.5)
    h_a = [
        Line2D([0], [0], color=INK, ls="-", lw=1.3, label="5 mV (filled)"),
        Line2D([0], [0], color=INK, ls="--", lw=1.3, label="10 mV (open)"),
    ]
    axa.legend(handles=h_a, loc="upper right", fontsize=5.6, handlelength=1.6, handletextpad=0.35, borderpad=0.2)
    add_panel_label(axa, "a", dx_pt=-2.0, dy_pt=5.0)

    # ── Panel (b): Multi-stride trajectories (s=1, 3, 5, 10, 15, 20) + 15x anti-aliased
    axb = axes[1]
    strides = [1, 3, 5, 10, 15, 20]
    x_s = np.arange(len(strides))
    e3a5 = lt[(lt["task"] == "e3a_span") & (lt["condition"] == "noise_5mV")].set_index("method")

    def get_ms(stride, meth):
        if stride == 1:
            key = "sg_301" if meth == "sg_matched" else meth
            return float(e3a5.loc[key, "rmse_pp"]), float(e3a5.loc[key, "rmse_pp_sd"])
        sub = lt[(lt["task"] == f"stride_{stride}") & (lt["condition"] == "noise_5mV")].set_index("method")
        if stride == 20 and meth == "sg_matched":
            return np.nan, np.nan  # SG-21 here spans 400 seconds.
        key = "sg_21" if stride == 15 and meth == "sg_matched" else meth
        return float(sub.loc[key, "rmse_pp"]), float(sub.loc[key, "rmse_pp_sd"])

    for m_key, col, ls, mk, mfc in [
        ("iso", C_HERO, "-", "^", C_HERO),
        ("sg_21", C_SEC, "--", "s", C_SEC),
        ("sg_matched", C_TERT, "-.", "D", C_TERT),
    ]:
        ys, sds = zip(*[get_ms(s, m_key) for s in strides])
        ys, sds = np.array(ys), np.array(sds)
        axb.fill_between(x_s, ys - sds, ys + sds, color=col, alpha=0.13, lw=0, zorder=2)
        axb.plot(x_s, ys, color=col, ls=ls, marker=mk, lw=1.45, ms=4.4, mfc=mfc, mec="white", mew=0.5, zorder=4)

    # Overlay 15x natural block averaging (sigma_eff = 5/sqrt(15) = 1.29 mV) as hollow circles (distinct from Panel a squares)
    aa = lt[(lt["task"] == "avg_15_antialias") & (lt["condition"] == "noise_5mV")].set_index("method")
    y_aa_iso = float(aa.loc["iso", "rmse_pp"])
    y_aa_sg = float(aa.loc["sg_21", "rmse_pp"])
    axb.scatter([4.0], [y_aa_iso], s=38, marker="o", fc="white", ec=C_HERO, lw=1.25, zorder=6)
    axb.scatter([4.0], [y_aa_sg], s=32, marker="o", fc="white", ec=C_SEC, lw=1.25, zorder=7)
    axb.text(
        5.25, 0.475, "15× block avg.\n(eff. σ = 1.29 mV)",
        fontsize=5.6, color=GRAPHITE, ha="right", va="bottom", linespacing=1.10,
    )

    axb.set_xlim(-0.35, 5.35)
    axb.set_xticks(x_s)
    axb.set_xticklabels([f"{s}×" for s in strides], fontsize=6.3)
    axb.set_ylim(0.32, 1.55)
    axb.set_yticks([0.4, 0.7, 1.0, 1.3])
    axb.set_ylabel("Frozen LightTCN RMSE (pp)", labelpad=2.0)
    axb.set_xlabel("Decimation stride s (5 mV)")
    axb.set_title("Multi-stride & block avg.", fontsize=7.6, fontweight="bold", pad=8.5)
    add_panel_label(axb, "b", dx_pt=-2.0, dy_pt=5.0)

    # ── Panel (c): AR(1) temporal correlation at s=1 (5 mV)
    axc = axes[2]
    rhos = [0.0, 0.5, 0.9]
    x_r = np.arange(len(rhos))

    def get_ar(rho, meth):
        if rho == 0.0:
            key = "sg_301" if meth == "sg_matched" else meth
            return float(e3a5.loc[key, "rmse_pp"]), float(e3a5.loc[key, "rmse_pp_sd"])
        sub = lt[(lt["task"] == f"ar1_rho{rho}_s1") & (lt["condition"] == "noise_5mV")].set_index("method")
        return float(sub.loc[meth, "rmse_pp"]), float(sub.loc[meth, "rmse_pp_sd"])

    for m_key, col, ls, mk in [
        ("iso", C_HERO, "-", "^"),
        ("sg_21", C_SEC, "--", "s"),
        ("sg_matched", C_TERT, "-.", "D"),
    ]:
        ys, sds = zip(*[get_ar(r, m_key) for r in rhos])
        ys, sds = np.array(ys), np.array(sds)
        axc.fill_between(x_r, ys - sds, ys + sds, color=col, alpha=0.13, lw=0, zorder=2)
        axc.plot(x_r, ys, color=col, ls=ls, marker=mk, lw=1.45, ms=4.4, mfc=col, mec="white", mew=0.5, zorder=4)

    axc.set_xlim(-0.28, 2.28)
    axc.set_xticks(x_r)
    axc.set_xticklabels(["0.0\n(white)", "0.5", "0.9\n(corr.)"], fontsize=6.3)
    axc.set_ylim(0.32, 1.55)
    axc.set_yticks([0.4, 0.7, 1.0, 1.3])
    axc.set_yticklabels([])
    axc.set_xlabel("AR(1) correlation ρ (1 Hz, 5 mV)")
    axc.set_title("Correlated voltage noise", fontsize=7.6, fontweight="bold", pad=8.5)
    add_panel_label(axc, "c", dx_pt=-2.0, dy_pt=5.0)

    handles = [
        Line2D([0], [0], color=C_HERO, marker="^", ls="-", lw=1.6, ms=4.8, mfc=C_HERO, mec="white", label="Isotonic (PAVA)"),
        Line2D([0], [0], color=C_SEC, marker="s", ls="--", lw=1.5, ms=4.4, mfc=C_SEC, mec="white", label="Fixed 21-pt SG"),
        Line2D([0], [0], color=C_TERT, marker="D", ls="-.", lw=1.5, ms=4.2, mfc=C_TERT, mec="white", label="Span-matched SG (~300 s / sweep)"),
        Line2D([0], [0], color="none", marker="o", ms=4.8, mfc="white", mec=C_HERO, mew=1.2, label="15× block avg. (open)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4,
        bbox_to_anchor=(0.53, 0.012), columnspacing=0.75, handletextpad=0.35, handlelength=2.1,
    )

    export_figure(fig, "fig4_mechanism", is_multipanel=True, require_labels=True)


def build_fig5_augmentation() -> None:
    """Fig. 5 (formerly Fig. 4): CVD-safe, harmonized 4-modality mitigation & sensitivity composite.

    a: Stacked non-overlapping residual PI bands on CALCE CS2_35 (5 mV).
    b: Paired horizontal RMSE dumbbells (clean-retrained -> noise-augmented).
    c: Coverage-width frontier trajectories (PICP vs MPIW).
    d: Harmonized single-factor error sensitivity on the identical lower-window jump-filtered cohort,
       contrasting ADC 5 mV (PAVA vs sort), worst-polarity DC voltage bias, current offset/gain,
       and lower-window jump-filtered reference/0.5C shifts cleanly separated by a dashed divider.
    """
    rc = np.load(REAL_DATA)
    ms = pd.read_csv(EVIDENCE / "main_selection.csv")
    ar = pd.read_csv(EVIDENCE / "all_results.csv")
    mc = pd.read_csv(EVIDENCE / "main_cells.csv")
    sens = pd.read_csv(EXP03_REV / "sensor_sensitivity.csv")
    ref = pd.read_csv(EVIDENCE / "reference_only.csv")
    win = pd.read_csv(EVIDENCE / "windows.csv")

    f4 = ms[ms["panel"] == "F4"][["id"]].merge(ar, on="id", how="left")
    f4_cells = mc[mc["panel"] == "F4"]

    fig, axes = plt.subplots(2, 2, figsize=(7.08, 5.55))
    fig.subplots_adjust(left=0.112, right=0.985, top=0.925, bottom=0.095, wspace=0.47, hspace=0.39)

    # ── Panel (a): NON-OVERLAPPING 2-TRACK RESIDUAL PI ──
    axa = axes[0, 0]
    x_c = rc["cal_ret_rec"]
    y_c = rc["cal_ret_y"]
    off_top, off_bot = 5.1, -5.5

    def _roll_med(arr):
        return pd.Series(arr).rolling(25, center=True, min_periods=5).median().to_numpy(float)

    ret_cov = (y_c >= rc["cal_ret_lo"]) & (y_c <= rc["cal_ret_hi"])
    aug_cov = (y_c >= rc["cal_aug_lo"]) & (y_c <= rc["cal_aug_hi"])
    n_ret_miss = int((~ret_cov).sum())
    n_aug_miss = int((~aug_cov).sum())

    ret_lo_s = _roll_med(rc["cal_ret_lo"] - y_c) + off_top
    ret_hi_s = _roll_med(rc["cal_ret_hi"] - y_c) + off_top
    ret_md_s = _roll_med(rc["cal_ret_mid"] - y_c) + off_top
    aug_lo_s = _roll_med(rc["cal_aug_lo"] - y_c) + off_bot
    aug_hi_s = _roll_med(rc["cal_aug_hi"] - y_c) + off_bot
    aug_md_s = _roll_med(rc["cal_aug_mid"] - y_c) + off_bot

    ret_pts = np.clip(rc["cal_ret_mid"] - y_c, -3.4, 3.4) + off_top
    aug_pts = np.clip(rc["cal_aug_mid"] - y_c, -3.4, 3.4) + off_bot

    axa.axhline(off_top, color=INK, lw=0.85, ls="--", zorder=2)
    axa.fill_between(x_c, ret_lo_s, ret_hi_s, facecolor=BG_SEC, edgecolor=C_SEC, hatch="///", lw=0.55, alpha=0.88, zorder=3)
    axa.plot(x_c, ret_md_s, color=C_SEC, lw=1.15, zorder=5)
    axa.scatter(x_c[ret_cov], ret_pts[ret_cov], s=2.2, color="#94A3B8", alpha=0.35, lw=0, zorder=4)
    axa.scatter(x_c[~ret_cov], ret_pts[~ret_cov], s=11.0, marker="x", color=C_SEC, lw=0.72, alpha=0.88, zorder=6)

    axa.axhline(0.25, color=SPINE, lw=0.75, zorder=2)

    axa.axhline(off_bot, color=INK, lw=0.85, ls="--", zorder=2)
    axa.fill_between(x_c, aug_lo_s, aug_hi_s, facecolor=C_HERO, edgecolor="none", alpha=0.22, zorder=3)
    axa.plot(x_c, aug_lo_s, color=C_HERO, lw=0.75, ls="-", alpha=0.85, zorder=4)
    axa.plot(x_c, aug_hi_s, color=C_HERO, lw=0.75, ls="-", alpha=0.85, zorder=4)
    axa.plot(x_c, aug_md_s, color=C_HERO, lw=1.15, zorder=5)
    axa.scatter(x_c[aug_cov], aug_pts[aug_cov], s=2.2, color="#94A3B8", alpha=0.35, lw=0, zorder=4)
    axa.scatter(x_c[~aug_cov], aug_pts[~aug_cov], s=11.0, marker="x", color=C_HERO, lw=0.75, alpha=0.92, zorder=6)

    axa.set_xlim(-5, len(x_c) + 5)
    axa.set_ylim(-11.2, 11.4)
    axa.set_yticks([off_bot - 3, off_bot, off_bot + 3, off_top - 3, off_top, off_top + 3])
    axa.set_yticklabels(["−3", "0", "+3", "−3", "0", "+3"], fontsize=6.2)
    axa.set_xticks([0, 200, 400, 600])
    axa.set_xlabel("Qualified cycle index (CALCE CS2_35)")
    axa.set_ylabel(r"Residual $\hat{y} - y_{\mathrm{ref}}$ (pp)")
    axa.set_title("5 mV residual & 95% PI (CS2_35)", fontsize=7.8, fontweight="bold", pad=7.0)
    axa.text(12, 10.75, f"Clean-retrained: 68.9% PICP ({n_ret_miss} × misses)", fontsize=5.6, color=C_SEC, fontweight="bold", va="top")
    axa.text(12, -0.35, f"Noise-augmented: 92.7% PICP ({n_aug_miss} × misses)", fontsize=5.6, color=C_HERO, fontweight="bold", va="top")
    axa.text(612, -10.85, "Band: 25-cyc med. · × = raw PI miss", fontsize=5.3, color=GRAPHITE, ha="right", va="bottom")
    add_panel_label(axa, "a", dx_pt=-2.0, dy_pt=4.5)

    # ── Panel (b): Paired dumbbell + per-cell RMSE shift ──
    axb = axes[0, 1]
    row_defs = [
        ("oxford", "clean", "Oxford 0 mV"),
        ("oxford", "noise_5mV", "Oxford 5 mV"),
        ("oxford", "noise_10mV", "Oxford 10 mV"),
        ("calce", "clean", "CALCE 0 mV"),
        ("calce", "noise_5mV", "CALCE 5 mV"),
        ("calce", "noise_10mV", "CALCE 10 mV"),
    ]
    y_b = np.array([5.5, 4.5, 3.5, 2.0, 1.0, 0.0])
    axb.axhline(2.75, color=HAIRLINE, lw=0.85, ls="--", zorder=0)

    for yi, (ds, cond, _) in zip(y_b, row_defs):
        r_ret = f4[(f4["dataset"] == ds) & (f4["condition"] == cond) & (f4["variant"] == "retrained")].iloc[0]
        r_aug = f4[(f4["dataset"] == ds) & (f4["condition"] == cond) & (f4["variant"] == "augmented")].iloc[0]
        v_ret, v_aug = float(r_ret["rmse_pp"]), float(r_aug["rmse_pp"])

        c_ret = f4_cells[(f4_cells["dataset"] == ds) & (f4_cells["condition"] == cond) & (f4_cells["variant"] == "retrained")]["rmse_pp"].values
        c_aug = f4_cells[(f4_cells["dataset"] == ds) & (f4_cells["condition"] == cond) & (f4_cells["variant"] == "augmented")]["rmse_pp"].values
        axb.scatter(c_ret, np.full_like(c_ret, yi + 0.16), s=9, facecolors="white", edgecolors=MUTED, lw=0.6, alpha=0.65, zorder=2)

        improved = v_aug < v_ret
        line_col = C_HERO if improved else C_SEC
        mk_aug = "^" if improved else "D"
        ls_seg = "-" if improved else "--"
        axb.scatter(c_aug, np.full_like(c_aug, yi - 0.16), s=10, marker=mk_aug, color=line_col, alpha=0.45, lw=0, zorder=2)
        axb.plot([v_ret, v_aug], [yi, yi], color=line_col, lw=1.6, ls=ls_seg, zorder=3)
        axb.scatter([v_ret], [yi], s=32, marker="o", facecolors="white", edgecolors=SLATE, lw=1.15, zorder=4)
        axb.scatter([v_aug], [yi], s=42 if improved else 32, marker=mk_aug, facecolors=line_col, edgecolors="white", lw=0.6, zorder=5)

    axb.set_xlim(0.0, 2.75)
    axb.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    axb.set_ylim(-0.65, 6.2)
    axb.set_yticks(y_b)
    axb.set_yticklabels([r[2] for r in row_defs], fontsize=6.5)
    axb.set_xlabel("SOH RMSE (pp)")
    axb.set_title("Training effect on RMSE (by cell & mean)", fontsize=7.8, fontweight="bold", pad=7.0)
    h_b = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=SLATE, ms=4.5, mew=1.1, label="Clean-retrained"),
        Line2D([0], [0], marker="^", color=C_HERO, ls="-", lw=1.3, mfc=C_HERO, mec="white", ms=5.2, label="Augmented (improved)"),
        Line2D([0], [0], marker="D", color=C_SEC, ls="--", lw=1.3, mfc=C_SEC, mec="white", ms=4.4, label="Clean penalty (0 mV)"),
    ]
    axb.legend(handles=h_b, loc="upper right", fontsize=5.7, handletextpad=0.35, borderpad=0.2)
    add_panel_label(axb, "b", dx_pt=-2.0, dy_pt=4.5)

    # ── Panel (c): Coverage-Width Frontier ──
    axc = axes[1, 0]
    axc.axhspan(93.0, 97.0, color="#E2E8F0", alpha=0.65, zorder=0)
    axc.axhline(95.0, color=INK, lw=0.85, ls="-.", zorder=1)

    pts_spec = [
        ("oxford", "noise_5mV", "Ox 5 mV", "o", C_HERO, "-", (1.88, 99.5), "left"),
        ("oxford", "noise_10mV", "Ox 10 mV", "o", C_SEC, "--", (1.86, 75.5), "left"),
        ("calce", "noise_5mV", "CA 5 mV", "s", C_HERO, "-", (2.58, 84.0), "center"),
        ("calce", "noise_10mV", "CA 10 mV", "s", C_SEC, "--", (3.76, 61.0), "left"),
    ]
    for ds, cond, lbl, mk, col, ls_arr, (tx, ty), ha_lbl in pts_spec:
        r0 = f4[(f4["dataset"] == ds) & (f4["condition"] == cond) & (f4["variant"] == "retrained")].iloc[0]
        r1 = f4[(f4["dataset"] == ds) & (f4["condition"] == cond) & (f4["variant"] == "augmented")].iloc[0]
        x0, y0 = float(r0["mpiw_pp"]), float(r0["picp_pct"])
        x1, y1 = float(r1["mpiw_pp"]), float(r1["picp_pct"])

        axc.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.35, ls=ls_arr, shrinkA=4.5, shrinkB=4.5),
            zorder=3,
        )
        axc.scatter([x0], [y0], s=36, marker=mk, facecolors="white", edgecolors=col, lw=1.15, zorder=4)
        axc.scatter([x1], [y1], s=44, marker=mk, facecolors=col, edgecolors="white", lw=0.6, zorder=5)
        axc.text(tx, ty, lbl, ha=ha_lbl, va="center", fontsize=5.9, fontweight="bold", color=col, zorder=6)

    axc.set_xlim(1.35, 4.95)
    axc.set_xticks([1.5, 2.5, 3.5, 4.5])
    axc.set_ylim(30.0, 106.5)
    axc.set_yticks([35, 55, 75, 95])
    axc.set_xlabel("Mean prediction interval width, MPIW (pp)")
    axc.set_ylabel("Empirical coverage, PICP (%)")
    axc.set_title("Coverage–width (Clean CQR-r)", fontsize=7.8, fontweight="bold", pad=7.0)
    axc.text(4.88, 99.5, "95% target", ha="right", va="center", fontsize=5.8, color=INK, fontweight="bold")
    h_c = [
        Line2D([0], [0], color=C_HERO, ls="-", lw=1.3, label="5 mV (solid)"),
        Line2D([0], [0], color=C_SEC, ls="--", lw=1.3, label="10 mV (dashed)"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=INK, ms=4.3, mew=1.0, label="Oxford (○ → ●)"),
        Line2D([0], [0], marker="s", color="none", mfc="white", mec=INK, ms=4.1, mew=1.0, label="CALCE (□ → ■)"),
    ]
    axc.legend(handles=h_c, loc="lower right", fontsize=5.4, handlelength=1.45, handletextpad=0.32, borderpad=0.2, labelspacing=0.26)
    add_panel_label(axc, "c", dx_pt=-2.0, dy_pt=4.5)

    # ── Panel (d): HARMONIZED Single-Factor Error Sensitivity (all lower-window jump-filtered)
    axd = axes[1, 1]
    s_ox = sens[sens["dataset"] == "oxford"].set_index("condition")["picp_pct"]
    s_ca = sens[sens["dataset"] == "calce"].set_index("condition")["picp_pct"]

    # ADC 5 mV under voltage sorting (from all_results.csv, E0669 / E0591)
    adc5_sort_ox = float(ar[ar["id"] == "E0669"]["picp_pct"].iloc[0])
    adc5_sort_ca = float(ar[ar["id"] == "E0591"]["picp_pct"].iloc[0])

    # Harmonized lower-window jump-filtered reference rescore & external 0.5C rows
    ref_main_qc = float(
        ref[(ref["dataset"] == "calce") & (ref["method"] == "main") & (ref["group"] == "jump_qc") & (ref["version"] == "rescore")]["picp_pct"].iloc[0]
    )
    ext_main_qc = float(
        win[(win["dataset"] == "external") & (win["window"] == "main") & (win["cohort"] == "label_qc") & (win["stage"] == "all")]["picp_pct"].iloc[0]
    )

    sens_rows = [
        (8.3, "Unperturbed baseline", float(s_ox["clean"]), float(s_ca["clean"])),
        (7.3, "ADC 5 mV (PAVA)", float(s_ox["adc_5mV"]), float(s_ca["adc_5mV"])),
        (6.3, "ADC 5 mV (sort)", adc5_sort_ox, adc5_sort_ca),
        (5.3, "V bias (Ox −5 / CA +5 mV)", float(s_ox["bias_-5mV"]), float(s_ca["bias_+5mV"])),
        (4.3, "V noise (5 mV, PAVA)", float(s_ox["noise_5mV"]), float(s_ca["noise_5mV"])),
        (3.3, "I offset (−10 mA)", float(s_ox["offset_-10mA"]), float(s_ca["offset_-10mA"])),
        (2.3, "I gain (−2%)", float(s_ox["gain_-2pct"]), float(s_ca["gain_-2pct"])),
        # Lower-window jump-filtered reference & multi-factor transfer block (separated by divider at y=1.65)
        (1.0, "Ref. capacity (+0.83 pp)", np.nan, ref_main_qc),
        (0.0, "External 0.5C transfer*", np.nan, ext_main_qc),
    ]

    axd.axvline(95.0, color=INK, lw=0.85, ls="-.", zorder=1)
    axd.axhline(1.65, color=SPINE, lw=0.75, ls=":", zorder=1)

    for yi, _, v_ox, v_ca in sens_rows:
        vals_here = [v for v in (v_ox, v_ca) if np.isfinite(v)]
        axd.plot([0.0, max(vals_here)], [yi, yi], color=REF_FILL, lw=1.1, zorder=1)
        if np.isfinite(v_ox) and np.isfinite(v_ca):
            axd.plot([min(v_ox, v_ca), max(v_ox, v_ca)], [yi, yi], color=MUTED, lw=1.35, alpha=0.75, zorder=2)
        if np.isfinite(v_ox):
            axd.scatter([v_ox], [yi], s=34, marker="o", color=C_HERO, ec="white", lw=0.65, zorder=4)
        if np.isfinite(v_ca):
            axd.scatter([v_ca], [yi], s=32, marker="s", color=C_SEC, ec="white", lw=0.65, zorder=5)

    axd.set_xlim(0.0, 105.0)
    axd.set_xticks([0, 25, 50, 75, 95])
    axd.set_ylim(-0.65, 8.95)
    axd.set_yticks([r[0] for r in sens_rows])
    axd.set_yticklabels([r[1] for r in sens_rows], fontsize=6.0)
    axd.set_xlabel("Empirical coverage, PICP (%)")
    axd.set_title("Error & transfer sensitivity (frozen)", fontsize=7.6, fontweight="bold", pad=7.0)
    h_d = [
        Line2D([0], [0], marker="o", color="none", mfc=C_HERO, mec="white", ms=4.8, label="Oxford"),
        Line2D([0], [0], marker="s", color="none", mfc=C_SEC, mec="white", ms=4.5, label="CALCE"),
    ]
    axd.legend(handles=h_d, loc="lower right", bbox_to_anchor=(0.88, 0.01), fontsize=5.7, handletextpad=0.3, borderpad=0.2)
    add_panel_label(axd, "d", dx_pt=-2.0, dy_pt=4.5)

    export_figure(fig, "fig5_augmentation", is_multipanel=True, require_labels=True)


if __name__ == "__main__":
    build_fig1_framework()
    build_fig2_propagation()
    build_fig3_crossover()
    build_fig4_mechanism()
    build_fig5_augmentation()
    print("Built all available upgraded CVD-safe figures.")
