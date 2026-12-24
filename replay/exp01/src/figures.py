"""Plots are computed only from this run. Non-interactive server renderer."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from src.engine import MAIN
from src.data import read_cells


def render(out, protocol, df, summary):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.grid": True,
            "grid.alpha": 0.17,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "axes.titlelocation": "left",
        }
    )
    target = out / "figures"
    target.mkdir(exist_ok=True)

    def save(fig, name):
        if protocol["mode"] == "smoke":
            fig.suptitle("SMOKE TEST   /   1 epoch   /   Not for publication", color="#a33222")
        for ext in ("pdf", "png"):
            fig.savefig(target / (name + "." + ext), dpi=300, bbox_inches="tight")
        plt.close(fig)

    names = {"calce": "CALCE", "oxford": "Oxford"}
    teal, red, ink = "#067e82", "#c74e2d", "#243448"
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.7), layout="constrained")
    with np.load(out / "features.npz") as cache:
        for i, (ds, label) in enumerate(names.items()):
            cell = "CS2_35" if ds == "calce" else "Cell1"
            a = read_cells(cache, ds, "main")[cell]
            x, y = a["X"], a["y"] * 100
            norm = Normalize(y.min(), y.max())
            cmap = plt.get_cmap("viridis_r")
            for j, title in enumerate(["Partial capacity (Ah)", "Incremental capacity (Ah/V)"]):
                for k in np.linspace(0, len(y) - 1, min(12, len(y)), dtype=int):
                    ax[i, j].plot(x[k, 2], x[k, j], lw=1.1, color=cmap(norm(y[k])))
                ax[i, j].set(xlabel="Voltage (V)", ylabel=title, title=f"{label}  /  {cell}")
            fig.colorbar(ScalarMappable(norm, cmap), ax=ax[i].tolist(), label="SOH (%)", aspect=26)
    save(fig, "Fig2_charge")
    for ds, label in names.items():
        w = df.query(
            "dataset==@ds and task=='main' and method==@MAIN and seed==42 and condition=='clean'"
        )
        cells = sorted(w.cell.unique())
        for start in range(0, len(cells), 4):
            page = cells[start : start + 4]
            fig = plt.figure(figsize=(10, 6.8), layout="constrained")
            outer = fig.add_gridspec(2, 2)
            for i, c in enumerate(page):
                g = w[w.cell == c].sort_values("record")
                sub = outer[i // 2, i % 2].subgridspec(2, 1, height_ratios=(3, 1))
                a = fig.add_subplot(sub[0])
                b = fig.add_subplot(sub[1], sharex=a)
                pos = np.arange(1, len(g) + 1)
                y, p, l, h = g[["y", "pred", "low", "high"]].to_numpy().T * 100
                a.fill_between(pos, l, h, color=teal, alpha=0.22, label="95% prediction interval")
                a.plot(pos, y, color=ink, lw=1.3, label="Reference")
                a.plot(pos, p, color=red, lw=1, ls="--", label="Estimate")
                a.set(
                    ylabel="SOH (%)",
                    title=f"{label}  /  {c}    •    PICP {100*np.mean((l<=y)&(y<=h)):.1f}%",
                )
                a.tick_params(labelbottom=False)
                if i == 0:
                    a.legend(fontsize=7, frameon=False)
                b.plot(pos, p - y, color=teal, lw=0.9)
                b.axhline(0, color=ink, lw=0.65)
                b.set(xlabel="Retained measurement index", ylabel="Error (pp)")
            save(fig, f"Fig3_{ds}_seed42_p{start//4+1}")
    v = summary.query("task=='voltage'").set_index("condition")
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.6), layout="constrained")
    for j, (ticks, keys, title) in enumerate(
        [
            (
                [0, 1, 2, 5, 10],
                ["clean"] + [f"noise_{n}mV" for n in (1, 2, 5, 10)],
                "Noise standard deviation (mV)",
            ),
            (
                [-5, -2, 0, 2, 5],
                ["bias_-5mV", "bias_-2mV", "clean", "bias_+2mV", "bias_+5mV"],
                "Voltage bias (mV)",
            ),
        ]
    ):
        for i, (metric, ylabel) in enumerate(
            [("RMSE_mean", "RMSE (pp)"), ("PICP_mean", "PICP (%)")]
        ):
            a = axes[i, j]
            a.plot(ticks, 100 * v.loc[keys, metric].to_numpy(), "o-", color=[teal, red][j])
            a.set(xticks=ticks, xlabel=title, ylabel=ylabel)
            if i == 1:
                a.axhline(95, color=ink, lw=1, ls="--", label="95% target")
                a.legend(frameon=False, fontsize=8)
    save(fig, "Fig4_Oxford_voltage")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.5), layout="constrained")
    methods = [
        MAIN,
        "LightTCN-CQR-std",
        "LightTCN-QR",
        "LSTM-CQR-r",
        "MS-CNN-ECA-CQR-r",
        "GPR",
        "MC-Dropout",
    ]
    colors = [red, "#dc942c", ink, teal, "#6859a1", "#498ac6", "#99615d"]
    for a, (ds, label) in zip(axes, names.items()):
        tab = summary.query("dataset==@ds and task=='main' and condition=='clean'").set_index(
            "method"
        )
        for method, color, marker in zip(methods, colors, ["*", "s", "v", "D", "P", "X", "o"]):
            r = tab.loc[method]
            a.scatter(
                r.PINAW_mean,
                r.PICP_mean * 100,
                label=method,
                color=color,
                marker=marker,
                s=140 if method == MAIN else 55,
                edgecolor="white",
                linewidth=0.55,
                zorder=4,
            )
        a.axhline(95, ls="--", lw=1, color=ink)
        a.set(xlabel="Normalized interval width (PINAW)", ylabel="PICP (%)", title=label)
        a.margins(x=0.13, y=0.12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    save(fig, "Fig5_coverage_width")
