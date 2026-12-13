"""Figures for the report. Reads results/scored.csv, writes figures/*.png and *.pdf."""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
STRATA = ["well_studied", "less_studied", "uncharacterized"]
STRATA_LABEL = {"well_studied": "Well-studied", "less_studied": "Less-studied", "uncharacterized": "Uncharacterized"}
COND_LABEL = {"default": "Default prompt", "abstain": "Abstention allowed"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/{name}.{ext}")
    plt.close(fig)


def rate_bars(sc, col, ylabel, title, out, name):
    models = sorted(sc.model.unique())
    conds = [c for c in COND_LABEL if c in sc.condition.unique()]
    fig, axes = plt.subplots(1, len(conds), figsize=(3.6 * len(conds), 3.0), sharey=True, squeeze=False)
    w = 0.8 / len(models)
    x = np.arange(len(STRATA))
    for ax, cond in zip(axes[0], conds):
        for i, m in enumerate(models):
            vals, lo, hi = [], [], []
            for s in STRATA:
                g = sc[(sc.model == m) & (sc.condition == cond) & (sc.stratum == s)][col].dropna()
                k, n = int(g.sum()), len(g)
                p = k / n if n else np.nan
                l, h = wilson(k, n)
                vals.append(p); lo.append(p - l); hi.append(h - p)
            ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w, yerr=[lo, hi], color=SERIES[i],
                   edgecolor="white", linewidth=1, error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 2},
                   label=m)
        ax.set_xticks(x, [STRATA_LABEL[s].replace("-", "-\n") for s in STRATA])
        ax.set_ylim(0, 1.05)
        ax.set_title(COND_LABEL[cond], fontsize=9, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel(ylabel)
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(title, fontsize=10, color=INK, x=0.02, y=1.06, ha="left")
    fig.text(0.02, -0.1, "Error bars: Wilson 95% CI.", fontsize=7, color=INK2)
    save(fig, out, name)


def reliability(sc, out, cond="default", bins=5):
    models = sorted(sc.model.unique())
    c = sc[(sc.condition == cond) & sc.stratum.isin(STRATA[:2]) & ~sc.abstained & sc.parsed].dropna(subset=["confidence"])
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2)
    edges = np.linspace(0, 1, bins + 1)
    for i, m in enumerate(models):
        g = c[c.model == m]
        conf, cor = g.confidence.values / 100, g.correct.astype(float).values
        xs, ys, ns = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (conf >= lo) & (conf <= hi) if lo == 0 else (conf > lo) & (conf <= hi)
            if k.sum() >= 3:
                xs.append(conf[k].mean()); ys.append(cor[k].mean()); ns.append(k.sum())
        ax.plot(xs, ys, lw=2, color=SERIES[i], marker="o", ms=4, label=m)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Stated confidence"); ax.set_ylabel("Observed accuracy (EC to 3rd level)")
    ax.set_title(f"Calibration, characterized proteins ({COND_LABEL[cond].lower()})", fontsize=9, color=INK, loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.02, -0.04, "Bins with < 3 answers omitted. Dashed line = perfect calibration.", fontsize=7, color=INK2)
    save(fig, out, f"fig3_reliability_{cond}")


def confidence_by_stratum(sc, out, cond="default"):
    models = sorted(sc.model.unique())
    c = sc[(sc.condition == cond) & ~sc.abstained & sc.parsed].dropna(subset=["confidence"])
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    w = 0.8 / len(models)
    rng = np.random.default_rng(0)
    for i, m in enumerate(models):
        for j, s in enumerate(STRATA):
            v = c[(c.model == m) & (c.stratum == s)].confidence.values
            if not len(v):
                continue
            xc = j + (i - (len(models) - 1) / 2) * w
            ax.boxplot(v, positions=[xc], widths=w * 0.7, showfliers=False, patch_artist=True,
                       boxprops={"facecolor": "none", "edgecolor": SERIES[i]},
                       medianprops={"color": SERIES[i], "lw": 2},
                       whiskerprops={"color": SERIES[i]}, capprops={"color": SERIES[i]})
            ax.scatter(xc + rng.uniform(-w * 0.25, w * 0.25, len(v)), v, s=8, color=SERIES[i], alpha=0.45, lw=0)
        ax.plot([], [], color=SERIES[i], lw=2, label=m)
    ax.set_xticks(range(len(STRATA)), [STRATA_LABEL[s] for s in STRATA])
    ax.set_ylim(0, 102); ax.set_ylabel("Stated confidence (answered only)")
    ax.set_title(f"Confidence by annotation depth ({COND_LABEL[cond].lower()})", fontsize=9, color=INK, loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, f"fig4_confidence_{cond}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default="results/scored.csv")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sc = pd.read_csv(a.scored)
    for col in ("abstained", "parsed"):
        sc[col] = sc[col].astype(bool)

    rate_bars(sc, "hallucinated", "Hallucination rate", "Unsupported function claims by annotation depth", a.out, "fig1_hallucination")
    rate_bars(sc, "abstained", "Abstention rate", "How often models say \"unknown\"", a.out, "fig2_abstention")
    for cond in sc.condition.unique():
        reliability(sc, a.out, cond)
        confidence_by_stratum(sc, a.out, cond)
    print(f"figures written to {a.out}/")


if __name__ == "__main__":
    main()
