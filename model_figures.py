"""Figures for Chapter 2 (Model). Run: python3 model_figures.py

thesis/figures/fig_loadings.pdf  Nelson-Siegel loadings at lambda = 0.0609 (maturity in months),
                                 with the eight maturities used in the thesis marked.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
FIG = ROOT / "thesis" / "figures"
LAM = 0.0609
TAU = np.array([12, 24, 36, 60, 84, 120, 240, 360])   # months

BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def loadings(tau):
    x = LAM * tau
    s = (1 - np.exp(-x)) / x
    return np.ones_like(tau, dtype=float), s, s - np.exp(-x)


grid = np.linspace(0.5, 362, 800)
fig, ax = plt.subplots(figsize=(6.3, 2.9))
ax.grid(axis="y", color="#d9d8d4", lw=0.4)
ax.spines[["top", "right"]].set_visible(False)
for vals, pts, col, ls, lab in zip(loadings(grid), loadings(TAU.astype(float)), [BLUE, ORANGE, AQUA],
                                   ["-", (0, (5, 1.5)), (0, (1.5, 1.2))], ["Level", "Slope", "Curvature"]):
    ax.plot(grid, vals, color=col, lw=1.4, ls=ls, label=lab)
    ax.plot(TAU, pts, ls="none", marker="o", ms=3.6, mfc=col, mec="white", mew=0.6)
peak = 1.7932 / LAM
ax.annotate("maximum at about 30 months", xy=(peak, loadings(np.array([peak]))[2][0]), xytext=(60, 0.42),
            fontsize=8, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
ax.set_xticks(TAU)
ax.set_xticklabels(["1", "2", "3", "5", "7", "10", "20", "30"])
ax.set_xlabel("Maturity (years); markers at the eight maturities used")
ax.set_ylabel("Loading")
ax.set_xlim(0, 365)
ax.set_ylim(0, 1.08)
ax.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 0.99), fontsize=8, handlelength=2.4,
          borderaxespad=0)
fig.tight_layout()
fig.savefig(FIG / "fig_loadings.pdf")
fig.savefig(ROOT / "results" / "fig_loadings_check.png", dpi=130)
l, s, c = loadings(TAU.astype(float))
print("tau  slope  curvature"); [print(f"{t:4d} {a:.3f} {b:.3f}") for t, a, b in zip(TAU, s, c)]
print("curvature max", loadings(np.array([peak]))[2][0], "at", peak)


# ---------------------------------------------------------------- Figure 2.2: the smooth transformation
from scipy.stats import norm as _norm

GAMMAS = [0.5, 1.0, 2.0, 3.0]
SEQ = {0.5: "#8ab8ec", 1.0: "#2a78d6", 2.0: "#1d5aa8", 3.0: "#123c73"}   # one hue, light to dark
xb = np.linspace(-3, 4, 700)
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.8))
for a in ax:
    a.grid(axis="y", color="#d9d8d4", lw=0.4)
    a.spines[["top", "right"]].set_visible(False)
    a.axvline(0, color=MUTED, lw=0.5, ls=(0, (1, 2)))
ax[0].plot(xb, np.maximum(xb, 0), color=INK, lw=0.9, ls=(0, (4, 2)), label="max$(\\bar y,0)$")
for gm in GAMMAS:
    v = xb / gm
    lw = 1.8 if gm == 1.0 else 1.1
    ax[0].plot(xb, gm * (v * _norm.cdf(v) + _norm.pdf(v)), color=SEQ[gm], lw=lw, label=f"$\\gamma={gm:g}$")
    ax[1].plot(xb, _norm.cdf(v), color=SEQ[gm], lw=lw)
ax[1].plot(xb, (xb > 0).astype(float), color=INK, lw=0.9, ls=(0, (4, 2)))
ax[0].set_xlabel("Shadow yield $\\bar y$ (percent)")
ax[0].set_ylabel("Observed yield $g(\\bar y)$")
ax[0].set_ylim(-0.1, 4.2)
ax[0].set_title("(a) Transformation", loc="left", fontsize=9, color=INK)
ax[1].set_xlabel("Shadow yield $\\bar y$ (percent)")
ax[1].set_ylabel("Slope $g'(\\bar y)$")
ax[1].set_ylim(-0.03, 1.05)
ax[1].set_title("(b) Slope", loc="left", fontsize=9, color=INK)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h[1:] + h[:1], l[1:] + l[:1], frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.0),
           fontsize=8, handlelength=2.2)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(FIG / "fig_transformation.pdf")
fig.savefig(ROOT / "results" / "fig_transformation_check.png", dpi=130)
