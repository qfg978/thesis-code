"""
Numbers, table and figure for the data chapter.

Reads data/monthly.csv (from data.py) and the daily GSW yields, and writes
  results/data_describe.txt         every number quoted in the data chapter
  thesis/figures/fig_data.pdf       Figure: yields, and MOVE against realized volatility
  thesis/tables/tab_desc.tex        Table: descriptive statistics (monthly)
  thesis/tables/tab_maturity.tex    Table: Nelson-Siegel fit and realized volatility by maturity

Lower-bound months: month-ends inside the Fed's 0-0.25% target range,
16 Dec 2008 - 16 Dec 2015 and 15 Mar 2020 - 16 Mar 2022.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_yields, daily_factors, ns_loadings, MATURITIES_M, MATURITIES_Y, START, END

ROOT = Path(__file__).parent
OUT_TXT = ROOT / "results" / "data_describe.txt"
FIG = ROOT / "thesis" / "figures"
TAB = ROOT / "thesis" / "tables"
BOUND = [("2008-12-16", "2015-12-16"), ("2020-03-15", "2022-03-16")]
YC = [f"y{m}" for m in MATURITIES_Y]

lines = []
def say(s=""):
    print(s)
    lines.append(s)


def at_bound(index):
    m = np.zeros(len(index), bool)
    for a, b in BOUND:
        m |= (index >= a) & (index <= b)
    return pd.Series(m, index=index)


d = pd.read_csv(ROOT / "data" / "monthly.csv", index_col="month", parse_dates=True)
zb = at_bound(d.index)
y_all = load_yields()
y = y_all.loc["2002-10-01":END]                       # October 2002 gives the first change in November
f, _ = daily_factors(y)
dy, df = y.diff().loc[START:END], f.diff().loc[START:END]

# ---------------------------------------------------------------- sample
say(f"Months: {len(d)} ({d.index[0]:%b %Y} to {d.index[-1]:%b %Y}); at the bound: {zb.sum()}, away: {(~zb).sum()}")
say(f"GSW yields at all eight maturities available from {y_all.index[0]:%d %b %Y}")
n = df["L"].resample("ME").count()
say(f"Daily changes per month: mean {n.mean():.1f}, min {n.min()}, max {n.max()}")
ys = y_all.loc[START:END]
say(f"Lowest daily yield in sample: 1y {ys.y1.min() * 100:.1f} bp on {ys.y1.idxmin():%d %b %Y}; "
    f"no yield at any maturity is at or below zero: {bool((ys > 0).all().all())}")
say("Median month-end yield at the bound (percent): " +
    ", ".join(f"{c} {d.loc[zb, c].median():.2f}" for c in ["y1", "y2", "y5", "y10"]))
say("Months with the 1y yield below 0.25%: " f"{(d.y1 < 0.25).sum()}, below 0.50%: {(d.y1 < 0.5).sum()}")

# ---------------------------------------------------------------- Nelson-Siegel fit
X = ns_loadings(MATURITIES_M)
E = d[YC].values - d[["L", "S", "C"]].values @ X.T
rmse = lambda m: np.sqrt((E[m] ** 2).mean(0)) * 100
fit = pd.DataFrame({"Full sample": rmse(np.ones(len(d), bool)), "At the bound": rmse(zb.values),
                    "Away": rmse(~zb.values)}, index=MATURITIES_Y).T
say("\nNelson-Siegel fit, RMSE of month-end fitting errors (bp):\n" + fit.round(1).to_string())
say("First-order autocorrelation of monthly fitting errors: " +
    ", ".join(f"{m}y {pd.Series(E[:, j]).autocorr(1):.2f}" for j, m in enumerate(MATURITIES_Y)))
tau = np.linspace(0.1, 400, 40000)
cl = ns_loadings(tau)[:, 2]
say(f"Curvature loading: max {cl.max():.3f} at {tau[cl.argmax()]:.1f} months")
short = d.L + d.S
say(f"L + S (instantaneous short rate implied by the factors): negative in {(short < 0).sum()} months "
    f"(all at the bound: {bool(zb[short < 0].all())}), minimum {short.min():.2f} in {short.idxmin():%b %Y}")

# ---------------------------------------------------------------- RV
say("\nFirst-order autocorrelation of daily changes: factors " +
    ", ".join(f"{c} {df[c].autocorr(1):.3f}" for c in "LSC") +
    "; yields " + ", ".join(f"{c} {dy[c].autocorr(1):.3f}" for c in YC))
say(f"Sampling sd of log RV under constant volatility, sqrt(2/N) with N = 21: {np.sqrt(2 / 21):.2f}")
lrv = {c: np.log(d["RV_" + c]) for c in "LSC"}

# ---------------------------------------------------------------- MOVE
vol = np.sqrt(12 * dy.pow(2).resample("ME").sum()) * 100       # realized volatility, bp per year
vol = vol.loc[d.index]
say(f"\nMOVE month-end: mean {d.MOVE.mean():.1f}, min {d.MOVE.min():.1f} ({d.MOVE.idxmin():%b %Y}), "
    f"max {d.MOVE.max():.1f} ({d.MOVE.idxmax():%b %Y})")
say(f"Realized volatility of the 10y yield (bp per year): mean {vol.y10.mean():.1f}")
say("Mean realized volatility, bp per year, at the bound / away:")
rvol = pd.DataFrame({"At the bound": vol[zb].mean(), "Away": vol[~zb].mean()}).T
rvol.columns = MATURITIES_Y
say(rvol.round(1).to_string())
say(f"MOVE mean at the bound {d.MOVE[zb].mean():.1f}, away {d.MOVE[~zb].mean():.1f}")
say("Correlation with next month's log RV of each factor:")
for c in "LSC":
    say(f"  {c}: log MOVE this month {d.logMOVE.corr(lrv[c].shift(-1)):.2f}   "
        f"log RV this month {lrv[c].corr(lrv[c].shift(-1)):.2f}")
say(f"  10y realized vol (logs): log MOVE this month {d.logMOVE.corr(np.log(vol.y10).shift(-1)):.2f}   "
    f"own value this month {np.log(vol.y10).corr(np.log(vol.y10).shift(-1)):.2f}")
gsw_last = y_all.index.to_series().resample("ME").last().loc[START:END]
stale = d.index[pd.to_datetime(d.MOVE_date).values < gsw_last.values]
say("Months where the last MOVE close is before the last GSW day: " +
    ", ".join(f"{t:%b %Y} (MOVE {pd.Timestamp(d.MOVE_date[t]):%d %b}, GSW {gsw_last[t]:%d %b})" for t in stale))

OUT_TXT.write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- tables
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def row(label, x, chg=True):
    cells = [x.mean(), x.std(), x.min(), x.max(), x.autocorr(1), x.autocorr(12)]
    s = " & ".join(f"{v:.2f}" for v in cells)
    s += f" & {x.diff().std() * 100:.1f}" if chg else " & "
    return f"{label} & {s} \\\\"


body = [r"\multicolumn{8}{l}{\emph{Panel A: zero-coupon yields (percent)}} \\"]
body += [row(f"{m}-year", d[f"y{m}"]) for m in MATURITIES_Y]
body += [r"\addlinespace", r"\multicolumn{8}{l}{\emph{Panel B: Nelson--Siegel factors (percent)}} \\"]
body += [row(f"${nm}_t$", d[c]) for nm, c in [("L", "L"), ("S", "S"), ("C", "C")]]
body += [r"\addlinespace", r"\multicolumn{8}{l}{\emph{Panel C: volatility measures}} \\"]
body += [row(f"$\\log RV_{{{c},t}}$", lrv[c], chg=False) for c in "LSC"]
body += [row(r"$MOVE_t$", d.MOVE, chg=False), row(r"$\log MOVE_t$", d.logMOVE, chg=False)]
(TAB / "tab_desc.tex").write_text("\n".join([
    r"\begin{tabular}{l rrrrrr r}", r"\toprule",
    r" & Mean & SD & Min & Max & $\rho_1$ & $\rho_{12}$ & SD $\Delta$ (bp) \\", r"\midrule",
    *body, r"\bottomrule", r"\end{tabular}"]) + "\n")

hdr = " & ".join(f"{m}y" for m in MATURITIES_Y)
rows_fit = [f"{k} & " + " & ".join(f"{v:.1f}" for v in fit.loc[k]) + r" \\" for k in fit.index]
rows_vol = [f"{k} & " + " & ".join(f"{v:.0f}" for v in rvol.loc[k]) + r" \\" for k in rvol.index]
(TAB / "tab_maturity.tex").write_text("\n".join([
    r"\begin{tabular}{l rrrrrrrr}", r"\toprule", f" & {hdr} \\\\", r"\midrule",
    r"\multicolumn{9}{l}{\emph{Panel A: Nelson--Siegel fitting errors, RMSE (basis points)}} \\",
    *rows_fit, r"\addlinespace",
    r"\multicolumn{9}{l}{\emph{Panel B: mean realized volatility (basis points per year)}} \\",
    *rows_vol, r"\bottomrule", r"\end{tabular}"]) + "\n")

# ---------------------------------------------------------------- figure
BLUE, ORANGE, AQUA, INK, MUTED, SHADE = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, ax = plt.subplots(2, 1, figsize=(6.3, 5.8), sharex=True)


def shade(a):
    for i, (s, e) in enumerate(BOUND):
        a.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=SHADE, lw=0, zorder=0,
                  label="Fed target range 0 to 0.25%" if i == 0 else None)
    a.grid(axis="y", color="#d9d8d4", lw=0.4)
    a.spines[["top", "right"]].set_visible(False)


shade(ax[0])
for c, col, ls, lab in [("y30", AQUA, (0, (5, 1.5)), "30-year"), ("y10", ORANGE, "-", "10-year"),
                        ("y1", BLUE, "-", "1-year")]:
    ax[0].plot(d.index, d[c], color=col, lw=1.4, ls=ls, label=lab)
ax[0].set_ylabel("Yield (percent)")
ax[0].set_ylim(0, 6.5)
ax[0].set_title("(a)", loc="left", fontsize=9, color=INK)
h, l = ax[0].get_legend_handles_labels()
ax[0].legend(h[1:][::-1] + h[:1], l[1:][::-1] + l[:1], frameon=False, ncol=4, loc="lower right",
             bbox_to_anchor=(1, 0.99), fontsize=8, handlelength=2.2, borderaxespad=0)

shade(ax[1])
ax[1].plot(d.index, vol.y1, color=AQUA, lw=1.0, ls=(0, (5, 1.5)), label="Realized, 1-year")
ax[1].plot(d.index, vol.y10, color=ORANGE, lw=1.0, label="Realized, 10-year")
ax[1].plot(d.index, d.MOVE, color=BLUE, lw=1.6, label="MOVE")
ax[1].set_ylabel("Basis points per year")
ax[1].set_ylim(0, 1.05 * max(vol.y1.max(), vol.y10.max(), d.MOVE.max()))
ax[1].set_title("(b)", loc="left", fontsize=9, color=INK)
h, l = ax[1].get_legend_handles_labels()
ax[1].legend(h[1:][::-1], l[1:][::-1], frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 0.99),
             fontsize=8, handlelength=2.2, borderaxespad=0)
ax[1].set_xlim(d.index[0], d.index[-1])
fig.tight_layout(h_pad=1.2)
fig.savefig(FIG / "fig_data.pdf")
fig.savefig(ROOT / "results" / "fig_data_check.png", dpi=110)
print(f"\nWrote {OUT_TXT.name}, figures/fig_data.pdf, tables/tab_desc.tex, tables/tab_maturity.tex")
