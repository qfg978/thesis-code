#!/usr/bin/env python3
"""Numbers quoted in the text that no table, figure or other script prints, grouped by section.

Every other number in the text comes from a table (thesis/tables), a figure's data (results/exhibits), the numbers
files written by exhibits.py, data_describe.py, shadow.py, density_figure.py, or a check in results/checks.

Inputs: data/ (daily GSW yields, monthly.csv), results/v2/ (main, random-walk-mean and rolling forecasts),
results/checks/seed_check_*.csv and results/checks/bfgs_status.csv (if present).
Output: results/checks/text_numbers.txt.     Usage: python tools/text_numbers.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import data as D
import shadow
from forecast import LAM, YCOLS, FACTORS

V2 = ROOT / "results" / "v2"
CHK = ROOT / "results" / "checks"
HEAD = ["y1", "y2", "y3", "y5", "y7", "y10"]           # headline maturities
MONTH_EPISODES = [("2008-12-01", "2015-11-30"), ("2020-03-01", "2022-02-28")]   # month-ends at the bound (Ch. 5)
TARGET_EPISODES = [("2010-01-01", "2015-11-30"), ("2020-03-01", "2022-02-28")]  # target months at the bound
LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


def at_bound(idx, episodes):
    b = np.zeros(len(idx), bool)
    for a, z in episodes:
        b |= (idx >= a) & (idx <= z)
    return b


def nw_se(d, lags=3):
    """Newey-West standard error of the mean of d (centred, Bartlett weights), as in the tables."""
    d = np.asarray(d, float) - np.mean(d)
    n = len(d)
    lrv = d @ d / n + 2 * sum((1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n for k in range(1, lags + 1))
    return np.sqrt(lrv / n)


def headline(df, model, col):
    x = df[df.model == model].set_index("target").sort_index()
    return x[[f"{col}_{c}" for c in HEAD]].mean(axis=1)


def load(name):
    p = V2 / name
    return pd.read_csv(p, parse_dates=["origin", "target"]) if p.exists() else None


shadow.set_gamma(1.0)
mg = pd.read_csv(ROOT / "data" / "monthly.csv", index_col="month", parse_dates=True)
G, S = load("forecasts_qml.csv"), load("forecasts_qml_shadow.csv")

# ---------------------------------------------------------------------------------------------------------------
out("SECTION 2.1: variance of the eight daily yields explained by three components (sample of the thesis)")
y = D.load_yields().loc[D.START:D.END]
f, _ = D.daily_factors(y)
lev, chg = y.values, np.diff(y.values, axis=0)
fit = f.values @ LAM.T


def pc3(Y):
    ev = np.sort(np.linalg.eigvalsh(np.cov(Y.T)))[::-1]
    return 100 * ev[:3].sum() / ev.sum()


ns_lev = 100 * (1 - np.var(lev - fit, axis=0).sum() / np.var(lev, axis=0).sum())
ns_chg = 100 * (1 - np.var(chg - np.diff(fit, axis=0), axis=0).sum() / np.var(chg, axis=0).sum())
out(f"  first three principal components: levels {pc3(lev):.2f}%, daily changes {pc3(chg):.2f}%")
out(f"  Nelson-Siegel factors (fixed loadings): levels {ns_lev:.2f}%, daily changes {ns_chg:.2f}%")

# ---------------------------------------------------------------------------------------------------------------
out("\nSECTION 2.4: monthly factor changes at and away from the bound (month t at the bound, 108 months)")
dF = mg[FACTORS].diff().dropna()
B = at_bound(dF.index, MONTH_EPISODES)
w = D.ns_loadings([12])[0]                                  # loadings of the 1-year yield
out(f"  corr(dL, dC): at the bound {dF[B].corr().loc['L', 'C']:+.2f}, away {dF[~B].corr().loc['L', 'C']:+.2f}")
sd_b = dF[B].std()
cf = np.sqrt(w @ (np.outer(sd_b, sd_b) * dF.corr().values) @ w) * 100
real = (dF[B].values @ w).std(ddof=1) * 100
obs = mg["y1"].diff().dropna()[B].std() * 100
out(f"  factor part of the 1-year yield change, sd at the bound: with full-sample correlations {cf:.1f} bp, "
    f"with the correlations at the bound {real:.1f} bp (observed 1-year yield change: {obs:.1f} bp)")

# ---------------------------------------------------------------------------------------------------------------
out("\nSECTIONS 2.4, 5.3, 7.3: slope g'(ybar) of the transformation at month-ends at the bound (gamma = 1)")
Bm = at_bound(mg.index, MONTH_EPISODES)
slope = pd.DataFrame(shadow.g_prime(shadow.g_inv(mg[YCOLS].values)), index=mg.index, columns=YCOLS)[Bm]
out("  median: " + ", ".join(f"{c} {slope[c].median():.2f}" for c in YCOLS))
for c in ("y1", "y10"):
    out(f"  lowest, {c}: {slope[c].min():.2f} in {slope[c].idxmin():%B %Y}")
y1 = mg["y1"]
out(f"  1-year yield: highest month-end in 2016 {y1['2016'].max():.2f}%; first month-end at or above 1% after 2015: "
    f"{y1[(y1.index > '2015-12-31') & (y1 >= 1)].index[0]:%B %Y}")

# ---------------------------------------------------------------------------------------------------------------
out("\nSECTION 3.2: measurement noise")
rng = np.random.default_rng(2026)
cors = []
for _ in range(5):
    z = rng.standard_normal((400_000, 21))
    cors.append(np.corrcoef(np.log(np.abs(z.sum(1))), np.log((z ** 2).sum(1)))[0, 1])
out(f"  corr(log|x|, log RV), 21 independent normal daily changes, constant volatility: {np.mean(cors):.3f} "
    f"(5 x 400,000 draws, range {min(cors):.3f} to {max(cors):.3f})")
zz = rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], size=2_000_000)
out(f"  corr(log|z1|, log|z2|) for normal shocks with correlation 0.5: "
    f"{np.corrcoef(np.log(np.abs(zz[:, 0])), np.log(np.abs(zz[:, 1])))[0, 1]:.3f}")
H = np.pi ** 2 / 8
out(f"  largest weight on a month's innovation in A and C with beta = 0.5: {0.25 / (0.25 + H):.3f}")
s0 = np.sqrt(2 / 21)
out(f"  RV's share of the precision with d = 2 and s = sqrt(2/21) = {s0:.2f}: {100 * (4 / s0**2) / (4 / s0**2 + 1 / H):.1f}%")

out("\nSECTIONS 3.2, 6.3, 7.3: RV's share of the precision of the two measurements, (d^2/s^2) / (d^2/s^2 + 8/pi^2),")
out("  at the estimates of every window: minimum / median / maximum over the 200 windows")
lo = 100.0
for ver, df in (("Gaussian", G), ("Shadow", S)):
    for m in ("B", "D"):
        x = df[df.model == m]
        for fc in FACTORS:
            p = x[f"d_{fc}"] ** 2 / x[f"s_{fc}"] ** 2
            sh = 100 * p / (p + 1 / H)
            lo = min(lo, sh.min())
            out(f"  {ver:8s} {m} {fc}: {sh.min():5.1f} {sh.median():5.1f} {sh.max():5.1f}")
out(f"  lowest over all: {lo:.1f}%")

# ---------------------------------------------------------------------------------------------------------------
p = CHK / "bfgs_status.csv"
out("\nSECTION 3.1: BFGS termination at every tenth origin (tools/bfgs_status.py)")
if p.exists():
    bf = pd.read_csv(p)
    out(f"  {(bf.status == 0).sum()} of {len(bf)} fits stop at the gradient tolerance; largest absolute gradient "
        f"element at the other stops {bf[bf.status != 0].gnorm.max():.4f}")
else:
    out("  results/checks/bfgs_status.csv not found: run python tools/bfgs_status.py first")

# ---------------------------------------------------------------------------------------------------------------
out("\nSECTION 4.2 and Table A.1 (tab:mc): simulation error of a 200-month average relative to its Newey-West s.e.")
for ver, df in (("gaussian", G), ("shadow", S)):
    p = CHK / f"seed_check_{ver}.csv"
    if not p.exists():
        out(f"  {p.name} not found")
        continue
    sc = pd.read_csv(p)
    rms = np.sqrt(sc.groupby("origin")[["ls_DB", "crps_DB"]].std(ddof=1).pow(2).mean())
    ls_col, cr_col = ("logsT", "crpsT") if ver == "gaussian" else ("logs", "crps")
    d_ls = headline(df, "D", ls_col) - headline(df, "B", ls_col)
    d_cr = headline(df, "D", cr_col) - headline(df, "B", cr_col)
    out(f"  {ver}: D-B log score {rms['ls_DB'] / np.sqrt(200) / nw_se(d_ls):.2f}, "
        f"D-B CRPS {rms['crps_DB'] / np.sqrt(200) / nw_se(d_cr):.2f}")

# ---------------------------------------------------------------------------------------------------------------
out("\nSECTION 5.2: a fourth Nelson-Siegel factor (second curvature, Svensson), daily OLS as for three factors")
tau = np.asarray(D.MATURITIES_M, float)


def load4(lam2):
    x = lam2 * tau
    return (1 - np.exp(-x)) / x - np.exp(-x)


me_pos = np.searchsorted(y.index.values, y.index.to_series().groupby(y.index.to_period("M")).last().values)
Y = y.values
E3 = Y - fit


def fit4(lam2):
    X4 = np.column_stack([LAM, load4(lam2)])
    B4 = np.linalg.lstsq(X4, Y.T, rcond=None)[0].T
    return B4, Y - B4 @ X4.T


grid = np.round(np.arange(0.005, 0.0605, 0.005), 3)
sse = {l: (fit4(l)[1][me_pos] ** 2).sum() for l in grid}
lam2 = min(sse, key=sse.get)
B4, E4 = fit4(lam2)
grid_m = np.arange(1, 361)                                  # maturity in months
xm = lam2 * grid_m
peak = grid_m[np.argmax((1 - np.exp(-xm)) / xm - np.exp(-xm))] / 12
r3, r4 = (np.sqrt((E[me_pos] ** 2).mean(0)) * 100 for E in (E3, E4))
out(f"  decay parameter minimising the month-end sum of squared errors on a grid of 0.005: {lam2}; "
    f"loading peaks at {peak:.1f} years")
out("  RMSE of month-end fitting errors (bp), three / four factors: "
    + ", ".join(f"{c} {a:.1f}/{b:.1f}" for c, a, b in zip(YCOLS, r3, r4)))
out(f"  reduction in the month-end sum of squared fitting errors: "
    f"{100 * (1 - (E4[me_pos] ** 2).sum() / (E3[me_pos] ** 2).sum()):.0f}%")
ac = pd.DataFrame(E4[me_pos], columns=YCOLS).apply(lambda s: s.autocorr())
out(f"  first-order autocorrelation of the four-factor month-end errors: {ac.min():.2f} to {ac.max():.2f}")
out(f"  correlation of the daily curvature factor, four- and three-factor fit: "
    f"{np.corrcoef(B4[:, 2], f['C'].values)[0, 1]:.2f}")
F4 = B4[me_pos]
Xv = np.column_stack([np.ones(len(F4) - 1), F4[:-1]])
u4 = (F4[1:] - Xv @ np.linalg.lstsq(Xv, F4[1:], rcond=None)[0])[:, 3]
r2 = (u4 - u4.mean()) ** 2
r2 = r2 - r2.mean()
n = len(r2)
acf = np.array([(r2[k:] @ r2[:-k]) / (r2 @ r2) for k in range(1, 13)])
Q = n * (n + 2) * np.sum(acf ** 2 / (n - np.arange(1, 13)))
out(f"  Ljung-Box test on the squared VAR(1) innovations of the fourth factor, 12 lags: Q = {Q:.2f}, "
    f"p = {1 - chi2.cdf(Q, 12):.2f}")

# ---------------------------------------------------------------------------------------------------------------
out("\nSECTION 6.2: model D, shadow minus Gaussian (truncated)")
dG = G[G.model == "D"].set_index("target").sort_index()
dS = S[S.model == "D"].set_index("target").sort_index()
Bt = at_bound(dG.index, TARGET_EPISODES)
out("  mean gain at the bound by maturity: " + ", ".join(
    f"{c} {(dS[f'logs_{c}'] - dG[f'logsT_{c}'])[Bt].mean():.3f}" for c in YCOLS))
dd = headline(S, "D", "logs") - headline(G, "D", "logsT")
out(f"  cumulative headline gain {dd.sum():.2f}; first episode (Jan 2010 to Nov 2015) {dd['2010-01':'2015-11'].sum():.2f}; "
    f"share from months at the bound {100 * dd[Bt].sum() / dd.sum():.0f}%")
out(f"  largest single loss {dd.min():.2f} in {dd.idxmin():%B %Y}")
m20 = pd.Timestamp("2020-03-31")
out(f"  March 2020, 1-year log score: shadow {dS.loc[m20, 'logs_y1']:.1f}, truncated Gaussian {dG.loc[m20, 'logsT_y1']:.1f}; "
    f"1-year yield {mg.loc['2020-02-29', 'y1']:.2f}% at the end of February, {mg.loc['2020-03-31', 'y1']:.2f}% at the end of March")

R = load("forecasts_qml_rwmean.csv")
out("\nSECTION 6.2: six-maturity CRPS (bp), Gaussian version, VAR mean and random-walk mean")
if R is None:
    out("  forecasts_qml_rwmean.csv not found")
else:
    for m in ("M0", "A", "B", "C", "D", "RW"):
        a, b = 100 * headline(G, m, "crpsT").mean(), 100 * headline(R, m, "crpsT").mean()
        out(f"  {m:2s}: {a:.2f} -> {b:.2f} ({b - a:+.2f})")

# ---------------------------------------------------------------------------------------------------------------
GR, SR = load("forecasts_qml_roll86.csv"), load("forecasts_qml_shadow_roll86.csv")
out("\nSECTION 6.6: rolling 86-month window, model D, shadow minus Gaussian")
if GR is None or SR is None:
    out("  rolling-window forecasts not found")
else:
    g, s = headline(GR, "D", "logsT"), headline(SR, "D", "logs")
    d = s - g
    Br = at_bound(d.index, TARGET_EPISODES)
    for mth in ("2022-08-31", "2022-09-30"):
        out(f"  {pd.Timestamp(mth):%B %Y}: Gaussian D {g[mth]:.2f}, shadow D {s[mth]:.2f}, gain {d[mth]:.2f}")
    out(f"  months with Gaussian D below -8: {', '.join(f'{t:%b %Y}' for t in g.index[g < -8])}")
    out(f"  away from the bound: mean {d[~Br].mean():.4f}, median {d[~Br].median():.4f}")

# ---------------------------------------------------------------------------------------------------------------
out("\nAPPENDIX A.1: largest probability below zero of any Gaussian forecast (from logs - logsT = log P(y >= 0))")
cols = [f"logs_{c}" for c in YCOLS], [f"logsT_{c}" for c in YCOLS]
pneg = 1 - np.exp(G[cols[0]].values - G[cols[1]].values)
i, j = np.unravel_index(np.nanargmax(pneg), pneg.shape)
out(f"  {pneg.max():.2f} ({G.model.iloc[i]}, {YCOLS[j]}, target {G.target.iloc[i]:%B %Y})")

(CHK / "text_numbers.txt").write_text("\n".join(LINES) + "\n")
print("\nwrote results/checks/text_numbers.txt")
