"""
Shadow yields and shadow factors for the shadow version (Section 2.5).

Following Opschoor and van der Wel (2025), with lower bound r_LB = 0 and smoothness gamma (main specification: 1):
    observed yield   y = g(ybar) = r_LB + gamma * ell((ybar - r_LB) / gamma),   ell(v) = v Phi(v) + varphi(v)
    shadow yields    ybar_t = Lambda fbar_t + ebar_t   (Nelson-Siegel in shadow yields, which can be negative)
g is smooth and strictly increasing, maps the real line onto (r_LB, inf) and is close to the identity once ybar is
a few gamma above the bound. Its slope is g'(ybar) = Phi((ybar - r_LB) / gamma).
The fitting error is inside g, so each observed yield maps to exactly one shadow yield, ybar = g^-1(y), and the
shadow factors follow from OLS of the daily shadow yields on the loadings, as in data.py. The VAR, the volatility
models and the forecasts then run unchanged on the shadow factors, and the density of an observed yield follows by
change of variables, p_y(y) = p_ybar(g^-1(y)) / g'(g^-1(y)) (eq:shadow-density). Opschoor and van der Wel estimate
in one step with the extended Kalman filter; this is the two-step version described in Section 2.5.

Usage:  python shadow.py [--gamma 0.5|1|2|3]       (needs data/monthly.csv from data.py)
Output: data/monthly_shadow[_g<gamma>].csv, with the same columns as monthly.csv: shadow factors and their RV,
while the y-columns stay the observed yields.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from data import load_yields, load_move, ns_loadings, MATURITIES_M, MATURITIES_Y, START, END

DATA = Path(__file__).parent / "data"
R_LB, GAMMA = 0.0, 1.0           # percent; gamma = 1 is the main specification (robustness: --gamma)


def set_gamma(gamma):
    """Change the smoothness used by g, g_prime and g_inv when they are called without gamma."""
    global GAMMA
    GAMMA = float(gamma)


def gamma_suffix(gamma):
    """File-name suffix: '' for the main specification, '_g0.5' etc. otherwise."""
    return "" if float(gamma) == 1.0 else f"_g{float(gamma):g}"


def g(ybar, r_lb=R_LB, gamma=None):
    """Shadow yield -> observed yield."""
    gamma = GAMMA if gamma is None else gamma
    x = (np.asarray(ybar, float) - r_lb) / gamma
    return r_lb + gamma * (x * norm.cdf(x) + norm.pdf(x))


def g_prime(ybar, r_lb=R_LB, gamma=None):
    """Slope of g: how much an observed yield moves per unit move in the shadow yield."""
    gamma = GAMMA if gamma is None else gamma
    return norm.cdf((np.asarray(ybar, float) - r_lb) / gamma)


def g_inv(y, r_lb=R_LB, gamma=None, iters=200):
    """Observed yield -> shadow yield, by bisection (vectorised; g is strictly increasing)."""
    gamma = GAMMA if gamma is None else gamma
    y = np.asarray(y, float)
    if np.any(y <= r_lb):
        raise ValueError("g^-1 is only defined for yields above the lower bound")
    lo = np.full(y.shape, r_lb - 20 * gamma)     # g(lo) is essentially r_lb
    hi = np.maximum(y, r_lb) + gamma             # g(x) >= x, so g(hi) > y
    for _ in range(iters):
        mid = (lo + hi) / 2
        above = g(mid, r_lb, gamma) > y
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return (lo + hi) / 2


def shadow_daily(y):
    """Daily shadow yields and OLS shadow factors."""
    ybar = pd.DataFrame(g_inv(y.values), index=y.index, columns=y.columns)
    X = ns_loadings(MATURITIES_M)
    B = np.linalg.solve(X.T @ X, X.T @ ybar.values.T).T
    return ybar, pd.DataFrame(B, index=y.index, columns=["L", "S", "C"])


def build_monthly_shadow(y, f):
    rv = f.diff().pow(2).resample("ME").sum()
    rv.columns = ["RV_" + c for c in rv.columns]
    move = load_move()
    out = pd.concat([y.resample("ME").last(), f.resample("ME").last(), rv,
                     move.resample("ME").last().rename("MOVE"),
                     move.index.to_series().resample("ME").last().rename("MOVE_date")], axis=1).loc[START:END]
    out["logMOVE"] = np.log(out["MOVE"])
    out.index.name = "month"
    if out.isna().any().any():
        raise ValueError("missing values in the monthly shadow dataset")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=1.0, help="smoothness in percentage points (main: 1)")
    set_gamma(ap.parse_args().gamma)
    y = load_yields().loc[START:END]
    ybar, fs = shadow_daily(y)
    X = ns_loadings(MATURITIES_M)
    # Gaussian factors for comparison (data.py)
    fg = pd.DataFrame(np.linalg.solve(X.T @ X, X.T @ y.values.T).T, index=y.index, columns=["L", "S", "C"])

    zlb = [("2008-12-16", "2015-12-16"), ("2020-03-15", "2022-03-16")]
    at_bound = pd.Series(False, index=y.index)
    for a, b in zlb:
        at_bound.loc[a:b] = True

    print(f"STABILITY REPORT, smooth shadow-rate DNS (r_LB = 0, gamma = {GAMMA:g}), daily", y.index[0].date(), "to", y.index[-1].date())

    rt = np.abs(g(ybar.values) - y.values).max()
    print(f"\n1. Round trip g(g^-1(y)) - y: max abs error {rt:.1e} (should be ~0)")

    fit_g = (y.values - fg.values @ X.T)
    fit_s = (y.values - g(fs.values @ X.T))
    rm = lambda e, m: np.sqrt((e[m] ** 2).mean(0)) * 100
    tab = pd.DataFrame({"Gaussian, at bound": rm(fit_g, at_bound.values), "shadow, at bound": rm(fit_s, at_bound.values),
                        "Gaussian, away": rm(fit_g, ~at_bound.values), "shadow, away": rm(fit_s, ~at_bound.values)},
                       index=y.columns).T
    print("\n2. Cross-sectional fit of OBSERVED yields, RMSE in basis points")
    print(tab.round(1).to_string())

    slope = g_prime(ybar.values)
    print("\n3. Slope g'(ybar) by maturity (1 = no compression; small = noise in y is amplified 1/g' times)")
    print(pd.DataFrame({"at bound: median": np.median(slope[at_bound.values], 0),
                        "at bound: min": slope[at_bound.values].min(0),
                        "away: median": np.median(slope[~at_bound.values], 0)},
                       index=y.columns).T.round(3).to_string())

    ss = fs["L"] + fs["S"]
    print("\n4. Shadow short rate L+S (percent): lowest values and where")
    print(f"   2008-15: min {ss.loc['2008-12':'2015-12'].min():.2f} on {ss.loc['2008-12':'2015-12'].idxmin().date()}, "
          f"median {ss.loc['2008-12':'2015-12'].median():.2f}")
    print(f"   2020-22: min {ss.loc['2020-03':'2022-03'].min():.2f} on {ss.loc['2020-03':'2022-03'].idxmin().date()}, "
          f"median {ss.loc['2020-03':'2022-03'].median():.2f}")
    print(f"   Gaussian L+S at the same dates: 2008-15 min {(fg.L + fg.S).loc['2008-12':'2015-12'].min():.2f}, "
          f"2020-22 min {(fg.L + fg.S).loc['2020-03':'2022-03'].min():.2f}")

    print("\n5. Daily factor changes: sd (percentage points), shadow vs Gaussian")
    dS, dG = fs.diff().dropna(), fg.diff().dropna()
    m = at_bound.loc[dS.index].values
    print(pd.DataFrame({"shadow at bound": dS[m].std(), "Gaussian at bound": dG[m].std(),
                        "ratio at bound": dS[m].std() / dG[m].std(),
                        "shadow away": dS[~m].std(), "Gaussian away": dG[~m].std(),
                        "ratio away": dS[~m].std() / dG[~m].std()}).T.round(3).to_string())

    print("\n6. Spikes: largest absolute daily shadow-factor changes and their size relative to the factor's daily sd")
    for c in ["L", "S", "C"]:
        top = dS[c].abs().sort_values(ascending=False).head(3)
        print(f"   {c}: " + "  ".join(f"{d.date()} {dS[c][d]:+.2f} ({abs(dS[c][d]) / dS[c].std():.0f} sd)" for d in top.index))

    ms = build_monthly_shadow(y, fs)
    mg = pd.read_csv(DATA / "monthly.csv", index_col="month", parse_dates=True)
    print("\n7. Monthly RV: share of each month's RV coming from its single largest day (median / 90th percentile)")
    for c in ["L", "S", "C"]:
        d2 = dS[c] ** 2
        share = d2.groupby(d2.index.to_period("M")).max() / d2.groupby(d2.index.to_period("M")).sum()
        d2g = dG[c] ** 2
        shg = d2g.groupby(d2g.index.to_period("M")).max() / d2g.groupby(d2g.index.to_period("M")).sum()
        print(f"   {c}: shadow {share.median():.2f} / {share.quantile(0.9):.2f}   Gaussian {shg.median():.2f} / {shg.quantile(0.9):.2f}")
    print("\n8. Correlation of monthly log RV, shadow vs Gaussian factors: " +
          "  ".join(f"{c} {np.corrcoef(np.log(ms['RV_' + c]), np.log(mg['RV_' + c]))[0, 1]:.2f}" for c in ["L", "S", "C"]))

    fname = f"monthly_shadow{gamma_suffix(GAMMA)}.csv"
    ms.to_csv(DATA / fname)
    print(f"\nSaved data/{fname} ({len(ms)} months)")
