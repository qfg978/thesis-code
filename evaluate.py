"""
Evaluation tools used by exhibits.py (Section 4.3), and a plain-text summary of one forecast run.

Conventions:
  Headline log score: average log score over the 1-, 2-, 3-, 5-, 7- and 10-year yields. Gaussian version: densities
  truncated at zero (logsT_, crpsT_, PIT of the truncated density); shadow version: no mass below the bound. The
  joint log score and the quantile backtest use the untruncated Gaussian distribution.
  Bound dating: a target month is at the bound when the federal funds target range at its month-end is 0-0.25%:
  Jan 2010-Nov 2015 and Mar 2020-Feb 2022 (95 months); away: Dec 2015-Feb 2020 and Mar 2022 on (105). Counting the
  liftoff months Dec 2015 and Mar 2022 as bound months (BOUND_CALENDAR, 97/103) is a sensitivity check.
  Bound and away means and their contrast come from one regression on the full chronological series,
  d = a + b B + u, with Newey-West standard errors (3 lags), so episodes years apart are never treated as adjacent
  months. Single episodes are contiguous and use the subsample directly. The t-statistics are descriptive
  (Section 4.3): D nests B and the window expands.

Usage:  python evaluate.py forecasts_qml   (summary of results/v2/forecasts_qml.csv -> results/v2/evaluation_<name>.txt)
The summary also contains exploratory breakdowns that the thesis does not report.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

RESULTS = Path(__file__).parent / "results" / "v2"
MODELS = ["RW", "M0", "A", "B", "C", "D"]
HEADLINE = ["y1", "y2", "y3", "y5", "y7", "y10"]
ALL_MAT = HEADLINE + ["y20", "y30"]
PERIODS = {
    "Full sample": [("2010-01-01", "2026-12-31")],
    "Jan 2010-Nov 2015 (bound)": [("2010-01-01", "2015-11-30")],
    "Dec 2015-Feb 2020": [("2015-12-01", "2020-02-29")],
    "Mar 2020-Feb 2022 (bound)": [("2020-03-01", "2022-02-28")],
    "Mar 2022 on": [("2022-03-01", "2026-12-31")],
    # pooled groups: means and t from the full-series regression (see group_stats)
    "At the bound": [("2010-01-01", "2015-11-30"), ("2020-03-01", "2022-02-28")],
    "Away from the bound": [("2015-12-01", "2020-02-29"), ("2022-03-01", "2026-12-31")],
}
POOLED = {"At the bound": 1, "Away from the bound": 0}
BOUND = PERIODS["At the bound"]
BOUND_CALENDAR = [("2010-01-01", "2015-12-31"), ("2020-03-01", "2022-03-31")]   # sensitivity (97/103)


def sel(x, ranges):
    """Rows of x (indexed by target month) that fall in any of the date ranges."""
    return pd.concat([x.loc[a:b] for a, b in ranges])
PAIRS = [("D", "B", "MOVE beyond RV (main test)"), ("B", "A", "RV beyond SV"),
         ("C", "A", "MOVE beyond SV"), ("D", "C", "RV beyond MOVE"),
         ("A", "M0", "SV vs constant variance"), ("B", "RW", "B vs random walk"),
         ("D", "RW", "D vs random walk")]


def nw_t(x, lags=3):
    """Mean of x and its Newey-West t-statistic."""
    x = np.asarray(x, float)
    if len(x) < 10:
        return np.nan, np.nan
    e = x - x.mean()
    n = len(x)
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    if s <= 1e-20:                  # a series that never varies (e.g. no rescaling in the shadow run)
        return x.mean(), np.nan
    return x.mean(), x.mean() / np.sqrt(s / n)


def hac_ols(y, X, lags=3):
    """OLS coefficients and Newey-West t-statistics (Bartlett weights)."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    Xe = X * (y - X @ b)[:, None]
    S = Xe.T @ Xe
    for k in range(1, lags + 1):
        G = Xe[k:].T @ Xe[:-k]
        S += (1 - k / (lags + 1)) * (G + G.T)
    XXi = np.linalg.inv(X.T @ X)
    return b, b / np.sqrt(np.diag(XXi @ S @ XXi))


def bound_dummy(index, ranges=None):
    """1 for target months at the bound (default dating: BOUND), 0 otherwise."""
    ranges = BOUND if ranges is None else ranges
    B = np.zeros(len(index))
    for a, b in ranges:
        B += (index >= pd.Timestamp(a)) & (index <= pd.Timestamp(b))
    return B


def group_stats(dlt, lags=3, ranges=None):
    """Mean away, mean at the bound and their contrast, each with its Newey-West t, from regressions on
    the full chronological series: d = a*(1-B) + c*B + u and d = a + b*B + u (b = c - a)."""
    dlt = dlt.dropna()
    B = bound_dummy(dlt.index, ranges)
    (a, c), (ta, tc) = hac_ols(dlt.values, np.column_stack([1 - B, B]), lags)
    (_, b), (_, tb) = hac_ols(dlt.values, np.column_stack([np.ones(len(B)), B]), lags)
    return {"away": (a, ta), "bound": (c, tc), "contrast": (b, tb), "n": (int((1 - B).sum()), int(B.sum()))}


def mean_t(x, period, lags=3):
    """Mean and Newey-West t of a monthly series over a period: pooled groups via group_stats on the
    full series, contiguous episodes via the subsample."""
    if period in POOLED:
        return group_stats(x, lags)["bound" if POOLED[period] else "away"]
    return nw_t(sel(x, PERIODS[period]), lags)


def fmt(mean_t):
    return f"{mean_t[0]:+.3f} [{mean_t[1]:+.2f}]"


def kupiec_christoffersen(hits, p):
    """p-values: Kupiec (right number of breaches) and Christoffersen (no clustering)."""
    hits = np.asarray(hits, int)
    n, x = len(hits), hits.sum()
    pi = x / n
    lr_uc = -2 * (xlogy(n - x, 1 - p) + xlogy(x, p) - xlogy(n - x, 1 - pi) - xlogy(x, pi))
    a, b = hits[:-1], hits[1:]
    n00, n01 = np.sum((a == 0) & (b == 0)), np.sum((a == 0) & (b == 1))
    n10, n11 = np.sum((a == 1) & (b == 0)), np.sum((a == 1) & (b == 1))
    p0 = n01 / max(n00 + n01, 1)
    p1 = n11 / max(n10 + n11, 1)
    p_all = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr_ind = -2 * (xlogy(n00 + n10, 1 - p_all) + xlogy(n01 + n11, p_all)
                   - xlogy(n00, 1 - p0) - xlogy(n01, p0) - xlogy(n10, 1 - p1) - xlogy(n11, p1))
    return 1 - chi2.cdf(lr_uc, 1), 1 - chi2.cdf(lr_ind, 1)


def main(name="forecasts"):
    f = pd.read_csv(RESULTS / f"{name}.csv", parse_dates=["origin", "target"])
    v3 = RESULTS.parent / "v3" / f"{name}.csv"
    if v3.exists():                       # exact 90% interval quantiles from the rerun with --outdir v3
        q = pd.read_csv(v3, parse_dates=["origin"])
        qc = [c for c in q.columns if c.startswith(("q05_", "q95_"))]
        f = f.merge(q[["origin", "model"] + qc], on=["origin", "model"], how="left")
        if f[qc].isna().any().any():      # rerun not finished: do not mix exact and missing widths
            f = f.drop(columns=qc)
    f["primary"] = f[[f"logsT_{c}" for c in HEADLINE]].mean(axis=1)
    for c in ALL_MAT:
        # P(y < 0) under the forecast, recovered from the two log scores:
        # logsT = logs - log P(y >= 0)  =>  P(y >= 0) = exp(logs - logsT)
        f[f"pneg_{c}"] = 1 - np.exp(f[f"logs_{c}"] - f[f"logsT_{c}"])
        # PIT of the density truncated at zero (same truncation as the log score)
        f[f"pitT_{c}"] = (f[f"pit_{c}"] - f[f"pneg_{c}"]) / (1 - f[f"pneg_{c}"])
    w = {m: g.set_index("target").sort_index() for m, g in f.groupby("model")}
    lines = []

    def show(s=""):
        print(s)
        lines.append(str(s))

    n = len(w["D"])
    show(f"{n} forecast months, {w['D'].index[0]:%b %Y} to {w['D'].index[-1]:%b %Y}\n")

    show("PRIMARY: average log score over 1-10y, truncated at zero (higher is better)")
    tab = pd.DataFrame({p: {m: sel(w[m], r)["primary"].mean() for m in MODELS}
                        for p, r in PERIODS.items()}).T
    tab["months"] = [len(sel(w["D"], r)) for r in PERIODS.values()]
    show(tab.round(3).to_string())

    show("\nDIFFERENCES IN THE PRIMARY SCORE: mean per month [Newey-West t]")
    show("  (pooled bound/away: mean and t from one regression on the full chronological series)")
    rows = {}
    for m1, m2, label in PAIRS:
        rows[f"{m1}-{m2}  {label}"] = {
            p: fmt(mean_t(w[m1]["primary"] - w[m2]["primary"], p))
            for p in PERIODS}
    show(pd.DataFrame(rows).T.to_string())

    # truncated score = raw score - log P(y >= 0), so for D vs B, exactly:
    #   D-B (truncated) = D-B (raw density)  -  [log P_D(y>=0) - log P_B(y>=0)]
    # the second term is how much of the difference comes only from the rescaling at zero
    show("\nDECOMPOSITION OF D-B, primary score: raw-density part and rescaling part [t]")
    for m in ["B", "D"]:
        raw = w[m][[f"logs_{c}" for c in HEADLINE]].values
        trunc = w[m][[f"logsT_{c}" for c in HEADLINE]].values
        w[m]["p_logs"] = raw.mean(axis=1)                  # untruncated score, 1-10y average
        w[m]["p_renorm"] = (trunc - raw).mean(axis=1)      # = -log P(y >= 0), averaged
    rows = {}
    for p, r in PERIODS.items():
        dB, dD = w["B"], w["D"]
        rows[p] = {"truncated (primary)": fmt(mean_t(dD["primary"] - dB["primary"], p)),
                   "raw density": fmt(mean_t(dD["p_logs"] - dB["p_logs"], p)),
                   "rescaling at zero": fmt(mean_t(dD["p_renorm"] - dB["p_renorm"], p))}
    show(pd.DataFrame(rows).T.to_string())
    show("  truncated = raw density + rescaling (the rescaling term is -[log P_D(y>=0) - log P_B(y>=0)])")

    # is the gain at the bound different from the gain away from it? regress the monthly score
    # difference on a constant and a ZLB dummy; Newey-West (3 lags) t on the dummy
    def zlb_contrast(dlt, lags, ranges=None):
        """Coefficient on the bound dummy (bound minus away) and its Newey-West t."""
        g = group_stats(dlt, lags, ranges)
        return g["contrast"]

    show("\nAT vs AWAY FROM THE BOUND (95/105 target months): away mean, bound mean, contrast [Newey-West t, 3 lags]")
    for m1, m2, label in PAIRS[:4]:
        g = group_stats(w[m1]["primary"] - w[m2]["primary"], 3)
        gc = group_stats(w[m1]["primary"] - w[m2]["primary"], 3, BOUND_CALENDAR)
        show(f"  {m1}-{m2}  {label:28s} away {fmt(g['away'])}  bound {fmt(g['bound'])}  contrast {fmt(g['contrast'])}"
             f"   | calendar dating 97/103: contrast {fmt(gc['contrast'])}")

    show("\nBANDWIDTH CHECK: t-statistics with 3 / 6 / 12 Newey-West lags (all reported, none selected)")
    dDB = (w["D"]["primary"] - w["B"]["primary"]).dropna()
    show("  D-B full sample mean:        " + "  ".join(f"[{nw_t(dDB, L)[1]:+.2f}]" for L in (3, 6, 12)))
    show("  D-B bound-minus-away contrast: " + "  ".join(f"[{zlb_contrast(dDB, L)[1]:+.2f}]" for L in (3, 6, 12)))

    # (i) influence of one month, flagged in advance: March 2020 (forecast made end-Feb 2020,
    #     before rates reached the bound)
    ex = dDB.drop(pd.Timestamp("2020-03-31"), errors="ignore")
    show("\nEXCLUDING MARCH 2020 (single month, flagged in advance)")
    show(f"  D-B full sample: {fmt(nw_t(ex))}   Mar 2020-Mar 2022 without it: "
         f"{fmt(nw_t(sel(ex, PERIODS['Mar 2020-Feb 2022 (bound)'])))}")
    show("  D-B bound-minus-away contrast: " + "  ".join(
        f"{zlb_contrast(ex, L)[0]:+.3f} [{zlb_contrast(ex, L)[1]:+.2f}]" for L in (3, 6, 12)) + "  (3/6/12 lags)")

    # (ii) does MOVE help when the options market signals rising uncertainty? D-B by tercile of
    #      the change in log MOVE over the origin month (known at the forecast date)
    md = pd.read_csv(Path(__file__).parent / "data" / "monthly.csv", index_col="month", parse_dates=True)
    dmove = md["logMOVE"].diff()
    chg = pd.Series(dmove.reindex(w["D"]["origin"].values).values, index=w["D"].index)
    # bound status at the ORIGIN (when the forecast is made), from the Fed's 0-0.25% target range:
    # 16 Dec 2008 - 16 Dec 2015 and 15 Mar 2020 - 16 Mar 2022, so month-ends Dec 2008-Nov 2015
    # and Mar 2020-Feb 2022. March 2020's forecast (origin end-Feb 2020) is therefore NOT at the bound.
    org = pd.DatetimeIndex(w["D"]["origin"].values)
    zo = pd.Series((((org >= "2008-12-01") & (org <= "2015-11-30")) |
                    ((org >= "2020-03-01") & (org <= "2022-02-28"))).astype(float), index=w["D"].index)
    terc = pd.qcut(chg, 3, labels=["falling", "middle", "rising"])
    show("\nD-B BY TERCILE OF THE CHANGE IN log MOVE OVER THE ORIGIN MONTH, x BOUND STATUS AT THE ORIGIN")
    show("  mean [Newey-West t] (months); descriptive only, cells are small and not consecutive")
    rows = {}
    for lab in ["falling", "middle", "rising"]:
        r = {"change in log MOVE": f"{chg[terc == lab].min():+.2f} to {chg[terc == lab].max():+.2f}"}
        for nm, msk in [("all", terc == lab), ("origin at bound", (terc == lab) & (zo == 1)),
                        ("origin away", (terc == lab) & (zo == 0))]:
            s = dDB[msk]
            r[nm] = f"{fmt(nw_t(s))} ({len(s)})"
        rows[lab] = r
    show(pd.DataFrame(rows).T.to_string())

    # one fixed regression (specified before looking):
    #   d_{t+1} = a + b Z_t + g dlogMOVE_t + k Z_t dlogMOVE_t + e,  Newey-West (3/6/12 lags)
    X = np.column_stack([np.ones(len(dDB)), zo, chg, zo * chg])
    ok = ~np.isnan(X).any(axis=1)
    X, yv = X[ok], dDB.values[ok]
    b = np.linalg.lstsq(X, yv, rcond=None)[0]
    show("\nREGRESSION: D-B = a + b*Z(origin at bound) + g*dlogMOVE + k*Z*dlogMOVE   [Newey-West t: 3 / 6 / 12 lags]")
    for L in (3, 6, 12):
        Xe = X * (yv - X @ b)[:, None]
        S = Xe.T @ Xe
        for k in range(1, L + 1):
            G = Xe[k:].T @ Xe[:-k]
            S += (1 - k / (L + 1)) * (G + G.T)
        XXi = np.linalg.inv(X.T @ X)
        tt = b / np.sqrt(np.diag(XXi @ S @ XXi))
        if L == 3:
            show("  " + "  ".join(f"{nm} {v:+.3f}" for nm, v in zip(["a", "b (bound)", "g (dMOVE)", "k (bound x dMOVE)"], b)))
        show(f"  t ({L:2d} lags): " + "  ".join(f"{v:+.2f}" for v in tt))
    show("  exploratory: the hypothesis was formed on this evaluation sample")

    show("\nPROBABILITY BELOW ZERO in the forecasts (average, model D), by period")
    show(pd.DataFrame({p: {c: sel(w["D"], r)[f"pneg_{c}"].mean() for c in ALL_MAT[:5]}
                       for p, r in PERIODS.items()}).T.round(3).to_string())

    show("\nD minus B BY MATURITY, truncated log score [t], full sample")
    show("  ".join(f"{c}: {fmt(nw_t(w['D'][f'logsT_{c}'] - w['B'][f'logsT_{c}']))}" for c in ALL_MAT))
    show("\nD minus B BY MATURITY, untruncated log score [t], full sample (robustness)")
    show("  ".join(f"{c}: {fmt(nw_t(w['D'][f'logs_{c}'] - w['B'][f'logs_{c}']))}" for c in ALL_MAT))

    # truncated CRPS if the forecast file has it (runs made after it was added), else untruncated
    cr = "crpsT" if "crpsT_y1" in f.columns else "crps"
    show(f"\nCRPS RELATIVE TO MODEL B (below 1 = better), full sample, "
         f"{'truncated at zero' if cr == 'crpsT' else 'untruncated (older run)'}")
    show(pd.DataFrame({m: [w[m][f"{cr}_{c}"].mean() / w["B"][f"{cr}_{c}"].mean() for c in ALL_MAT]
                       for m in MODELS}, index=ALL_MAT).T.round(3).to_string())

    show("\n90% INTERVAL COVERAGE (share of outcomes inside; target 0.90), full sample")
    show("  densities truncated at zero, as in the log score")
    show(pd.DataFrame({m: [((w[m][f"pitT_{c}"] > 0.05) & (w[m][f"pitT_{c}"] < 0.95)).mean() for c in ALL_MAT]
                       for m in MODELS}, index=ALL_MAT).T.round(2).to_string())

    exact = "q05_y1" in w["D"]
    show("\nSHARPNESS: average width of the 90% interval in basis points, full sample and at the bound")
    show("  " + ("exact: 5% and 95% quantiles of the forecast that is scored (truncated or transformed)" if exact
                 else "APPROXIMATE: 2 x 1.645 x sd of the untruncated mixture (no quantiles in this run)"))
    show("  narrower is better only if coverage is right")
    wid = (lambda m, c: 100 * (w[m][f"q95_{c}"] - w[m][f"q05_{c}"])) if exact else \
          (lambda m, c: 2 * 1.645 * 100 * w[m][f"sd_{c}"])
    for p in ["Full sample", "At the bound", "Away from the bound"]:
        show(f"  {p}")
        show(pd.DataFrame({m: [sel(wid(m, c), PERIODS[p]).mean() for c in ALL_MAT]
                           for m in MODELS}, index=ALL_MAT).T.round(0).to_string())

    show("\nJOINT LOG SCORE (2, 5, 10y), mean by period")
    show(pd.DataFrame({p: {m: sel(w[m], r)["logs_joint"].mean() for m in MODELS}
                       for p, r in PERIODS.items()}).T.round(3).to_string())
    show(f"  D-B full sample: {fmt(nw_t(w['D']['logs_joint'] - w['B']['logs_joint']))}")

    show("\nQUANTILE BACKTEST: average of the 2/5/10/30y yields, breach = rise above the forecast quantile")
    show("  breach = outcome above the forecast's 95% (or 99%) quantile")
    rows = {}
    for m in MODELS:
        pit = w[m]["pit_port"]
        r = {}
        for lvl in [0.05, 0.01]:
            hits = pit > 1 - lvl
            puc, pind = kupiec_christoffersen(hits, lvl)
            r[f"{int(lvl * 100)}%: breaches"] = f"{hits.sum()} of {len(hits)} (exp. {lvl * len(hits):.0f})"
            r[f"{int(lvl * 100)}%: p Kupiec / Christ."] = f"{puc:.2f} / {pind:.2f}"
        rows[m] = r
    show(pd.DataFrame(rows).T.to_string())

    show("\nMOVE LOADING delta OVER TIME (QML estimate, model D)")
    dcols = [c for c in ["delta_L", "delta_S", "delta_C"] if c in w["D"]]
    snap = w["D"].set_index("origin")[dcols]
    show(snap.iloc[::24].round(2).to_string())

    out = RESULTS / f"evaluation_{name}.txt"
    out.write_text("\n".join(lines))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
