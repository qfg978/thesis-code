"""
The monthly dataset (Chapter 5).

Inputs (in the data/ folder)
  feds200628.csv   Gurkaynak, Sack & Wright (2007) daily zero-coupon yields, from the Fed.
  Data_Move.csv    Cleaned daily MOVE closes (Investing.com, cross-checked with Yahoo).

Output: data/monthly.csv, one row per month-end, with
  y1 ... y30       month-end zero-coupon yields, percent
  L, S, C          month-end Nelson-Siegel factors (Diebold-Li, fixed lambda)
  RV_L, RV_S, RV_C realized variance of each factor in the month:
                   sum of squared daily factor changes (percent^2)
  MOVE, logMOVE    last MOVE close in the month, and its log
  MOVE_date        the day that close is from (normally the last trading day)
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
MATURITIES_Y = [1, 2, 3, 5, 7, 10, 20, 30]      # years
MATURITIES_M = np.array(MATURITIES_Y) * 12       # months, as in Diebold-Li
LAMBDA = 0.0609                                  # Diebold-Li (2006), maturity in months
START, END = "2002-11-01", "2026-08-31"


def ns_loadings(tau_months, lam=LAMBDA):
    """Nelson-Siegel loadings on level, slope and curvature (one row per maturity)."""
    x = lam * np.asarray(tau_months, dtype=float)
    slope = (1 - np.exp(-x)) / x
    curv = slope - np.exp(-x)
    return np.column_stack([np.ones_like(x), slope, curv])


def load_yields():
    """Daily GSW zero yields for our maturities; keeps days where all are available."""
    cols = ["Date"] + [f"SVENY{m:02d}" for m in MATURITIES_Y]
    g = pd.read_csv(DATA / "feds200628.csv", skiprows=9, usecols=cols)
    g["Date"] = pd.to_datetime(g["Date"])
    g = g.set_index("Date").sort_index().dropna()
    g.columns = [f"y{m}" for m in MATURITIES_Y]
    return g


def load_move():
    m = pd.read_csv(DATA / "Data_Move.csv", parse_dates=["date"]).set_index("date")["move"]
    return m.sort_index()


def daily_factors(yields):
    """Each day: regress the 8 yields on the 3 NS loadings (OLS). Returns factors and fit errors."""
    X = ns_loadings(MATURITIES_M)                                   # 8 x 3
    B = np.linalg.solve(X.T @ X, X.T @ yields.values.T).T           # T x 3
    f = pd.DataFrame(B, index=yields.index, columns=["L", "S", "C"])
    errors = yields - f.values @ X.T
    return f, errors


def build_monthly():
    y = load_yields()
    f, _ = daily_factors(y)

    # Realized variance: squared day-to-day factor changes, summed within each month.
    # (The first change of a month is from the last day of the previous month.)
    rv = f.diff().pow(2).resample("ME").sum()
    rv.columns = ["RV_" + c for c in rv.columns]

    y_me = y.resample("ME").last()          # last trading day in the month
    f_me = f.resample("ME").last()

    move = load_move()
    move_me = move.resample("ME").last().rename("MOVE")
    move_day = move.index.to_series().resample("ME").last().rename("MOVE_date")

    out = pd.concat([y_me, f_me, rv, move_me, move_day], axis=1).loc[START:END]
    out["logMOVE"] = np.log(out["MOVE"])
    out.index.name = "month"
    if out.isna().any().any():
        raise ValueError("missing values:\n" + str(out[out.isna().any(axis=1)]))
    return out


if __name__ == "__main__":
    d = build_monthly()
    d.to_csv(DATA / "monthly.csv")

    print(f"Months: {len(d)}  ({d.index[0]:%b %Y} to {d.index[-1]:%b %Y})")

    X = ns_loadings(MATURITIES_M)
    err = d[[f"y{m}" for m in MATURITIES_Y]].values - d[["L", "S", "C"]].values @ X.T
    print("\nNelson-Siegel fit error by maturity (RMSE, basis points):")
    print("  " + "  ".join(f"{m}y: {e:.1f}" for m, e in zip(MATURITIES_Y, np.sqrt((err ** 2).mean(0)) * 100)))

    print("\nFactors and RV (summary):")
    print(d[["L", "S", "C", "RV_L", "RV_S", "RV_C", "MOVE"]].describe().round(3).to_string())

    gsw_last = load_yields().index.to_series().resample("ME").last().loc[START:END]
    stale = d.index[pd.to_datetime(d["MOVE_date"]) < gsw_last.values]
    print(f"\nMonths where MOVE is from before the last trading day: {len(stale)} "
          f"({', '.join(f'{t:%b %Y}' for t in stale)})")

    # Sanity check: does this month's RV / MOVE line up with next month's factor moves?
    for c in "LSC":
        nxt = np.log(d[c].diff().shift(-1).pow(2) + 1e-6)
        print(f"corr with next month's log squared {c}-change:  "
              f"log RV_{c} {np.log(d['RV_' + c]).corr(nxt):.2f}   log MOVE {d['logMOVE'].corr(nxt):.2f}")
