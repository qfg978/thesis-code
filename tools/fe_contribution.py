#!/usr/bin/env python3
"""Net contribution of the fitting-error innovations to each yield's innovation variance (Section 6.1, tab:app-fe-contrib).
Full sample (window through the last origin). Yield innovation u = Lambda x + eta. Net share = (Var(u) - Var(Lambda x)) /
Var(u) = (Var(eta) + 2 Cov(Lambda x, eta)) / Var(u); variance share = Var(eta) / Var(u). Sample moments of the OLS
innovations. Writes thesis/tables/app_fe_contrib.tex."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import shadow
from forecast import mean_forecast, FACTORS, YCOLS, LAM
from exhibits import table

def shares(df, sh):
    t = len(df) - 2                                  # last origin (Jul 2026), as in the forecast runs
    d = df.iloc[: t + 1]
    F, Y = d[FACTORS].values, d[YCOLS].values
    Ys = shadow.g_inv(Y) if sh else Y
    E = Ys - F @ LAM.T
    _, X, eta = mean_forecast(F, E, Ys, "var")
    fx = X @ LAM.T
    u = fx + eta
    vu, vfx = u.var(0, ddof=1), fx.var(0, ddof=1)
    return 100 * (vu - vfx) / vu, 100 * eta.var(0, ddof=1) / vu, d.index[-1]

shadow.set_gamma(1.0)
g = pd.read_csv(ROOT / "data" / "monthly.csv", index_col="month", parse_dates=True)
s = pd.read_csv(ROOT / "data" / "monthly_shadow.csv", index_col="month", parse_dates=True)
gn, gv, end = shares(g, False)
sn, sv, _ = shares(s, True)
lab = ["1y", "2y", "3y", "5y", "7y", "10y", "20y", "30y"]
print("window ends", end.date())
print(pd.DataFrame({"G net": gn, "G var": gv, "S net": sn, "S var": sv}, index=lab).round(1))
rows = [[m, f"{a:+.0f}", f"{b:.0f}", f"{c:+.0f}", f"{e:.0f}"] for m, a, b, c, e in zip(lab, gn, gv, sn, sv)]
hdr = [r" & \multicolumn{2}{c}{Gaussian} & \multicolumn{2}{c}{Shadow ($\gamma=1$)} \\",
       r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
       r"Maturity & Net & Variance & Net & Variance \\"]
notes = (r"Share of the variance of each yield's monthly innovation, in percent, attributable to the fitting-error "
         r"innovations, from the OLS innovations of the full sample (window ending July 2026). Net: the variance of "
         r"the fitting-error innovation plus twice its covariance with the factor part, $\Lambda x$, so that negative "
         r"values reflect a negative covariance. Variance: the fitting-error variance alone. In the shadow version the "
         r"shares refer to shadow yields.")
(ROOT / "thesis" / "tables" / "app_fe_contrib.tex").write_text(table("tab:app-fe-contrib",
    "Contribution of the fitting errors to the innovation variance of each yield", "@{}lcccc@{}", hdr, rows, notes,
    size=r"\footnotesize"))
print("wrote app_fe_contrib.tex")
