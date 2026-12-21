"""
The restriction Lambda'e_t = 0 on the fitting errors (footnote in Section 2.2).

The factors are OLS estimates from the same eight yields, so the fitting errors are orthogonal to the loadings. The
separate AR(1) forecasts of the fitting errors do not impose this. Reports
  1. the component of the fitting-error forecasts in the column space of Lambda, in basis points, at every origin
     (average over origins by maturity, and the largest value), Gaussian and shadow version
  2. the effect on the scores of imposing the restriction on the forecasts and the innovations
     (PROJECT_FE=1 python forecast.py --outdir proj, also with --shadow): change in the headline log score of every
     model by period, the main contrasts, and the largest change in mean CRPS and point RMSE
Inputs: data/monthly.csv, data/monthly_shadow.csv, results/v2 and results/proj
Output: results/checks/projection_check.txt
"""
import sys
from pathlib import Path

import numpy as np
import warnings

import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import evaluate as ev
import forecast as fc
from shadow import g_inv

H, ALL = ev.HEADLINE, ev.ALL_MAT
MODELS = ["M0", "A", "B", "C", "D"]
LINES = []


def say(s=""):
    print(s)
    LINES.append(str(s))


def column_space_component(df, shadow):
    """|P e_{t+1|t}| in basis points at each origin, P = Lambda (Lambda'Lambda)^-1 Lambda'."""
    P = fc.LAM @ np.linalg.solve(fc.LAM.T @ fc.LAM, fc.LAM.T)
    t0 = df.index.get_loc(pd.Timestamp(fc.FIRST_ORIGIN))
    out = []
    for t in range(t0, len(df) - 1):
        d = df.iloc[: t + 1]
        F, Y = d[fc.FACTORS].values, d[fc.YCOLS].values
        Ys = g_inv(Y) if shadow else Y
        E = Ys - F @ fc.LAM.T
        rho = np.array([np.polyfit(E[:-1, j], E[1:, j], 1) for j in range(E.shape[1])])
        e_next = rho[:, 0] * E[-1] + rho[:, 1]
        out.append(np.abs(P @ e_next) * 100)
    return np.array(out)


def load(path, df):
    f = pd.read_csv(path, parse_dates=["origin", "target"])
    out = {}
    for m, g in f.groupby("model"):
        g = g.set_index("target").sort_index()
        y = df.loc[g.index, ALL].values
        g = g.assign(ls=g[[f"logsT_{c}" for c in H]].mean(axis=1), crps=100 * g[[f"crpsT_{c}" for c in H]].mean(axis=1))
        for j, c in enumerate(ALL):
            g[f"err_{c}"] = 100 * (g[f"mean_{c}"] - y[:, j])
        out[m] = g
    return out


def main():
    dg = pd.read_csv(ROOT / "data" / "monthly.csv", index_col="month", parse_dates=True)
    ds = pd.read_csv(ROOT / "data" / "monthly_shadow.csv", index_col="month", parse_dates=True)
    say("1. COMPONENT OF THE FITTING-ERROR FORECASTS IN THE COLUMN SPACE OF LAMBDA (bp): mean over origins by maturity, max")
    for vname, df, sh in [("Gaussian", dg, False), ("Shadow", ds, True)]:
        c = column_space_component(df, sh)
        say(f"  {vname}: means " + " ".join(f"{v:.2f}" for v in c.mean(axis=0)) + f"   max {c.max():.2f}")
    say("\n2. IMPOSING THE RESTRICTION: projected run minus main run")
    periods = {"full": ev.PERIODS["Full sample"], "bound": ev.PERIODS["At the bound"],
               "away": ev.PERIODS["Away from the bound"]}
    for vname, fname in [("Gaussian", "forecasts_qml.csv"), ("Shadow", "forecasts_qml_shadow.csv")]:
        w0, w1 = load(ROOT / "results" / "v2" / fname, dg), load(ROOT / "results" / "proj" / fname, dg)
        say(f"  {vname}: change in headline log score by period, and largest monthly change")
        for m in MODELS:
            d = w1[m]["ls"] - w0[m]["ls"]
            say(f"    {m}: " + "  ".join(f"{p} {ev.sel(d, r).mean():+.5f}" for p, r in periods.items())
                + f"   max|monthly| {d.abs().max():.4f}")
        for a, b in [("D", "B"), ("C", "A"), ("B", "A"), ("A", "M0")]:
            s = [f"{lab} {ev.nw_t(w[a]['ls'] - w[b]['ls'])[0]:+.4f}" for lab, w in (("main", w0), ("projected", w1))]
            say(f"    {a}-{b}, full sample: " + "   ".join(s))
        cr = max(abs(w1[m]["crps"].mean() - w0[m]["crps"].mean()) for m in MODELS)
        rm = max(abs(np.sqrt((w1[m][f"err_{c}"] ** 2).mean()) - np.sqrt((w0[m][f"err_{c}"] ** 2).mean()))
                 for m in MODELS for c in ALL)
        say(f"    largest change in mean CRPS {cr:.4f} bp; in point RMSE {rm:.3f} bp")
    out = ROOT / "results" / "checks" / "projection_check.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
