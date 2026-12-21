"""Benchmark: a random walk in shadow yields (SRW, Section 2.5).
Each yield's shadow value ybar = g^-1(y) (gamma = 1, r_LB = 0) is forecast at its current value, with a normal
distribution whose covariance is the sample covariance of monthly shadow-yield changes in the estimation window
(expanding from Nov 2002, as for every other model). Scored on observed yields by change of variables with the same
shadow_scores() as the shadow DNS models. No factors, VAR or volatility model. Same origins and seeds rule as
forecast.py. Output: results/v2/forecasts_shadow_rw.csv (model "SRW")."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import forecast as fc
from shadow import g_inv

df = pd.read_csv(ROOT / "data" / "monthly_shadow.csv", index_col="month", parse_dates=True)
t0 = df.index.get_loc(pd.Timestamp(fc.FIRST_ORIGIN))
rows = []
for t in range(t0, len(df) - 1):
    rng = np.random.default_rng(1000 + t)
    Y = df[fc.YCOLS].values[: t + 1]
    Ys = g_inv(Y)
    S = np.cov(np.diff(Ys, axis=0).T)
    y_next = df[fc.YCOLS].values[t + 1]
    rows.append({"origin": df.index[t], "target": df.index[t + 1], "model": "SRW",
                 **fc.shadow_scores(y_next, Ys[-1], S[None], rng)})
out = ROOT / "results" / "v2" / "forecasts_shadow_rw.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(len(rows), "origins ->", out)
