#!/usr/bin/env python3
"""BFGS termination status of the fixed-start QML fits at every tenth origin.
Records scipy's status (0 = gradient tolerance met, 2 = precision loss) and the gradient norm at the solution.
Output: results/checks/bfgs_status.csv"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import shadow
from multistart_check import inputs, SPECS
from forecast import FACTORS, FIRST_ORIGIN
from qml_sv import kalman, unpack

def solve(pr):
    key, x, m, log_rv = pr
    use_rv = log_rv is not None; nm = 0 if m is None else 1
    mm = m[:, None] if m is not None else np.zeros((len(x), 1))
    lx = 0.5 * np.log(x**2 + 1e-4 * np.var(x)); lv = np.log(np.var(x))
    th0 = [lv / 2, np.arctanh(0.9), np.log(0.15 / np.sqrt(1 - 0.81))] + [0.0] * nm
    if use_rv:
        th0 += [np.mean(log_rv) - lv, 2.0, np.log(0.5)]
    def negll(th):
        try:
            with np.errstate(all="ignore"):
                v = -kalman(unpack(th, nm, use_rv), lx, mm, log_rv)[0].sum()
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return 1e10
        return v if np.isfinite(v) else 1e10
    r = minimize(negll, np.array(th0), method="BFGS")
    return dict(zip(["version", "origin", "model", "factor"], key), status=r.status, gnorm=float(np.max(np.abs(r.jac))),
                beta=unpack(r.x, nm, use_rv)["beta"])

if __name__ == "__main__":
    shadow.set_gamma(1.0)
    probs = []
    for version, dfile in [("gaussian", "monthly.csv"), ("shadow", "monthly_shadow.csv")]:
        df = pd.read_csv(ROOT / "data" / dfile, index_col="month", parse_dates=True)
        t0 = df.index.get_loc(pd.Timestamp(FIRST_ORIGIN))
        for t in list(range(t0, len(df) - 1))[::10]:
            X, m, rv = inputs(df, t, version == "shadow")
            for model, (um, ur) in SPECS.items():
                for i, f in enumerate(FACTORS):
                    probs.append(((version, df.index[t].strftime("%Y-%m"), model, f), X[:, i], m if um else None, rv[f] if ur else None))
    with Pool(2) as p:
        res = pd.DataFrame(p.map(solve, probs, chunksize=4))
    res.to_csv(ROOT / "results" / "checks" / "bfgs_status.csv", index=False)
    print(res.groupby(["model"]).status.value_counts().unstack(fill_value=0))
    print("status 2 with beta>=1e-3:", ((res.status == 2) & (res.beta >= 1e-3)).sum(), " max gnorm by status:", res.groupby("status").gnorm.max().round(4).to_dict())
