#!/usr/bin/env python3
"""
Multi-start check of the QML estimates (Section 3.3, tab:app-multistart).

At every 10th forecast origin (20 origins, the first included), for the Gaussian and the shadow
(gamma = 1) version, models A-D and the three factors, the quasi-likelihood of qml_sv.py is maximised
with BFGS from seven starting values:
    default    the fixed start used in every forecast run (qml_sv.fit_qml)
    saved      the estimates stored in results/v2/forecasts_qml[_shadow].csv
    boundary   beta = 0.001 (and s = 0.001 in B and D)
    large      beta = 1.0, phi = 0.5, delta = 0.3, d = 1, s = 0.2
    persistent beta = 0.3, phi = 0.98, delta = 0.1, d = 2, s = 0.3
    fast       beta = 0.5, phi = 0.2, delta = -0.1, d = 3, s = 1.0
    s_boundary (B and D only) beta = 0.3, phi = 0.9, s = 0.001
For each problem it records the log likelihood reached from each start, whether the default start
reproduces the saved estimates, and the filter's prediction of next month's log sigma (mean and
variance) at the default and at the best solution found.

Output: results/checks/multistart.csv (one row per problem) and a printed summary.
Usage:  python3 tools/multistart_check.py [--every 10] [--procs 2]
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import shadow                                                   # noqa: E402
from forecast import mean_forecast, FACTORS, YCOLS, LAM, FIRST_ORIGIN   # noqa: E402
from qml_sv import kalman, unpack                               # noqa: E402

OUT = ROOT / "results" / "checks"
SPECS = {"A": (False, False), "B": (False, True), "C": (True, False), "D": (True, True)}   # (MOVE, RV)


def inputs(df, t, shadow_version):
    """VAR innovations, demeaned log MOVE and log RV for origin index t, exactly as in forecast.py."""
    d = df.iloc[: t + 1]
    F, Y = d[FACTORS].values, d[YCOLS].values
    Ys = shadow.g_inv(Y) if shadow_version else Y
    E = Ys - F @ LAM.T
    _, X, _ = mean_forecast(F, E, Ys, "var")
    lm = d["logMOVE"].values[1:]
    m = lm - lm.mean()
    rv = {f: np.log(d[f"RV_{f}"].values[1:]) for f in FACTORS}
    return X, m, rv


def to_theta(nat, nm, use_rv):
    th = [nat["alpha"], np.arctanh(nat["phi"]), np.log(nat["beta"])] + ([nat["delta"]] if nm else [])
    if use_rv:
        th += [nat["c"], nat["d"], np.log(nat["s"])]
    return np.array(th, float)


def solve(problem):
    key, x, m, log_rv, saved = problem
    use_m, use_rv = m is not None, log_rv is not None
    nm = 1 if use_m else 0
    mm = m[:, None] if use_m else np.zeros((len(x), 1))
    lx = 0.5 * np.log(x**2 + 1e-4 * np.var(x))
    lv = np.log(np.var(x))
    mlrv = np.mean(log_rv) if use_rv else 0.0

    def nat(beta, phi, delta, d, s):
        p = {"alpha": lv / 2, "phi": phi, "beta": beta, "delta": delta}
        if use_rv:
            p.update(c=mlrv - d * lv / 2, d=d, s=s)
        return p

    starts = {"default": nat(0.15 / np.sqrt(1 - 0.81), 0.9, 0.0, 2.0, 0.5),
              "saved": {k: saved[k] for k in saved},
              "boundary": nat(1e-3, 0.9, 0.0, 2.0, 1e-3 if use_rv else 0.5),
              "large": nat(1.0, 0.5, 0.3, 1.0, 0.2),
              "persistent": nat(0.3, 0.98, 0.1, 2.0, 0.3),
              "fast": nat(0.5, 0.2, -0.1, 3.0, 1.0)}
    if use_rv:
        starts["s_boundary"] = nat(0.3, 0.9, 0.0, 2.0, 1e-3)
    # saved estimates: guard against values on the edge of the transformation
    sv = starts["saved"]
    sv["phi"] = float(np.clip(sv["phi"], -0.999999, 0.999999))
    sv["beta"] = max(sv["beta"], 1e-12)
    if use_rv:
        sv["s"] = max(sv["s"], 1e-12)
    if not use_m:
        sv["delta"] = 0.0

    def ll_tot(th):
        with np.errstate(all="ignore"):
            return kalman(unpack(th, nm, use_rv), lx, mm, log_rv)[0].sum()

    def negll(th):
        try:
            v = -ll_tot(th)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return 1e10
        return v if np.isfinite(v) else 1e10

    row = dict(zip(["version", "origin", "model", "factor"], key))
    best, best_th = -np.inf, None
    for name, p in starts.items():
        th0 = to_theta(p, nm, use_rv)
        if name == "saved":
            row["ll_at_saved"] = -negll(th0)
        res = minimize(negll, th0, method="BFGS")
        ll = -res.fun
        row[f"ll_{name}"] = ll
        if name == "default":
            dp = unpack(res.x, nm, use_rv)
            row["default_beta"], row["default_phi"] = dp["beta"], dp["phi"]
            row["default_maxdiff_saved"] = max(abs(dp[k] - saved[k]) for k in saved
                                               if k in dp and (k != "delta" or use_m))
            out = kalman(dp, lx, mm, log_rv)
            row["X_next_default"], row["O_next_default"] = out[3], out[4]
            if use_rv:
                row["default_s"] = dp["s"]
        if ll > best + 1e-9:
            best, best_th, row["best_start"] = ll, res.x, name
    bp = unpack(best_th, nm, use_rv)
    out = kalman(bp, lx, mm, log_rv)
    row.update(ll_best=best, best_beta=bp["beta"], best_phi=bp["phi"], X_next_best=out[3], O_next_best=out[4])
    if use_rv:
        row["best_s"] = bp["s"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--procs", type=int, default=2)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    shadow.set_gamma(1.0)
    problems = []
    for version, dfile, rfile in [("gaussian", "monthly.csv", "forecasts_qml.csv"),
                                  ("shadow", "monthly_shadow.csv", "forecasts_qml_shadow.csv")]:
        df = pd.read_csv(ROOT / "data" / dfile, index_col="month", parse_dates=True)
        saved = pd.read_csv(ROOT / "results" / "v2" / rfile, parse_dates=["origin"])
        t0 = df.index.get_loc(pd.Timestamp(FIRST_ORIGIN))
        origins = list(range(t0, len(df) - 1))[:: args.every]
        for t in origins:
            X, m, rv = inputs(df, t, version == "shadow")
            org = df.index[t]
            for model, (use_m, use_rv) in SPECS.items():
                srow = saved[(saved.origin == org) & (saved.model == model)].iloc[0]
                for i, f in enumerate(FACTORS):
                    names = ["alpha", "beta", "phi"] + (["delta"] if use_m else []) + (["c", "d", "s"] if use_rv else [])
                    sv = {k: float(srow[f"{k}_{f}"]) for k in names}
                    problems.append(((version, org.strftime("%Y-%m"), model, f), X[:, i],
                                     m if use_m else None, rv[f] if use_rv else None, sv))
    print(f"{len(problems)} estimation problems", flush=True)
    start = time.time()
    with Pool(args.procs) as pool:
        rows = []
        for k, r in enumerate(pool.imap_unordered(solve, problems, chunksize=4)):
            rows.append(r)
            if (k + 1) % 60 == 0:
                print(f"  {k + 1} done ({(time.time() - start) / 60:.1f} min)", flush=True)
    res = pd.DataFrame(rows).sort_values(["version", "origin", "model", "factor"])
    res["gap"] = res["ll_best"] - res["ll_default"]
    res.to_csv(OUT / "multistart.csv", index=False)
    print(f"done in {(time.time() - start) / 60:.1f} min -> {OUT / 'multistart.csv'}")


if __name__ == "__main__":
    main()
