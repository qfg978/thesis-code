#!/usr/bin/env python3
"""
Optimisation check for models A and C at all 200 origins (Section 3.3, tab:app-multistart-full).

At every one of the 200 origins, A and C are re-estimated factor by factor from several candidates and the candidate
with the highest estimation-window quasi-log likelihood is kept (it must beat the fixed start by more than 0.001):
    the fixed start (qml_sv.fit_qml, as in the forecast runs), the saved estimates from results/v2 (evaluated as they
    are), and BFGS from four other starts: beta 0.001 / phi 0.9; beta 1 / phi 0.5 / delta 0.3; beta 0.3 / phi 0.98 /
    delta 0.1; beta 0.5 / phi 0.2 / delta -0.1.
The whole forecast is then rebuilt with forecast.forecast_origin and the same seeds, so R is re-estimated from the new
filtered paths. B and D are replaced by a cheap placeholder fit: their random draws are consumed exactly as in the
forecast runs (the number of draws does not depend on the fitted values), so A and C see the same random numbers as
before; the placeholder B and D rows are discarded.

Output: results/checks/multistart_full_{version}.csv (the A and C rows in forecast-file format, plus the chosen
candidate per factor). Usage: python3 tools/multistart_full.py --version gaussian|shadow
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import forecast as fc            # noqa: E402
import qml_sv                    # noqa: E402
import shadow                    # noqa: E402

ORIG_FIT = qml_sv.fit_qml
CTX = {"saved": None, "count": {}, "choice": {}}


def placeholder(x, m=None, log_rv=None, std_errors=False):
    n = len(x)
    par = {"alpha": 0.0, "beta": 0.1, "phi": 0.5, "c": 0.0, "d": 2.0, "s": 0.5}
    if m is not None:
        par["delta"] = 0.0
    return {"par": par, "lsig": np.zeros(n), "lsig_next": 0.0, "O_next": 0.01, "converged": True, "loglik": 0.0}


def fit_best(x, m=None, log_rv=None, std_errors=False):
    if log_rv is not None:                              # B and D: placeholder (rows discarded)
        return placeholder(x, m, log_rv)
    model = "A" if m is None else "C"
    k = CTX["count"].get(model, 0)
    CTX["count"][model] = k + 1
    f = fc.FACTORS[k]
    base = ORIG_FIT(x, m=m, log_rv=None, std_errors=False)
    x = np.asarray(x, float)
    nm = 0 if m is None else 1
    mm = np.zeros((len(x), 1)) if m is None else np.asarray(m, float)[:, None]
    lx = 0.5 * np.log(x ** 2 + 1e-4 * np.var(x))
    lv = np.log(np.var(x))

    def negll(th):
        try:
            with np.errstate(all="ignore"):
                v = -qml_sv.kalman(qml_sv.unpack(th, nm, False), lx, mm, None)[0].sum()
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return 1e10
        return v if np.isfinite(v) else 1e10

    cands = []
    s = CTX["saved"][model]
    th_saved = np.array([s[f"alpha_{f}"], np.arctanh(np.clip(s[f"phi_{f}"], -0.999999, 0.999999)),
                         np.log(max(s[f"beta_{f}"], 1e-12))] + ([s[f"delta_{f}"]] if nm else []))
    cands.append(("saved", -negll(th_saved), th_saved))
    for name, (beta, phi, delta) in [("boundary", (1e-3, 0.9, 0.0)), ("large", (1.0, 0.5, 0.3)),
                                     ("persistent", (0.3, 0.98, 0.1)), ("fast", (0.5, 0.2, -0.1))]:
        th0 = np.array([lv / 2, np.arctanh(phi), np.log(beta)] + [delta] * nm)
        r = minimize(negll, th0, method="BFGS")
        cands.append((name, -r.fun, r.x))
    name, ll, th = max(cands, key=lambda c: c[1])
    if ll <= base["loglik"] + 1e-3:
        CTX["choice"][(model, f)] = "fixed"
        return base
    CTX["choice"][(model, f)] = name
    p = qml_sv.unpack(th, nm, False)
    names = ["alpha", "beta", "phi"] + (["delta"] if nm else [])
    lls, X_filt, O_filt, X_next, O_next = qml_sv.kalman(p, lx, mm, None)
    return {"par": {n: p[n] for n in names}, "sigma_kappa": p["sigma_kappa"], "se": {}, "loglik": lls.sum(),
            "lsig": X_filt, "O": O_filt, "lsig_next": X_next, "O_next": O_next, "converged": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["gaussian", "shadow"], required=True)
    ap.add_argument("--only", type=int, nargs="*", default=None, help="test: origin offsets only")
    a = ap.parse_args()
    sh = a.version == "shadow"
    shadow.set_gamma(1.0)
    fc.fit_qml = fit_best
    df = pd.read_csv(ROOT / "data" / ("monthly_shadow.csv" if sh else "monthly.csv"), index_col="month",
                     parse_dates=True)
    saved = pd.read_csv(ROOT / "results" / "v2" / ("forecasts_qml_shadow.csv" if sh else "forecasts_qml.csv"),
                        parse_dates=["origin"])
    t0 = df.index.get_loc(pd.Timestamp(fc.FIRST_ORIGIN))
    out = ROOT / "results" / "checks" / f"multistart_full_{a.version}{'_test' if a.only else ''}.csv"
    rows = []
    ts = range(t0, len(df) - 1) if a.only is None else [t0 + k for k in a.only]
    for t in ts:
        org = df.index[t]
        so = saved[saved.origin == org]
        CTX["saved"] = {mdl: so[so.model == mdl].iloc[0] for mdl in ("A", "C")}
        CTX["count"], CTX["choice"] = {}, {}
        rng = np.random.default_rng(1000 + t)
        new = fc.forecast_origin(df, t, "var", "qml", rng, shadow=sh)
        ch = dict(CTX["choice"])
        for r in new:
            if r["model"] in ("A", "C"):
                rows.append({**r, **{f"choice_{f}": v for (mdl, f), v in ch.items() if mdl == r["model"]}})
        if (t - t0) % 20 == 0:
            print(a.version, org.strftime("%Y-%m"), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
