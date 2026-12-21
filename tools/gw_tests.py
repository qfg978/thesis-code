#!/usr/bin/env python3
"""
Giacomini-White (2006) tests for the rolling-window forecasts, headline log score.
  unconditional: t = mean(d) / NW se (3 lags), compared with N(0,1)
  conditional:   h_T = (1, B_T), B_T = 1 if the ORIGIN month is at the bound (known when the forecast is made);
                 Z_{T+1} = h_T d_{T+1}; W = n Zbar' Omega^-1 Zbar ~ chi2(2) under the null of equal conditional
                 accuracy. Omega: sample second moment of Z (GW's choice for one-step forecasts), NW(3) as a check.
Also reports the target-month bound/away means (descriptive only; not covered by the GW framework).
Output: results/checks/gw_roll86.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import exhibits as ex          # noqa: E402
import evaluate as ev          # noqa: E402

LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def nw_cov(Z, lags=3):
    Z = Z - 0 * Z.mean(0)          # under the null E[Z] = 0: second moments, not centred
    n = len(Z)
    S = Z.T @ Z / n
    for k in range(1, lags + 1):
        G = Z[k:].T @ Z[:-k] / n
        S += (1 - k / (lags + 1)) * (G + G.T)
    return S


def gw(d, origins):
    d = d.values
    n = len(d)
    t_unc = d.mean() / np.sqrt(nw_cov(d[:, None])[0, 0] / n)
    Bo = ev.bound_dummy(pd.DatetimeIndex(origins), ex.ORIGIN_BOUND).astype(float) if hasattr(ex, "ORIGIN_BOUND") else None
    h = np.column_stack([np.ones(n), Bo])
    Z = h * d[:, None]
    zbar = Z.mean(0)
    out = {"mean": d.mean(), "t": t_unc, "p_unc": 2 * norm.sf(abs(t_unc))}
    for lab, Om in [("plain", Z.T @ Z / n), ("nw3", nw_cov(Z))]:
        W = n * zbar @ np.linalg.solve(Om, zbar)
        out[f"W_{lab}"], out[f"p_{lab}"] = W, chi2.sf(W, 2)
    out["mean_origin_bound"], out["mean_origin_away"] = d[Bo == 1].mean(), d[Bo == 0].mean()
    out["n_origin_bound"] = int(Bo.sum())
    return out


def main():
    runs = {"Gaussian, rolling 86": ex.load("forecasts_qml_roll86"),
            "Shadow, rolling 86": ex.load("forecasts_qml_shadow_roll86"),
            "Gaussian, expanding (descriptive)": ex.load("forecasts_qml"),
            "Shadow, expanding (descriptive)": ex.load("forecasts_qml_shadow")}
    for lab, W in runs.items():
        say(f"== {lab}")
        for a, b in [("D", "B"), ("C", "A"), ("B", "A"), ("D", "C")]:
            d = W[a]["ls"] - W[b]["ls"]
            g = gw(d, W["D"]["origin"].values)
            s = ex.diff_stats(d)
            from scipy.stats import norm as _n
            say(f"  {a}-{b}: mean {g['mean']:+.4f}  t (centred NW3, as in the tables) {s['full'][1]:+.2f} (p {2 * _n.sf(abs(s['full'][1])):.3f})  | conditional on origin bound "
                f"status: W {g['W_plain']:.2f} (p {g['p_plain']:.3f}), NW {g['W_nw3']:.2f} (p {g['p_nw3']:.3f}); origin "
                f"bound mean {g['mean_origin_bound']:+.4f} (n {g['n_origin_bound']}), away {g['mean_origin_away']:+.4f}"
                f"  | target dating: bound {ex.fm(s['bound'])} away {ex.fm(s['away'])} contrast {ex.fm(s['contrast'])}")
    (ROOT / "results" / "checks" / "gw_roll86.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
