"""
Sensitivity of the QML estimates and forecasts to the offset c_T in the first measurement (Section 3.3).

The main runs use 1/2 log(x_t^2 + c_T) with c_T = 1e-4 times the sample variance of the innovations in the window;
the check reruns every model with 1e-6 (QML_OFFSET=1e-6 python forecast.py --outdir off6, also with --shadow).
Reports
  - mean and variance of the measurement noise 1/2 log(z^2 + k) - mu_z for z ~ N(0, 1), i.e. in a month of
    average volatility, against the values the filter uses (mu_z and pi^2 / 8)
  - share of origins with beta < 0.001 by model and factor, both offsets (as in tab:app-boundary)
  - headline log score of each model and the main contrasts, both offsets
Inputs: results/v2/forecasts_qml[_shadow].csv and results/off6/forecasts_qml[_shadow].csv
Output: results/checks/offset_check.txt
"""
import sys
from pathlib import Path

import numpy as np
import warnings

import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
from scipy import integrate, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import evaluate as ev
from qml_sv import MU_Z, VAR_XI

BETA_ZERO = 1e-3
H = ev.HEADLINE
LINES = []


def say(s=""):
    print(s)
    LINES.append(str(s))


def noise_moments(k):
    """Mean and variance of 1/2 log(z^2 + k), z ~ N(0, 1)."""
    f = lambda z, p: (0.5 * np.log(z * z + k)) ** p * stats.norm.pdf(z)
    m_ = lambda p: 2 * (integrate.quad(f, 0, 0.1, args=(p,), points=[np.sqrt(k)], limit=400)[0]
                        + integrate.quad(f, 0.1, np.inf, args=(p,), limit=200)[0])
    m = m_(1)
    return m, m_(2) - m * m


def load(path):
    f = pd.read_csv(path, parse_dates=["origin", "target"])
    f["ls"] = f[[f"logsT_{c}" for c in H]].mean(axis=1)
    return {m: g.set_index("target").sort_index() for m, g in f.groupby("model")}


def main():
    say("MEASUREMENT NOISE IN A MONTH OF AVERAGE VOLATILITY (relative to mu_z and pi^2/8 used by the filter)")
    for k in (1e-4, 1e-6):
        m, v = noise_moments(k)
        say(f"  offset {k:g}: mean {m:+.4f} ({100 * (m - MU_Z) / abs(MU_Z):+.1f}%), "
            f"variance {v:.4f} ({100 * (v - VAR_XI) / VAR_XI:+.1f}%)")
    for vname, fname in [("Gaussian", "forecasts_qml.csv"), ("Shadow", "forecasts_qml_shadow.csv")]:
        w0, w1 = load(ROOT / "results" / "v2" / fname), load(ROOT / "results" / "off6" / fname)
        say(f"\n===== {vname} version: offset 1e-4 (main) -> 1e-6")
        say("share of origins with beta < 0.001 (%), level / slope / curvature")
        for m in "ABCD":
            cells = [f"{100 * (w[m][f'beta_{f}'] < BETA_ZERO).mean():5.1f}" for w in (w0, w1) for f in "LSC"]
            say(f"  {m}: 1e-4 {' '.join(cells[:3])}   1e-6 {' '.join(cells[3:])}")
        say("headline log score, full / bound / away")
        for m in ["M0", "A", "B", "C", "D"]:
            cells = []
            for w in (w0, w1):
                g = ev.group_stats(w[m]["ls"] - 0, 3)
                cells.append(f"{w[m]['ls'].mean():.4f} {g['bound'][0]:.4f} {g['away'][0]:.4f}")
            d = w1[m]["ls"].mean() - w0[m]["ls"].mean()
            say(f"  {m}: 1e-4 {cells[0]}   1e-6 {cells[1]}   change (full) {d:+.4f}")
        say("contrasts, full / bound / away")
        for a, b in [("D", "B"), ("C", "A"), ("B", "A"), ("D", "C")]:
            cells = []
            for w in (w0, w1):
                d = w[a]["ls"] - w[b]["ls"]
                g = ev.group_stats(d, 3)
                cells.append(f"{d.mean():+.4f} {g['bound'][0]:+.4f} {g['away'][0]:+.4f}")
            say(f"  {a}-{b}: 1e-4 {cells[0]}   1e-6 {cells[1]}")
    out = ROOT / "results" / "checks" / "offset_check.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
