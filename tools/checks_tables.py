#!/usr/bin/env python3
"""
Appendix tables for the numerical checks of Section 3.3, from results/checks:
  app_sim.tex         QML on simulated short samples (tools/qml_recovery.py, part 2)
  app_multistart.tex  multi-start check (tools/multistart_check.py), written only if its output exists
Usage: python3 tools/checks_tables.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from exhibits import table      # noqa: E402

CHK, TAB = ROOT / "results" / "checks", ROOT / "thesis" / "tables"


def sim_table():
    r = pd.read_csv(CHK / "qml_recovery_short.csv")
    rows = []
    for scale, lab in [("base", r"Panel: $\beta=0.287$"), ("small", r"Panel: $\beta=0.115$")]:
        rows.append(lab)
        for m in "ABCD":
            cells = [m]
            for stat in ("bnd", "rmse", "sd"):
                for T in (85, 285):
                    g = r[(r.scale == scale) & (r["T"] == T) & (r.model == m)]
                    v = {"bnd": 100 * (g.beta < 1e-3).mean(), "rmse": np.sqrt((g.pred_err ** 2).mean()),
                         "sd": np.sqrt((g.pred_sd ** 2).mean())}[stat]
                    cells.append(f"{v:.0f}" if stat == "bnd" else f"{v:.2f}")
            rows.append(cells)
    hdr = [r" & \multicolumn{2}{c}{$\beta<0.001$ (\%)} & \multicolumn{2}{c}{RMSE of $X_{T+1|T}$} "
           r"& \multicolumn{2}{c}{$(\text{mean }\Omega_{T+1|T})^{1/2}$} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
           r"Model & 85 & 285 & 85 & 285 & 85 & 285 \\"]
    notes = (r"QML estimates on 100 simulated series per cell (seeds 5000--5099) of 85 and 285 months. The simulated "
             r"log volatility follows $\log\sigma_t=-1.5(1-0.9)+0.9\log\sigma_{t-1}+0.15\,m_{t-1}+\kappa_t$ with "
             r"$\kappa_t\sim N(0,0.125^2)$ in Panel A and $N(0,0.05^2)$ in Panel B. The predictor follows "
             r"$m_t=0.9\,m_{t-1}+0.2\,e_t$, with innovations independent of those of volatility, in place of MOVE, and is not demeaned within the "
             r"sample. The innovation is $x_t=\sigma_tz_t$, and $\log\RV_t=2\log\sigma_t+0.4\,w_t$ ($c=0$, $d=2$, "
             r"$s=0.4$), with $z_t$, $e_t$, $w_t$ and $\kappa_t$ independent standard normal or normal. Both processes "
             r"start at their means, and the first 100 months are discarded. A and B omit the predictor that is present "
             r"in the generating process. Every fit uses the fixed start and BFGS of \cref{sec:est-qml} and returned "
             r"estimates. RMSE: root mean squared difference between the filter's prediction $X_{T+1|T}$ and the true "
             r"$\log\sigma_{T+1}$; $(\text{mean }\Omega_{T+1|T})^{1/2}$: the filter's own statement of that error, "
             r"which leaves out parameter-estimation error.")
    (TAB / "app_sim.tex").write_text(table("tab:app-sim", "QML on simulated samples of the estimation-window lengths",
                                           "@{}lcccccc@{}", hdr, rows, notes, size=r"\footnotesize"))
    print("wrote app_sim.tex")


def multistart_table():
    f = CHK / "multistart.csv"
    if not f.exists():
        print("no multistart.csv yet")
        return
    d = pd.read_csv(f)
    rs = None   # the 20-origin rescoring is superseded by the full-sample check (app_multistart_full)
    rows = []
    for vname, lab in [("gaussian", "Panel: Gaussian"), ("shadow", r"Panel: Shadow ($\gamma=1$)")]:
        rows.append(lab)
        for m in "ABCD":
            g = d[(d.version == vname) & (d.model == m)]
            gap = g.ll_best - g.ll_default
            dx = (g.X_next_best - g.X_next_default).abs()
            dsd = (np.sqrt(g.O_next_best) - np.sqrt(g.O_next_default)).abs()
            cells = [m, f"{len(g)}", f"{(gap > 1e-3).sum()}", f"{gap.max():.2f}", f"{dx.max():.2f}", f"{dsd.max():.2f}"]
            if rs is not None:
                h = rs[(rs.version == vname) & (rs.model == m)]
                cells.append(f"{h.change.abs().max():.3f}")
            rows.append(cells)
    hdr = [r"Model & Problems & Better start & Largest gain & \multicolumn{2}{c}{Largest change} "
           + (r"& Largest change \\" if rs is not None else r"\\"),
           r"\cmidrule(lr){5-6}" + (r"\cmidrule(lr){7-7}" if rs is not None else ""),
           r" & & & & $X_{T+1|T}$ & $\Omega_{T+1|T}^{1/2}$" + (r" & log score \\" if rs is not None else r" \\")]
    notes = (r"Every tenth origin from December 2009 (20 origins), three factors per model. Better start: number of "
             r"problems in which another of the six or seven starts reaches a quasi-log likelihood more than 0.001 above "
             r"the fixed start used in the forecasts. Largest gain: largest such difference. Largest change: largest "
             r"absolute difference between the two solutions in the prediction of $\log\sigma_{T+1}$ and in its standard "
             r"deviation"
             + (r"; for the log score, the largest absolute change in the monthly headline log score at the 20 origins "
                r"when A and C use the best start" if rs is not None else "")
             + r".")
    cs = "@{}lcccccc@{}" if rs is not None else "@{}lccccc@{}"
    (TAB / "app_multistart.tex").write_text(table("tab:app-multistart", "Multi-start check of the QML estimates",
                                                  cs, hdr, rows, notes, size=r"\footnotesize"))
    print("wrote app_multistart.tex")


def multistart_full_table():
    if not (CHK / "multistart_full_gaussian.csv").exists():
        print("no full-sample check yet")
        return
    import exhibits as ex
    runs = {"G": ex.load("forecasts_qml"), "S": ex.load("forecasts_qml_shadow"),
            "G*": ex.load("forecasts_qml_msbest"), "S*": ex.load("forecasts_qml_shadow_msbest")}
    rows = []
    for v, vname, lab in [("G", "gaussian", "Panel: Gaussian"), ("S", "shadow", r"Panel: Shadow ($\gamma=1$)")]:
        rows.append(lab)
        full = pd.read_csv(CHK / f"multistart_full_{vname}.csv")
        for m in ("A", "C", "C-A"):
            if m == "C-A":
                a = ex.level_stats(runs[v]["C"]["ls"] - runs[v]["A"]["ls"])
                b = ex.level_stats(runs[v + "*"]["C"]["ls"] - runs[v + "*"]["A"]["ls"])
                n = ""
                lab_m = r"C$-$A"
            else:
                a, b = ex.level_stats(runs[v][m]["ls"]), ex.level_stats(runs[v + "*"][m]["ls"])
                g = full[full.model == m][["choice_L", "choice_S", "choice_C"]]
                n = f"{int((g != 'fixed').any(axis=1).sum())}"
                lab_m = m
            cells = [lab_m, n]
            for k in ("full", "bound", "away"):
                cells += [f"${a[k]:.3f}$", f"${b[k]:.3f}$"]
            rows.append(cells)
    hdr = [r" & & \multicolumn{2}{c}{Full} & \multicolumn{2}{c}{Bound} & \multicolumn{2}{c}{Away} \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
           r" & Windows & Fixed & Best & Fixed & Best & Fixed & Best \\"]
    notes = (r"Models A and C re-estimated at all 200 origins from the fixed start, the saved estimates and four other "
             r"starts; for each factor, the solution with the highest quasi-log likelihood replaces the fixed-start "
             r"solution if it is more than 0.001 higher. The forecasts are then rebuilt with the same random draws, "
             r"including the correlation matrix $R$. Windows: number of the 200 windows in which at least one factor "
             r"changes. Fixed and Best: headline log score with the fixed start (as reported in \cref{ch:results}) and "
             r"with the best solution; 95 months at the bound, 105 away. B and D are not affected.")
    (TAB / "app_multistart_full.tex").write_text(table("tab:app-multistart-full",
        "Full-sample optimisation check of models A and C", "@{}llcccccc@{}", hdr, rows, notes, size=r"\footnotesize"))
    print("wrote app_multistart_full.tex")


if __name__ == "__main__":
    sim_table()
    multistart_table()
    multistart_full_table()
