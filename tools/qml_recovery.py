#!/usr/bin/env python3
"""
Recovery tests for the QML estimator on simulated data (Section 3.3, tab:app-sim). Simulated data from
test_sv.simulate (MOVE-like predictor unrelated to current volatility, fb = 0).

Part 1 = Test 6 of test_qml.py, unchanged: model D, 20 series of 1,500 months (seeds 200-219),
         average estimates and the share of series in which estimate +- 1.645 sandwich SE covers
         the true value.
Part 2 = short samples: models A-D estimated on 100 series of 85 and of 285 months (the shortest and
         longest estimation windows), seeds 5000-5099, for two volatility scales:
           "base":  sigma_h = 0.25, i.e. beta = 0.287 for log sigma (the test_qml.py values)
           "small": sigma_h = 0.10, i.e. beta = 0.115 (about the slope factor's estimates in model A)
         Other true values (log sigma notation): alpha = -1.5, phi = 0.9, delta = 0.15, c = 0, d = 2,
         s = 0.4. Records the share of fits with beta < 0.001 (and s < 0.001), the median estimates and
         the error of the filter's prediction of log sigma_{T+1}, compared with the true value.

Output: results/checks/qml_recovery.txt and results/checks/qml_recovery_short.csv
Usage:  python3 tools/qml_recovery.py [--part 1|2|both]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qml_sv import fit_qml          # noqa: E402
from test_sv import simulate        # noqa: E402
from test_qml import TRUE           # noqa: E402

OUT = ROOT / "results" / "checks"
LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def part1():
    say("=== Part 1 (Test 6 of test_qml.py): QML, model D, 20 simulated series of 1,500 months, seeds 200-219 ===")
    t0 = time.time()
    est, hit = {k: [] for k in TRUE}, {k: [] for k in TRUE}
    for rep in range(20):
        sim = simulate(1500, seed=200 + rep)
        q = fit_qml(sim["u"], m=sim["x"], log_rv=sim["log_rv"])
        for k in TRUE:
            est[k].append(q["par"][k])
            hit[k].append(abs(q["par"][k] - TRUE[k]) < 1.645 * q["se"][k])
    say(f"({time.time() - t0:.0f} seconds)")
    say(f"{'parameter':10s} {'true':>7s} {'avg estimate':>13s} {'est +- 1.645 SE covers true':>29s}")
    for k in TRUE:
        say(f"{k:10s} {TRUE[k]:7.3f} {np.mean(est[k]):13.3f} {np.mean(hit[k]):>23.0%} of series")


def part2():
    say("\n=== Part 2: short samples, models A-D, 100 series per cell, seeds 5000-5099 ===")
    rows = []
    t0 = time.time()
    for scale, sig_h in [("base", 0.25), ("small", 0.10)]:
        beta_true = (sig_h / 2) / np.sqrt(1 - 0.81)
        for T in (85, 285):
            for rep in range(100):
                sim = simulate(T + 1, sigma=sig_h, seed=5000 + rep)
                u, x, lrv = sim["u"][:T], sim["x"][:T], sim["log_rv"][:T]
                true_next = sim["h"][T] / 2                       # log sigma_{T+1}
                for model, kw in [("A", {}), ("B", {"log_rv": lrv}), ("C", {"m": x}),
                                  ("D", {"m": x, "log_rv": lrv})]:
                    q = fit_qml(u, std_errors=False, **kw)
                    p = q["par"]
                    rows.append({"scale": scale, "beta_true": beta_true, "T": T, "rep": rep, "model": model,
                                 "beta": p["beta"], "phi": p["phi"], "delta": p.get("delta", np.nan),
                                 "s": p.get("s", np.nan), "d": p.get("d", np.nan), "conv": q["converged"],
                                 "pred_err": q["lsig_next"] - true_next, "pred_sd": np.sqrt(q["O_next"])})
            say(f"  {scale} T={T} done ({(time.time() - t0) / 60:.1f} min)")
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "qml_recovery_short.csv", index=False)
    say(f"{'scale':6s}{'T':>5s}{'model':>6s}{'beta<0.001':>11s}{'med beta':>9s}{'med phi':>8s}"
        f"{'med delta':>10s}{'s<0.001':>8s}{'pred RMSE':>10s}{'avg pred sd':>12s}{'converged':>10s}")
    for (scale, T, model), g in r.groupby(["scale", "T", "model"], sort=False):
        say(f"{scale:6s}{T:5d}{model:>6s}{(g.beta < 1e-3).mean():11.0%}{g.beta.median():9.3f}{g.phi.median():8.2f}"
            f"{g.delta.median():10.3f}{(g.s < 1e-3).mean() if model in 'BD' else np.nan:8.0%}"
            f"{np.sqrt((g.pred_err ** 2).mean()):10.3f}{g.pred_sd.mean():12.3f}{g.conv.mean():10.0%}")
    say("True values: beta 0.287 (base) / 0.115 (small), phi 0.9, delta 0.15 (C, D), s 0.4, d 2.")
    say("pred RMSE: root mean squared error of X_{T+1|T} against the true log sigma_{T+1}; avg pred sd: average "
        "sqrt(Omega_{T+1|T}), the filter's own statement of that error.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="both", choices=["1", "2", "both"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    import hashlib
    md5 = lambda f: hashlib.md5((ROOT / f).read_bytes()).hexdigest()
    say(f"code: qml_sv.py md5 {md5('qml_sv.py')}, test_sv.py md5 {md5('test_sv.py')}, numpy {np.__version__}")
    if a.part in ("1", "both"):
        part1()
    if a.part in ("2", "both"):
        part2()
    (OUT / f"qml_recovery{'' if a.part == 'both' else '_part' + a.part}.txt").write_text("\n".join(LINES) + "\n")
