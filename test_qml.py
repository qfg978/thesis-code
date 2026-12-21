"""
Step 3b: test the QML / Kalman filter estimator on simulated data.

Test 6: model D on 20 long series. Are the estimates right, and do the sandwich standard
        errors work (does estimate +- 1.645 SE contain the true value ~90% of the time)?
Test 7: our sample length (285 months): QML vs the Bayesian sampler on the same 20 series.
"""
import time

import numpy as np

from qml_sv import fit_qml
from sv import sample_sv
from test_sv import simulate

# the simulator (test_sv.simulate) works with h_t = 2 log sigma_t: mu = -3, phi = 0.9, sigma = 0.25,
# delta = 0.3, c = 0, d = 1, s = 0.4. In course notation (qml_sv.py) the true values are:
TRUE = {"alpha": -1.5, "phi": 0.9, "beta": 0.125 / np.sqrt(1 - 0.81), "delta": 0.15, "c": 0.0, "d": 2.0, "s": 0.4}

if __name__ == "__main__":
    print("=== Test 6: QML, model D, 20 simulated series of 1,500 months ===")
    t0 = time.time()
    est, hit = {k: [] for k in TRUE}, {k: [] for k in TRUE}
    for rep in range(20):
        sim = simulate(1500, seed=200 + rep)
        q = fit_qml(sim["u"], m=sim["x"], log_rv=sim["log_rv"])
        for k in TRUE:
            est[k].append(q["par"][k])
            hit[k].append(abs(q["par"][k] - TRUE[k]) < 1.645 * q["se"][k])
    print(f"({time.time() - t0:.0f} seconds)")
    print(f"{'parameter':10s} {'true':>7s} {'avg estimate':>13s} {'est +- 1.645 SE covers true':>29s}")
    for k in TRUE:
        print(f"{k:10s} {TRUE[k]:7.3f} {np.mean(est[k]):13.3f} {np.mean(hit[k]):>23.0%} of series")

    print("\n=== Test 7: QML vs Bayesian, 20 series of 285 months (our length) ===")
    t0 = time.time()
    res = {}
    for rep in range(20):
        sim = simulate(285, seed=900 + rep)
        for model, kw in [("A", {}), ("D", {"x": sim["x"], "log_rv": sim["log_rv"]})]:
            kq = {"m": kw["x"], "log_rv": kw["log_rv"]} if kw else {}
            q = fit_qml(sim["u"], std_errors=False, **kq)
            b = sample_sv(sim["u"], n_draws=4000, burn=1000, seed=rep, verbose=False, **kw)
            ls_true = sim["h"] / 2                       # true log sigma_t
            for meth, phi, delta, ls in [("QML", q["par"]["phi"], q["par"].get("delta", np.nan), q["lsig"]),
                                         ("Bayes", b["phi"].mean(), b["delta"].mean() / 2 if "delta" in b else np.nan,
                                          b["h"].mean(0) / 2)]:
                res.setdefault((model, meth), []).append(
                    [phi, delta, np.corrcoef(ls_true, ls)[0, 1], ls[-1] - ls_true[-1]])
    print(f"({time.time() - t0:.0f} seconds)")
    print("RMSE = average distance from the true value; last-month error = estimated minus true log sigma at the")
    print("end of the sample, which is what the forecast starts from.")
    print(f"{'model':6s}{'method':7s}{'phi RMSE':>10s}{'delta RMSE':>12s}{'corr(lsig)':>11s}{'last-month RMSE':>17s}")
    for (model, meth), v in res.items():
        v = np.array(v)
        d_rmse = f"{np.sqrt(np.mean((v[:, 1] - TRUE['delta']) ** 2)):12.3f}" if model == "D" else f"{'-':>12s}"
        print(f"{model:6s}{meth:7s}{np.sqrt(np.mean((v[:, 0] - TRUE['phi']) ** 2)):10.3f}{d_rmse}"
              f"{v[:, 2].mean():11.2f}{np.sqrt(np.mean(v[:, 3] ** 2)):17.3f}")
